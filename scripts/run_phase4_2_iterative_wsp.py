from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
P4_DIR = OUT_DIR / "phase4_extensions"
sys.path.insert(0, str(ROOT))

from src.eval_matched_subset import stratified_subset
from src.math_eval import (
    evaluate_math_dataset,
    format_math_prompt,
    load_disjoint_math_pool,
    load_math500,
)
from src.model_utils import (
    count_text_backbone_params,
    free_cuda,
    get_decoder_layers,
    get_layer_mlp_down,
    load_model_and_tokenizer,
    restore_layer_weights,
    save_patch_diff,
    snapshot_layer_weights,
)


@torch.no_grad()
def extract_residual_vwait(
    model: Any,
    tokenizer: Any,
    loop_rows: List[dict],
    val_items: List[dict],
    target_layers: List[int],
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[str, dict]]:
    layers, _ = get_decoder_layers(model)
    think_close_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    wait_ids = sorted(
        {
            tokenizer.encode(w, add_special_tokens=False)[0]
            for w in ("Wait", " Wait", "Hmm", " Hmm", "Alternatively", " Alternatively")
            if tokenizer.encode(w, add_special_tokens=False)
        }
    )

    wait_down = {li: [] for li in target_layers}
    close_down = {li: [] for li in target_layers}
    in_sum = {li: None for li in target_layers}
    n_in = {li: 0 for li in target_layers}
    mode = {"kind": "", "idx": []}
    handles = []

    def make_hook(li: int):
        def hook(mod, inp, out):
            if not mode["idx"]:
                return
            idx_t = torch.tensor(mode["idx"], device=out.device, dtype=torch.long)
            ho = out[0, idx_t].detach().float().cpu()
            hi = inp[0][0, idx_t].detach().float()
            if mode["kind"] == "wait":
                wait_down[li].append(ho)
                m = hi.abs().sum(dim=0).cpu()
                in_sum[li] = m if in_sum[li] is None else (in_sum[li] + m)
                n_in[li] += len(mode["idx"])
            elif mode["kind"] == "close":
                close_down[li].append(ho)
        return hook

    for li in target_layers:
        handles.append(get_layer_mlp_down(layers[li])[0].register_forward_hook(make_hook(li)))

    try:
        # Prefer looping traces; fall back to timeout traces if loops become rare
        chosen = [r for r in loop_rows if r.get("is_loop")]
        if len(chosen) < 6:
            chosen = [r for r in loop_rows if r.get("hit_token_limit") or r.get("is_loop")]
        if len(chosen) < 4:
            chosen = loop_rows

        for rec in chosen[:24]:
            resp = rec.get("response", "")
            if not resp:
                continue
            p_ids = tokenizer(format_math_prompt(tokenizer, rec["problem"], enable_thinking=True), add_special_tokens=False)["input_ids"]
            r_ids = tokenizer(resp, add_special_tokens=False)["input_ids"]
            if len(r_ids) < 32:
                continue
            tail = r_ids[-min(768, len(r_ids)) :]
            off = len(p_ids)
            wpos = [off + i - 1 for i in range(1, len(tail)) if tail[i] in wait_ids][:12]
            if not wpos:
                wpos = [off + int(x) for x in np.linspace(len(tail) // 2, len(tail) - 1, 8, dtype=int)]
            mode["kind"] = "wait"
            mode["idx"] = wpos
            model(input_ids=torch.tensor([p_ids + tail], device=model.device), use_cache=False)

        for it in val_items[:32]:
            p_str = format_math_prompt(tokenizer, it["problem"], enable_thinking=True)
            full_str = (
                p_str
                + it["solution"].strip()
                + "\n</think>\n\nTherefore, the final answer is $\\boxed{"
                + str(it["answer"]).strip()
                + "}$."
            )
            p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
            if len(f_ids) > 1792:
                continue
            cpos = []
            for i in range(len(p_ids), len(f_ids)):
                if f_ids[i] == think_close_id:
                    cpos.extend(range(max(len(p_ids), i - 6), i))
                    break
            if not cpos:
                continue
            mode["kind"] = "close"
            mode["idx"] = cpos
            model(input_ids=torch.tensor([f_ids], device=model.device), use_cache=False)
    finally:
        for h in handles:
            h.remove()

    vecs: Dict[int, Dict[str, torch.Tensor]] = {}
    stats: Dict[str, dict] = {}
    for li in target_layers:
        Hw = torch.cat(wait_down[li], dim=0)
        Hc = torch.cat(close_down[li], dim=0)
        diff = Hw.mean(0) - Hc.mean(0)
        u = diff / max(diff.norm().item(), 1e-8)
        sa, sb = (Hw @ u).numpy(), (Hc @ u).numpy()
        y = np.concatenate([np.ones(len(sa)), np.zeros(len(sb))])
        auc = float(roc_auc_score(y, np.concatenate([sa, sb])))
        d = float((sa.mean() - sb.mean()) / np.sqrt(0.5 * (sa.var() + sb.var()) + 1e-8))
        vecs[li] = {"u": u, "in_mean": in_sum[li] / max(n_in[li], 1)}
        stats[str(li)] = {"mlp_d": round(d, 3), "mlp_auroc": round(auc, 3), "n_wait": int(Hw.shape[0]), "n_close": int(Hc.shape[0])}
    return vecs, stats


def apply_rank1_on_cols(
    model: Any,
    vecs: Dict[int, Dict[str, torch.Tensor]],
    cols_map: Dict[int, torch.Tensor],
    alpha: float,
) -> None:
    layers, _ = get_decoder_layers(model)
    with torch.no_grad():
        for li, cols in cols_map.items():
            W = get_layer_mlp_down(layers[li])[0].weight
            Wf = W.detach().float()
            u = vecs[li]["u"].to(W.device)
            c = cols.to(W.device)
            proj = u @ Wf[:, c]
            Wnew = Wf.clone()
            Wnew[:, c] = Wf[:, c] - alpha * torch.outer(u, proj)
            W.copy_(Wnew.to(W.dtype))


def score_tuple(res: dict) -> Tuple[float, float, float, float, float]:
    return (
        float(res["accuracy_pct"]),
        float(res["think_close_rate_pct"]),
        -float(res["loop_rate_pct"]),
        -float(res.get("mean_max_ngram_repeat", 999.0)),
        float(res["boxed_rate_pct"]),
    )


def mean_max_ngram(jsonl_path: Path) -> float:
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return 0.0
    return round(float(np.mean([r.get("max_ngram_repeat", 0) for r in rows])), 2)


def main() -> None:
    P4_DIR.mkdir(parents=True, exist_ok=True)
    log_dir = P4_DIR / "iter_wsp_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    t0_all = time.perf_counter()
    model, tokenizer, info = load_model_and_tokenizer("Qwen/Qwen3.5-0.8B")
    m500 = load_math500(500)
    sub64 = stratified_subset(m500, n=64, seed=42)
    val_items, _, _ = load_disjoint_math_pool(m500, val_size=48, train_size=50)
    val_probe = val_items[:16]

    candidate_layers = [15, 19, 23]
    base_snap = snapshot_layer_weights(model, candidate_layers)
    best_snap = {k: v.clone() for k, v in base_snap.items()}
    locked_cols: Dict[int, torch.Tensor] | None = None

    rounds_log: List[dict] = []

    # Round 0 baseline on disjoint val_probe (1536, greedy)
    r0_jsonl = log_dir / "r0_base_valprobe.jsonl"
    r0 = evaluate_math_dataset(
        model, tokenizer, val_probe,
        out_jsonl=r0_jsonl,
        max_new_tokens=1536, batch_size=16,
        enable_thinking=True, do_sample=False,
        tag="iter_r0_base", save_full_text=True,
    )
    r0["mean_max_ngram_repeat"] = mean_max_ngram(r0_jsonl)
    best_score = score_tuple(r0)
    best_res = r0
    print(f"[Round 0 Base] acc={r0['accuracy_pct']}% </t>={r0['think_close_rate_pct']}% loop={r0['loop_rate_pct']}% rep={r0['mean_max_ngram_repeat']}")
    rounds_log.append({"round": 0, "status": "baseline", "metrics": {k: v for k, v in r0.items() if k != "by_level"}})

    current_rows = [json.loads(l) for l in r0_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Hard total budget <= 131,072 weights (0.01537% total, 128 cols x 1024 rows)
    for rnd in (1, 2, 3):
        print(f"\n=== Iterative WSP Round {rnd}/3 (0 gradients, budget <= 131,072 params) ===")
        restore_layer_weights(model, best_snap)
        free_cuda()

        # Re-extract residual loop direction on current patched model's outputs
        vecs, vstats = extract_residual_vwait(model, tokenizer, current_rows, val_items, candidate_layers)
        print(f"  Residual separability: { {k: (v['mlp_d'], v['mlp_auroc']) for k, v in vstats.items()} }")

        if rnd == 1:
            # Round 1 selects layer set + locked columns (<= 131,072 weights)
            layers_ref, _ = get_decoder_layers(model)
            candidates = []
            for lset, k_col in (([15, 19], 64), ([15, 19, 23], 42)):
                cmap: Dict[int, torch.Tensor] = {}
                for li in lset:
                    Wf = get_layer_mlp_down(layers_ref[li])[0].weight.detach().float()
                    proj = vecs[li]["u"].to(Wf.device) @ Wf
                    in_m = vecs[li]["in_mean"].to(Wf.device)
                    cmap[li] = torch.topk(proj.abs() * in_m, k=k_col).indices.cpu()
                for alpha in (6.0, 10.0):
                    candidates.append((f"r1_L{'-'.join(map(str,lset))}_k{k_col}_a{int(alpha)}", cmap, alpha))
        else:
            # Rounds 2-3 ONLY refine inside the exact locked columns (zero extra weight budget!)
            assert locked_cols is not None
            ltag = "-".join(map(str, sorted(locked_cols.keys())))
            candidates = [
                (f"r{rnd}_L{ltag}_a{int(alpha)}", locked_cols, alpha)
                for alpha in (2.0, 4.0, 6.0)
            ]

        rnd_best = None
        rnd_cands_log = []
        for cname, cmap, alpha in candidates:
            restore_layer_weights(model, best_snap)
            apply_rank1_on_cols(model, vecs, cmap, alpha)
            c_jsonl = log_dir / f"{cname}.jsonl"
            cres = evaluate_math_dataset(
                model, tokenizer, val_probe,
                out_jsonl=c_jsonl,
                max_new_tokens=1536, batch_size=16,
                enable_thinking=True, do_sample=False,
                tag=cname, save_full_text=True,
            )
            cres["mean_max_ngram_repeat"] = mean_max_ngram(c_jsonl)
            sc = score_tuple(cres)
            print(f"    [{cname}] acc={cres['accuracy_pct']}% </t>={cres['think_close_rate_pct']}% boxed={cres['boxed_rate_pct']}% loop={cres['loop_rate_pct']}% rep={cres['mean_max_ngram_repeat']}")
            rnd_cands_log.append({
                "name": cname, "alpha": alpha, "layers": sorted(cmap.keys()),
                "k_per_layer": {str(k): int(v.numel()) for k, v in cmap.items()},
                "accuracy_pct": cres["accuracy_pct"],
                "think_close_rate_pct": cres["think_close_rate_pct"],
                "boxed_rate_pct": cres["boxed_rate_pct"],
                "loop_rate_pct": cres["loop_rate_pct"],
                "mean_max_ngram_repeat": cres["mean_max_ngram_repeat"],
            })
            if rnd_best is None or sc > rnd_best[0]:
                rnd_best = (sc, cname, cmap, alpha, cres, c_jsonl)

        assert rnd_best is not None
        sc_b, name_b, cmap_b, alpha_b, res_b, jsonl_b = rnd_best
        improved = sc_b > best_score
        if improved:
            restore_layer_weights(model, best_snap)
            apply_rank1_on_cols(model, vecs, cmap_b, alpha_b)
            best_snap = snapshot_layer_weights(model, candidate_layers)
            locked_cols = cmap_b
            best_score = sc_b
            best_res = res_b
            current_rows = [json.loads(l) for l in jsonl_b.read_text(encoding="utf-8").splitlines() if l.strip()]
            print(f"  >> Round {rnd} ACCEPTED: {name_b}")
        else:
            restore_layer_weights(model, best_snap)
            print(f"  >> Round {rnd} STOP (no improvement over current best on val_probe)")

        rounds_log.append({
            "round": rnd,
            "accepted": improved,
            "chosen": name_b if improved else None,
            "residual_separability": vstats,
            "candidates": rnd_cands_log,
        })
        if not improved:
            break

    # Save final cumulative sparse patch relative to clean base_snap
    restore_layer_weights(model, best_snap)
    patch_path = P4_DIR / "wsp_iterative_patch.safetensors"
    patch_meta = save_patch_diff(
        model, base_snap, patch_path,
        metadata={"method": "phase4_2_iterative_zero_grad_wsp", "rounds": len([r for r in rounds_log if r.get("round", 0) > 0])},
    )
    print(f"\nSaved iterative patch: {patch_meta['total_changed_params']:,} params ({patch_meta['pct_of_total_params']:.5f}% total), frob={patch_meta['total_frob_norm']}")

    # Evaluate final iterative Track A checkpoint on matched MATH-500 strat64 (2048 greedy, exact parity with Track A 4.69%)
    s64_jsonl = P4_DIR / "track_a_iterative_strat64_2048.jsonl"
    if patch_meta["total_changed_params"] > 0 and s64_jsonl.exists():
        s64_jsonl.unlink()
    s64_res = evaluate_math_dataset(
        model, tokenizer, sub64,
        out_jsonl=s64_jsonl,
        max_new_tokens=2048, batch_size=16,
        enable_thinking=True, do_sample=False,
        tag="iter_wsp_s64", save_full_text=False,
    )
    s64_res["mean_max_ngram_repeat"] = mean_max_ngram(s64_jsonl)
    print(f"\n>> [Iterative WSP strat64, 2048 greedy] acc={s64_res['accuracy_pct']}% t/o={s64_res['timeout_rate_pct']}% loop={s64_res['loop_rate_pct']}% </t>={s64_res['think_close_rate_pct']}% rep={s64_res['mean_max_ngram_repeat']}")

    out_summary = {
        "patch_meta": patch_meta,
        "rounds": rounds_log,
        "best_val_probe": {k: v for k, v in best_res.items() if k != "by_level"},
        "math500_strat64_2048_greedy": s64_res,
        "total_wall_sec": round(time.perf_counter() - t0_all, 1),
    }
    (P4_DIR / "phase4_2_iterative_wsp.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"Saved: {P4_DIR / 'phase4_2_iterative_wsp.json'}")


if __name__ == "__main__":
    main()
