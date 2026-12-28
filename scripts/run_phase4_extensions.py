from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
P4_DIR = OUT_DIR / "phase4_extensions"
sys.path.insert(0, str(ROOT))

from src.eval_matched_subset import stratified_subset
from src.math_eval import evaluate_math_dataset, format_math_prompt, load_disjoint_math_pool, load_math500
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
def extract_vwait_vectors(model, tokenizer, loop_rows: List[dict], val_items: List[dict]) -> Tuple[Dict[str, torch.Tensor], List[dict]]:
    layers, _ = get_decoder_layers(model)
    num_layers = len(layers)
    think_close_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    wait_ids = sorted(
        {
            tokenizer.encode(w, add_special_tokens=False)[0]
            for w in ("Wait", " Wait", "Hmm", " Hmm", "Alternatively", " Alternatively")
            if tokenizer.encode(w, add_special_tokens=False)
        }
    )

    wait_down = [[] for _ in range(num_layers)]
    close_down = [[] for _ in range(num_layers)]
    in_sum_w = [None] * num_layers
    n_in_w = [0] * num_layers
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
                in_sum_w[li] = m if in_sum_w[li] is None else (in_sum_w[li] + m)
                n_in_w[li] += len(mode["idx"])
            elif mode["kind"] == "close":
                close_down[li].append(ho)
        return hook

    for li in range(num_layers):
        handles.append(get_layer_mlp_down(layers[li])[0].register_forward_hook(make_hook(li)))

    try:
        for rec in tqdm(loop_rows[:40], desc="P4 Wait/Loop pass", unit="tr"):
            resp = rec.get("response", "")
            if not resp:
                continue
            p_ids = tokenizer(format_math_prompt(tokenizer, rec["problem"], enable_thinking=True), add_special_tokens=False)["input_ids"]
            r_ids = tokenizer(resp, add_special_tokens=False)["input_ids"]
            if len(r_ids) < 64:
                continue
            tail = r_ids[-min(768, len(r_ids)) :]
            off = len(p_ids)
            wpos = [off + i - 1 for i in range(1, len(tail)) if tail[i] in wait_ids][:12]
            if not wpos:
                wpos = [off + int(x) for x in np.linspace(len(tail) // 2, len(tail) - 1, 8, dtype=int)]
            mode["kind"] = "wait"
            mode["idx"] = wpos
            model(input_ids=torch.tensor([p_ids + tail], device=model.device), use_cache=False)

        for it in tqdm(val_items[:40], desc="P4 </think> pass", unit="sol"):
            p_str = format_math_prompt(tokenizer, it["problem"], enable_thinking=True)
            full_str = p_str + it["solution"].strip() + "\n</think>\n\nTherefore, the final answer is $\\boxed{" + str(it["answer"]).strip() + "}$."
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

    vecs = {}
    stats = []
    for li in range(num_layers):
        Hw = torch.cat(wait_down[li], dim=0)
        Hc = torch.cat(close_down[li], dim=0)
        diff = Hw.mean(0) - Hc.mean(0)
        v = diff / max(diff.norm().item(), 1e-8)
        sa, sb = (Hw @ v).numpy(), (Hc @ v).numpy()
        y = np.concatenate([np.ones(len(sa)), np.zeros(len(sb))])
        auc = float(roc_auc_score(y, np.concatenate([sa, sb])))
        d = float((sa.mean() - sb.mean()) / np.sqrt(0.5 * (sa.var() + sb.var()) + 1e-8))
        vecs[f"layer_{li}.v_wait_mlp"] = v
        vecs[f"layer_{li}.in_mean_loop"] = in_sum_w[li] / max(n_in_w[li], 1)
        stats.append({"layer": li, "mlp_d": round(d, 3), "mlp_auroc": round(auc, 3)})
    return vecs, stats


def apply_vwait_patch(model, vecs, layer_idx: List[int], k_cols: int, alpha: float) -> int:
    layers, _ = get_decoder_layers(model)
    chg = 0
    with torch.no_grad():
        for li in layer_idx:
            W = get_layer_mlp_down(layers[li])[0].weight
            Wf = W.detach().float()
            dev = W.device
            u = vecs[f"layer_{li}.v_wait_mlp"].to(dev)
            in_m = vecs[f"layer_{li}.in_mean_loop"].to(dev)
            proj = u @ Wf
            cols = torch.topk(proj.abs() * in_m, k=min(k_cols, Wf.shape[1])).indices
            Wnew = Wf.clone()
            Wnew[:, cols] = Wf[:, cols] - alpha * torch.outer(u, proj[cols])
            W.copy_(Wnew.to(W.dtype))
            chg += int(cols.numel() * W.shape[0])
    return chg


def run_post_lora_reextract() -> None:
    """Phase 4.1: Re-extract rotated post-LoRA v_wait_mlp^(post) on TB-v2 merged model."""
    P4_DIR.mkdir(parents=True, exist_ok=True)
    merged_dir = OUT_DIR / "track_b_longcot" / "merged"
    model, tokenizer, info = load_model_and_tokenizer(str(merged_dir))
    m500 = load_math500(500)
    sub64 = stratified_subset(m500, n=64, seed=42)
    val_items, _, _ = load_disjoint_math_pool(m500, val_size=48, train_size=50)

    # Generate TB-v2 looping traces strictly on disjoint val_tune (zero MATH-500 leakage!)
    val_diag_path = P4_DIR / "tbv2_val_diag.jsonl"
    if not val_diag_path.exists():
        evaluate_math_dataset(
            model, tokenizer, val_items[:32],
            out_jsonl=val_diag_path,
            max_new_tokens=2048, batch_size=16,
            enable_thinking=True, do_sample=True, temperature=0.6,
            tag="p4_tbv2_val", save_full_text=True,
        )
    loop_rows = [json.loads(l) for l in val_diag_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Compare cosine similarity between base v_wait_mlp and rotated post-LoRA v_wait_mlp^(post)
    base_vecs = torch.load(OUT_DIR / "causal_loop_vectors.pt", map_location="cpu", weights_only=True)
    post_vecs, post_stats = extract_vwait_vectors(model, tokenizer, loop_rows, val_items)
    cos_shift = {}
    for li in (15, 19, 22, 23):
        vb = base_vecs[f"layer_{li}.v_wait_mlp"].float()
        vp = post_vecs[f"layer_{li}.v_wait_mlp"].float()
        cos_shift[str(li)] = round(float((vb / vb.norm()) @ (vp / vp.norm())), 4)
    print(f"Cosine(v_wait_base, v_wait_post_LoRA) at L15/19/22/23: {cos_shift}")

    torch.save(post_vecs, str(P4_DIR / "post_lora_vwait_vectors.pt"))
    orig_snap = snapshot_layer_weights(model, [15, 19])

    sweep = []
    for alpha in (2.0, 4.0, 6.0):
        restore_layer_weights(model, orig_snap)
        free_cuda()
        chg = apply_vwait_patch(model, post_vecs, [15, 19], k_cols=64, alpha=alpha)
        res = evaluate_math_dataset(
            model, tokenizer, sub64,
            out_jsonl=P4_DIR / f"tbv2_post_vwait_a{alpha}_s64.jsonl",
            max_new_tokens=4096, batch_size=16,
            enable_thinking=True, do_sample=True, temperature=0.6,
            tag=f"post_vwait_a{alpha}", save_full_text=False,
        )
        rec = {"alpha": alpha, "changed_params": chg, "pct_total": round(100.0 * chg / info["total_params"], 5), **res}
        sweep.append(rec)
        print(f"  >> [post_LoRA v_wait α={alpha}] acc={res['accuracy_pct']}% t/o={res['timeout_rate_pct']}% loop={res['loop_rate_pct']}% </t>={res['think_close_rate_pct']}%")
        (P4_DIR / "phase4_1_post_lora_reextract.json").write_text(
            json.dumps({"cosine_shift_base_vs_post": cos_shift, "post_layer_stats": post_stats, "strat64_sweep": sweep}, indent=2),
            encoding="utf-8",
        )
    restore_layer_weights(model, orig_snap)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["post-lora-reextract"], default="post-lora-reextract")
    args = parser.parse_args()
    if args.task == "post-lora-reextract":
        run_post_lora_reextract()


if __name__ == "__main__":
    main()
