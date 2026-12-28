from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from safetensors.torch import load_file
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
LOG_DIR = OUT_DIR / "phase1_logs"
sys.path.insert(0, str(ROOT))

from src.math_eval import (
    _get_stop_token_ids,
    detect_repetition_loop,
    extract_boxed_answer,
    format_math_prompt,
    grade_math_answer,
    load_disjoint_math_pool,
    load_math500,
)
from src.model_utils import (
    free_cuda,
    get_decoder_layers,
    get_layer_mlp_down,
    load_model_and_tokenizer,
    restore_layer_weights,
    snapshot_layer_weights,
)


def _exact_patch_targets(patch_path: Path) -> Dict[int, Dict[str, Any]]:
    tensors = load_file(str(patch_path))
    info: Dict[int, Dict[str, Any]] = {}
    for key, delta in tensors.items():
        li = int(key.split(".")[0].replace("layer_", ""))
        df = delta.float()
        col_mask = (df != 0).any(dim=0)
        cols = torch.where(col_mask)[0].tolist()
        nz = int((df != 0).sum().item())
        frob = float(torch.linalg.norm(df).item())
        info[li] = {"cols": cols, "nz": nz, "frob": frob, "shape": list(df.shape)}
    return info


def apply_control_patch(
    model: Any,
    vecs: Dict[str, torch.Tensor],
    targets: Dict[int, Dict[str, Any]],
    control_kind: str,
    seed: int,
    alpha: float = 6.0,
) -> Dict[str, Any]:
    """
    Apply matched-budget negative control on layers.{15,19}.mlp.down_proj:
      - random_direction: unit-norm Gaussian u_rand orthogonal to v_wait_mlp on the SAME top-k=64 cols,
        scaled to match EXACT per-layer Frobenius norm & parameter count of wsp_patch.safetensors.
      - random_column: TRUE v_wait_mlp applied to k=64 uniformly random columns per layer,
        scaled to match EXACT per-layer Frobenius norm & parameter count of wsp_patch.safetensors.
    """
    layers, _ = get_decoder_layers(model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_nz = 0
    frob_sq = 0.0
    per_layer = {}

    with torch.no_grad():
        for li in sorted(targets.keys()):
            mod, _ = get_layer_mlp_down(layers[li])
            W = mod.weight
            Wf = W.detach().float()
            dev = W.device
            target_frob = targets[li]["frob"]
            true_cols = targets[li]["cols"]
            k = len(true_cols)

            v_true = vecs[f"layer_{li}.v_wait_mlp"].float().cpu()
            v_true = v_true / max(v_true.norm().item(), 1e-8)

            if control_kind == "random_direction":
                r = torch.randn(v_true.shape[0], generator=gen, dtype=torch.float32)
                # Gram-Schmidt orthogonalize against v_wait_mlp
                r = r - (r @ v_true) * v_true
                u = (r / max(r.norm().item(), 1e-8)).to(dev)
                cols_t = torch.tensor(true_cols, device=dev, dtype=torch.long)
            elif control_kind == "random_column":
                u = v_true.to(dev)
                perm = torch.randperm(Wf.shape[1], generator=gen)[:k]
                cols_t = perm.to(dev, dtype=torch.long)
            else:
                raise ValueError(f"Unknown control_kind: {control_kind}")

            proj = u @ Wf[:, cols_t]
            raw_delta = -alpha * torch.outer(u, proj)
            raw_frob = float(torch.linalg.norm(raw_delta).item())
            scale_factor = target_frob / max(raw_frob, 1e-8)
            scaled_delta = raw_delta * scale_factor

            # Ensure exact bf16 write and measure actual achieved Frobenius norm & nonzero count
            Wnew = Wf.clone()
            Wnew[:, cols_t] = Wf[:, cols_t] + scaled_delta
            W_bf16 = Wnew.to(W.dtype)
            actual_delta = (W_bf16.float() - Wf)
            nz = int((actual_delta != 0).sum().item())
            ach_frob = float(torch.linalg.norm(actual_delta).item())
            W.copy_(W_bf16)

            total_nz += nz
            frob_sq += ach_frob * ach_frob
            per_layer[str(li)] = {
                "target_k": k,
                "actual_nz": nz,
                "target_frob": round(target_frob, 6),
                "actual_frob": round(ach_frob, 6),
                "ortho_cos_with_vwait": round(float((u.cpu() @ v_true).item()), 6),
            }

    return {
        "control_kind": control_kind,
        "seed": seed,
        "total_nz": total_nz,
        "total_frob": round(frob_sq**0.5, 6),
        "per_layer": per_layer,
    }


@torch.inference_mode()
def eval_resumable_greedy(
    model: Any,
    tokenizer: Any,
    items: List[Dict[str, Any]],
    out_jsonl: Path,
    max_new_tokens: int = 1536,
    batch_size: int = 16,
    tag: str = "ctrl",
    resume: bool = True,
) -> Dict[str, Any]:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_by_id: Dict[str, Dict[str, Any]] = {}
    if resume and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_by_id[str(rec["id"])] = rec

    pending = [(i, it) for i, it in enumerate(items) if str(it.get("id", f"{tag}_{i}")) not in done_by_id]
    if pending:
        model.eval()
        tokenizer.padding_side = "left"
        stop_ids = _get_stop_token_ids(tokenizer)
        eos_arg = stop_ids[0] if len(stop_ids) == 1 else stop_ids
        prompts = [format_math_prompt(tokenizer, it["problem"], enable_thinking=True) for _, it in pending]
        order = sorted(range(len(pending)), key=lambda k: len(prompts[k]))

        with out_jsonl.open("a", encoding="utf-8") as f:
            for start in tqdm(range(0, len(order), batch_size), desc=f"Eval[{tag}]", unit="batch"):
                b_ord = order[start : start + batch_size]
                enc = tokenizer([prompts[k] for k in b_ord], return_tensors="pt", padding=True)
                in_ids = enc["input_ids"].to(model.device)
                msk = enc["attention_mask"].to(model.device)
                plen = in_ids.shape[1]
                out = model.generate(
                    input_ids=in_ids,
                    attention_mask=msk,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=eos_arg,
                    use_cache=True,
                )
                gen = out[:, plen:]
                for j, k in enumerate(b_ord):
                    orig_idx, item = pending[k]
                    seq = gen[j].tolist()
                    trimmed, hit_stop = [], False
                    for tid in seq:
                        if tid in stop_ids:
                            hit_stop = True
                            break
                        trimmed.append(tid)
                    hit_lim = (not hit_stop) and (len(seq) >= max_new_tokens)
                    text = tokenizer.decode(trimmed, skip_special_tokens=False)
                    after = text.split("</think>")[-1] if "</think>" in text else text
                    pred = extract_boxed_answer(after) or (extract_boxed_answer(text) if after is not text else None)
                    ok = grade_math_answer(pred, item["answer"])
                    li = detect_repetition_loop(text)
                    rec = {
                        "idx": orig_idx,
                        "id": str(item.get("id", f"{tag}_{orig_idx}")),
                        "level": str(item.get("level", "")),
                        "gold": item["answer"],
                        "pred": pred,
                        "correct": bool(ok),
                        "has_boxed": pred is not None,
                        "gen_tokens": len(trimmed),
                        "hit_token_limit": bool(hit_lim),
                        "is_loop": bool(li["is_loop"]),
                        "max_ngram_repeat": int(li["max_ngram_repeat"]),
                        "has_think_close": bool(li["has_think_close"]),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    done_by_id[rec["id"]] = rec

    rows = list(done_by_id.values())
    n = len(rows)
    return {
        "n": n,
        "accuracy_pct": round(100.0 * sum(r["correct"] for r in rows) / max(n, 1), 2),
        "timeout_rate_pct": round(100.0 * sum(r["hit_token_limit"] for r in rows) / max(n, 1), 2),
        "loop_rate_pct": round(100.0 * sum(r["is_loop"] for r in rows) / max(n, 1), 2),
        "think_close_rate_pct": round(100.0 * sum(r["has_think_close"] for r in rows) / max(n, 1), 2),
        "boxed_rate_pct": round(100.0 * sum(r["has_boxed"] for r in rows) / max(n, 1), 2),
        "mean_max_ngram_repeat": round(sum(r["max_ngram_repeat"] for r in rows) / max(n, 1), 2),
        "mean_gen_tokens": round(sum(r["gen_tokens"] for r in rows) / max(n, 1), 1),
        "jsonl": str(out_jsonl),
    }


def _mean_sd(vals: List[float]) -> Dict[str, float]:
    arr = np.array(vals, dtype=float)
    return {
        "mean": round(float(arr.mean()), 2),
        "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 2),
        "values": [round(float(v), 2) for v in vals],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    patch_path = OUT_DIR / "wsp_patch.safetensors"
    targets = _exact_patch_targets(patch_path)
    vecs = torch.load(OUT_DIR / "causal_loop_vectors.pt", map_location="cpu", weights_only=True)
    math500 = load_math500(500)
    val_items, _, _ = load_disjoint_math_pool(math500, val_size=48, train_size=50)
    probe_items = val_items[:16]
    # Ensure deterministic unique IDs
    for i, it in enumerate(probe_items):
        it["id"] = f"valprobe_{i}"

    model, tokenizer, info = load_model_and_tokenizer("Qwen/Qwen3.5-0.8B")
    orig_snap = snapshot_layer_weights(model, sorted(targets.keys()))

    results: Dict[str, Any] = {
        "target_patch": {
            "path": str(patch_path),
            "per_layer": {str(k): {"nz": v["nz"], "frob": round(v["frob"], 6), "k": len(v["cols"])} for k, v in targets.items()},
            "total_nz": sum(v["nz"] for v in targets.values()),
            "total_frob": round(math.sqrt(sum(v["frob"] ** 2 for v in targets.values())), 6),
        },
        "reference_true_wsp_probe16": {
            "name": "15_19_vwait_a6_aw",
            "accuracy_pct": 6.25,
            "timeout_rate_pct": 93.75,
            "loop_rate_pct": 75.0,
            "think_close_rate_pct": 6.25,
            "boxed_rate_pct": 6.25,
            "note": "From outputs/alpha_sweep_results.json (exact same valprobe_0..15, 1536 tok, greedy)",
        },
        "runs": {"random_direction": [], "random_column": []},
        "aggregates": {},
    }

    for kind in ("random_direction", "random_column"):
        for seed in args.seeds:
            tag = f"{kind}_s{seed}"
            restore_layer_weights(model, orig_snap)
            free_cuda()
            patch_meta = apply_control_patch(model, vecs, targets, control_kind=kind, seed=seed, alpha=6.0)
            t0 = time.perf_counter()
            metrics = eval_resumable_greedy(
                model,
                tokenizer,
                probe_items,
                out_jsonl=LOG_DIR / f"{tag}.jsonl",
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                tag=tag,
                resume=(not args.no_resume),
            )
            metrics["wall_sec"] = round(time.perf_counter() - t0, 1)
            run_rec = {"seed": seed, "patch_meta": patch_meta, "metrics": metrics}
            results["runs"][kind].append(run_rec)
            print(
                f"  >> [{tag}] acc={metrics['accuracy_pct']:5.2f}% t/o={metrics['timeout_rate_pct']:5.2f}% "
                f"loop={metrics['loop_rate_pct']:5.2f}% </t>={metrics['think_close_rate_pct']:5.2f}% "
                f"box={metrics['boxed_rate_pct']:5.2f}% ngram_rep={metrics['mean_max_ngram_repeat']:5.2f} "
                f"nz={patch_meta['total_nz']} frob={patch_meta['total_frob']:.4f} ({metrics['wall_sec']:.0f}s)"
            )
            (OUT_DIR / "phase1_random_controls.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

        ms = [r["metrics"] for r in results["runs"][kind]]
        results["aggregates"][kind] = {
            "accuracy_pct": _mean_sd([m["accuracy_pct"] for m in ms]),
            "timeout_rate_pct": _mean_sd([m["timeout_rate_pct"] for m in ms]),
            "loop_rate_pct": _mean_sd([m["loop_rate_pct"] for m in ms]),
            "think_close_rate_pct": _mean_sd([m["think_close_rate_pct"] for m in ms]),
            "boxed_rate_pct": _mean_sd([m["boxed_rate_pct"] for m in ms]),
            "mean_max_ngram_repeat": _mean_sd([m["mean_max_ngram_repeat"] for m in ms]),
        }

    restore_layer_weights(model, orig_snap)
    out_path = OUT_DIR / "phase1_random_controls.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE! Saved {out_path}")
    print(json.dumps(results["aggregates"], indent=2))


if __name__ == "__main__":
    main()
