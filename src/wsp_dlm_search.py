from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
sys.path.insert(0, str(ROOT))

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


def apply_dlm_patch(model, vecs, mode: str, layers_idx: list[int], k_cols: int, alpha: float) -> int:
    layers, _ = get_decoder_layers(model)
    d_close_cpu = vecs["d_lm_close"]
    changed = 0
    with torch.no_grad():
        for li in layers_idx:
            mod, _ = get_layer_mlp_down(layers[li])
            W = mod.weight
            Wf = W.detach().float()
            dev = W.device
            d_close = d_close_cpu.to(dev)
            d_close = d_close / max(d_close.norm().item(), 1e-8)
            in_m = vecs[f"layer_{li}.in_mean_loop"].to(dev)
            in_d = vecs[f"layer_{li}.in_delta"].to(dev).clamp(min=0.0)

            if mode == "proj_dlm":
                proj = d_close @ Wf
                score = proj.abs() * in_m
                cols = torch.topk(score, k=k_cols).indices
                Wnew = Wf.clone()
                Wnew[:, cols] = Wf[:, cols] - alpha * torch.outer(d_close, proj[cols])
                W.copy_(Wnew.to(W.dtype))
                changed += int(cols.numel() * W.shape[0])

            elif mode == "proj_dlm_negonly":
                # Only act on columns that actively push AGAINST </think> (i.e. promote Wait / loop!)
                proj = d_close @ Wf
                score = (-proj).clamp(min=0.0) * in_m
                cols = torch.topk(score, k=k_cols).indices
                Wnew = Wf.clone()
                Wnew[:, cols] = Wf[:, cols] - alpha * torch.outer(d_close, proj[cols])
                W.copy_(Wnew.to(W.dtype))
                changed += int(cols.numel() * W.shape[0])

            elif mode == "proj_dlm_neg_delta":
                proj = d_close @ Wf
                score = (-proj).clamp(min=0.0) * (in_d + 1e-3)
                cols = torch.topk(score, k=k_cols).indices
                Wnew = Wf.clone()
                Wnew[:, cols] = Wf[:, cols] - alpha * torch.outer(d_close, proj[cols])
                W.copy_(Wnew.to(W.dtype))
                changed += int(cols.numel() * W.shape[0])

            elif mode == "boost_close_only":
                # Gently amplify the top-k neurons that already write </think> - Wait
                proj = d_close @ Wf
                score = proj.clamp(min=0.0) * in_m
                cols = torch.topk(score, k=k_cols).indices
                Wnew = Wf.clone()
                Wnew[:, cols] = Wf[:, cols] + alpha * torch.outer(d_close, proj[cols])
                W.copy_(Wnew.to(W.dtype))
                changed += int(cols.numel() * W.shape[0])

            elif mode == "push_loop_to_close":
                # Take the top-k loop-firing neurons (in_delta) and add alpha * d_close * ||col||
                score = in_d
                cols = torch.topk(score, k=k_cols).indices
                col_n = Wf[:, cols].norm(dim=0).clamp(min=1e-4)
                Wnew = Wf.clone()
                Wnew[:, cols] = Wf[:, cols] + alpha * torch.outer(d_close, col_n)
                W.copy_(Wnew.to(W.dtype))
                changed += int(cols.numel() * W.shape[0])

            else:
                raise ValueError(mode)
    return changed


def main() -> None:
    model, tokenizer, info = load_model_and_tokenizer()
    total_params = info["total_params"]
    vecs = torch.load(OUT_DIR / "causal_loop_vectors.pt", map_location="cpu", weights_only=True)
    math500 = load_math500()
    val_items, _, _ = load_disjoint_math_pool(math500, val_size=48, train_size=50)
    gen_items = val_items[:16]

    # First check: baseline with Qwen3.5 standard thinking sampling (temp=0.6) vs greedy (temp=0.0)!
    print("\n=== Diagnostic 0: Unpatched Baseline at enable_thinking=True, temp=0.6 (vs 0.0% greedy!) ===")
    s_t06 = evaluate_math_dataset(
        model, tokenizer, gen_items,
        out_jsonl=OUT_DIR / "diag_base_temp06.jsonl",
        max_new_tokens=1536, batch_size=16,
        enable_thinking=True, do_sample=True, temperature=0.6,
        tag="base_t06", save_full_text=False,
    )
    print(f"  >> base_temp0.6   | acc={s_t06['accuracy_pct']:5.1f}% | box={s_t06['boxed_rate_pct']:5.1f}% | t/o={s_t06['timeout_rate_pct']:5.1f}% | loop={s_t06['loop_rate_pct']:5.1f}% | </t>={s_t06['think_close_rate_pct']:5.1f}% | tok={s_t06['mean_gen_tokens']:.0f}")

    # Second check: unpatched with enable_thinking=False (non-thinking baseline sanity check!)
    print("\n=== Diagnostic 1: Unpatched Baseline at enable_thinking=False (direct CoT sanity check) ===")
    s_nt = evaluate_math_dataset(
        model, tokenizer, gen_items,
        out_jsonl=OUT_DIR / "diag_base_nothink.jsonl",
        max_new_tokens=1536, batch_size=16,
        enable_thinking=False, do_sample=False,
        tag="base_nothink", save_full_text=False,
    )
    print(f"  >> base_nothink   | acc={s_nt['accuracy_pct']:5.1f}% | box={s_nt['boxed_rate_pct']:5.1f}% | t/o={s_nt['timeout_rate_pct']:5.1f}% | loop={s_nt['loop_rate_pct']:5.1f}% | tok={s_nt['mean_gen_tokens']:.0f}")

    # Now test sharp 0-grad d_lm_close patches on layers [15, 19] (strictly 131,072 weights = 0.0154%!)
    specs = [
        ("15_19_proj_dlm_a2.5", "proj_dlm", [15, 19], 64, 2.5),
        ("15_19_proj_dlm_neg_a2.5", "proj_dlm_negonly", [15, 19], 64, 2.5),
        ("15_19_proj_dlm_neg_a4.0", "proj_dlm_negonly", [15, 19], 64, 4.0),
        ("15_19_proj_dlm_negd_a3.0", "proj_dlm_neg_delta", [15, 19], 64, 3.0),
        ("15_19_boost_close_a2.0", "boost_close_only", [15, 19], 64, 2.0),
        ("15_19_push_close_a0.15", "push_loop_to_close", [15, 19], 64, 0.15),
        ("15_19_push_close_a0.30", "push_loop_to_close", [15, 19], 64, 0.30),
        ("15_19_push_close_a0.50", "push_loop_to_close", [15, 19], 64, 0.50),
    ]
    orig_snap = snapshot_layer_weights(model, [15, 19])
    results = []
    print("\n=== Track A Zero-Grad d_lm_close Surgical Patches (0.0154% weights, greedy thinking!) ===")
    for name, mode, lidx, k, alpha in specs:
        restore_layer_weights(model, orig_snap)
        free_cuda()
        n_chg = apply_dlm_patch(model, vecs, mode, lidx, k, alpha)
        res = evaluate_math_dataset(
            model, tokenizer, gen_items,
            out_jsonl=OUT_DIR / f"dlm_{name}.jsonl",
            max_new_tokens=1536, batch_size=16,
            enable_thinking=True, do_sample=False,
            tag=name, save_full_text=False,
        )
        rec = {
            "name": name, "mode": mode, "layers": lidx, "k_cols": k, "alpha": alpha,
            "changed_params": n_chg, "pct_total": round(100.0 * n_chg / total_params, 5),
            "acc_pct": res["accuracy_pct"], "boxed_pct": res["boxed_rate_pct"],
            "timeout_pct": res["timeout_rate_pct"], "loop_pct": res["loop_rate_pct"],
            "think_close_pct": res["think_close_rate_pct"], "mean_tokens": res["mean_gen_tokens"],
            "wall_sec": res["wall_sec"],
        }
        results.append(rec)
        print(
            f"  >> {name:28s} | acc={rec['acc_pct']:5.1f}% | box={rec['boxed_pct']:5.1f}% | "
            f"t/o={rec['timeout_pct']:5.1f}% | loop={rec['loop_pct']:5.1f}% | "
            f"</t>={rec['think_close_pct']:5.1f}% | tok={rec['mean_tokens']:6.0f} ({rec['wall_sec']:.0f}s)"
        )
        (OUT_DIR / "dlm_patch_search.json").write_text(
            json.dumps({"base_temp06": s_t06, "base_nothink": s_nt, "patches": results}, indent=2),
            encoding="utf-8",
        )
    restore_layer_weights(model, orig_snap)
    print("\nDONE! Saved outputs/dlm_patch_search.json")


if __name__ == "__main__":
    main()
