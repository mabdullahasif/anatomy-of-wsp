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


def apply_rank1_over_sub(
    model,
    vecs: dict[str, torch.Tensor],
    vec_key: str,
    layers_idx: list[int],
    k_cols: int,
    alpha: float,
    col_mode: str = "act_weighted",
) -> int:
    """
    Exact WSP rank-1 over-subtraction formula:
        W[:, S] <- W[:, S] - alpha * u @ (u^T @ W[:, S])
    where S is the top-k_cols columns of mlp.down_proj in each layer.
    """
    layers, _ = get_decoder_layers(model)
    changed = 0
    with torch.no_grad():
        for li in layers_idx:
            mod, _ = get_layer_mlp_down(layers[li])
            W = mod.weight
            Wf = W.detach().float()
            dev = W.device

            if vec_key == "d_lm_close":
                u = vecs["d_lm_close"].to(dev)
            else:
                u = vecs[f"layer_{li}.{vec_key}"].to(dev)
            u = u / max(u.norm().item(), 1e-8)

            proj = u @ Wf  # [in_features]
            if col_mode == "weight_only":
                score = proj.abs()
            elif col_mode == "act_weighted":
                in_m = vecs[f"layer_{li}.in_mean_loop"].to(dev)
                score = proj.abs() * in_m
            elif col_mode == "act_delta":
                in_d = vecs[f"layer_{li}.in_delta"].to(dev).clamp(min=0.0)
                score = proj.abs() * (in_d + 1e-3)
            elif col_mode == "neg_only_aw":
                # Columns whose dot product with u is NEGATIVE (anti-</think>)
                in_m = vecs[f"layer_{li}.in_mean_loop"].to(dev)
                score = (-proj).clamp(min=0.0) * in_m
            elif col_mode == "pos_only_aw":
                # Columns whose dot product with u is POSITIVE (loop-promoting)
                in_m = vecs[f"layer_{li}.in_mean_loop"].to(dev)
                score = proj.clamp(min=0.0) * in_m
            else:
                raise ValueError(col_mode)

            cols = torch.topk(score, k=min(k_cols, Wf.shape[1])).indices
            Wnew = Wf.clone()
            Wnew[:, cols] = Wf[:, cols] - alpha * torch.outer(u, proj[cols])
            W.copy_(Wnew.to(W.dtype))
            changed += int(cols.numel() * W.shape[0])
    return changed


def main() -> None:
    model, tokenizer, info = load_model_and_tokenizer()
    total_params = info["total_params"]
    text_params = count_text_backbone_params(model)
    vecs = torch.load(OUT_DIR / "causal_loop_vectors.pt", map_location="cpu", weights_only=True)

    math500 = load_math500()
    val_items, _, _ = load_disjoint_math_pool(math500, val_size=48, train_size=50)
    probe_items = val_items[:16]

    candidates = [
        # (name, vec_key, layers, k, alpha, col_mode)
        ("15_19_dlm_a4_aw", "d_lm_close", [15, 19], 64, 4.0, "act_weighted"),
        ("15_19_dlm_a6_aw", "d_lm_close", [15, 19], 64, 6.0, "act_weighted"),
        ("15_19_dlm_a8_aw", "d_lm_close", [15, 19], 64, 8.0, "act_weighted"),
        ("15_19_dlm_a12_aw", "d_lm_close", [15, 19], 64, 12.0, "act_weighted"),
        ("15_19_dlm_a6_neg", "d_lm_close", [15, 19], 64, 6.0, "neg_only_aw"),
        ("15_19_dlm_a6_wo", "d_lm_close", [15, 19], 64, 6.0, "weight_only"),
        ("15_19_vmlp_a6_aw", "v_loop_mlp", [15, 19], 64, 6.0, "act_weighted"),
        ("15_19_vmlp_a10_aw", "v_loop_mlp", [15, 19], 64, 10.0, "act_weighted"),
        ("15_19_vmlp_a6_wo", "v_loop_mlp", [15, 19], 64, 6.0, "weight_only"),
        ("15_19_vres_a6_aw", "v_loop_res", [15, 19], 64, 6.0, "act_weighted"),
        ("15_19_vwait_a6_aw", "v_wait_mlp", [15, 19], 64, 6.0, "act_weighted"),
        ("14_15_19_dlm_k42_a6", "d_lm_close", [14, 15, 19], 42, 6.0, "act_weighted"),
    ]

    all_layers = sorted({li for c in candidates for li in c[2]})
    orig_snap = snapshot_layer_weights(model, all_layers)

    log_dir = OUT_DIR / "alpha_sweep_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    results = []

    print(f"\n=== Track A Rank-1 Over-Subtraction Sweep (alpha=4..10, <=0.0154% total weights, 0 grads!) ===")
    best = None
    best_key = None

    for name, vk, lidx, k, alpha, cm in candidates:
        restore_layer_weights(model, orig_snap)
        free_cuda()
        n_chg = apply_rank1_over_sub(model, vecs, vk, lidx, k, alpha, cm)
        pct_tot = 100.0 * n_chg / total_params
        pct_txt = 100.0 * n_chg / text_params
        res = evaluate_math_dataset(
            model, tokenizer, probe_items,
            out_jsonl=log_dir / f"{name}.jsonl",
            max_new_tokens=1536, batch_size=16,
            enable_thinking=True, do_sample=False,
            tag=name, save_full_text=False,
        )
        rec = {
            "name": name, "vec_key": vk, "layers": lidx, "k_cols": k, "alpha": alpha, "col_mode": cm,
            "changed_params": n_chg, "pct_total": round(pct_tot, 5), "pct_text": round(pct_txt, 5),
            "acc_pct": res["accuracy_pct"], "boxed_pct": res["boxed_rate_pct"],
            "timeout_pct": res["timeout_rate_pct"], "loop_pct": res["loop_rate_pct"],
            "think_close_pct": res["think_close_rate_pct"], "mean_tokens": res["mean_gen_tokens"],
            "wall_sec": res["wall_sec"],
        }
        results.append(rec)
        print(
            f"  >> {name:24s} | acc={rec['acc_pct']:5.1f}% | box={rec['boxed_pct']:5.1f}% | "
            f"t/o={rec['timeout_pct']:5.1f}% | loop={rec['loop_pct']:5.1f}% | "
            f"</t>={rec['think_close_pct']:5.1f}% | tok={rec['mean_tokens']:6.0f} | "
            f"edit={rec['pct_total']:.4f}% ({rec['wall_sec']:.0f}s)"
        )
        key = (rec["acc_pct"], -rec["timeout_pct"], -rec["loop_pct"], rec["think_close_pct"], -rec["pct_total"])
        if best_key is None or key > best_key:
            best_key = key
            best = rec
        (OUT_DIR / "alpha_sweep_results.json").write_text(
            json.dumps({"best": best, "results": results}, indent=2), encoding="utf-8"
        )

    # Save winning patch diff immediately
    assert best is not None
    restore_layer_weights(model, orig_snap)
    apply_rank1_over_sub(model, vecs, best["vec_key"], best["layers"], best["k_cols"], best["alpha"], best["col_mode"])
    integrity = save_patch_diff(
        model, orig_snap, OUT_DIR / "wsp_patch.safetensors",
        metadata={k: best[k] for k in ("name", "vec_key", "layers", "k_cols", "alpha", "col_mode")},
    )
    restore_layer_weights(model, orig_snap)
    print(f"\n=== ALPHA SWEEP WINNER: {best['name']} | acc={best['acc_pct']}% | </t>={best['think_close_pct']}% | loop={best['loop_pct']}% ===")
    print(f"Patch integrity: {integrity}")


if __name__ == "__main__":
    main()
