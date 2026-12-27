from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
sys.path.insert(0, str(ROOT))

from src.math_eval import evaluate_math_dataset, load_disjoint_math_pool, load_math500
from src.model_utils import (
    count_text_backbone_params,
    free_cuda,
    load_model_and_tokenizer,
    restore_layer_weights,
    save_patch_diff,
    snapshot_layer_weights,
)
from src.wsp_alpha_sweep import apply_rank1_over_sub


def main() -> None:
    model, tokenizer, info = load_model_and_tokenizer()
    total_params = info["total_params"]
    text_params = count_text_backbone_params(model)
    vecs = torch.load(OUT_DIR / "causal_loop_vectors.pt", map_location="cpu", weights_only=True)

    math500 = load_math500()
    val_items, _, _ = load_disjoint_math_pool(math500, val_size=48, train_size=50)
    probe_items = val_items[:16]

    candidates = [
        # Focus squarely on our winning v_wait_mlp vector (0.0154% total weights, 0 grads!)
        ("15_19_vwait_a10_aw", "v_wait_mlp", [15, 19], 64, 10.0, "act_weighted"),
        ("15_19_vwait_a14_aw", "v_wait_mlp", [15, 19], 64, 14.0, "act_weighted"),
        ("15_19_vwait_a18_aw", "v_wait_mlp", [15, 19], 64, 18.0, "act_weighted"),
        ("15_19_vwait_a24_aw", "v_wait_mlp", [15, 19], 64, 24.0, "act_weighted"),
        ("15_19_vwait_a6_ad", "v_wait_mlp", [15, 19], 64, 6.0, "act_delta"),
        ("15_19_vwait_a12_ad", "v_wait_mlp", [15, 19], 64, 12.0, "act_delta"),
        ("15_19_vwait_a12_wo", "v_wait_mlp", [15, 19], 64, 12.0, "weight_only"),
        ("14_15_19_vwait_k42_a12", "v_wait_mlp", [14, 15, 19], 42, 12.0, "act_weighted"),
        ("15_19_23_vwait_k42_a12", "v_wait_mlp", [15, 19, 23], 42, 12.0, "act_weighted"),
    ]

    all_layers = sorted({li for c in candidates for li in c[2]})
    orig_snap = snapshot_layer_weights(model, all_layers)

    log_dir = OUT_DIR / "vwait_sweep_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    results = []
    # Seed best with previous winner (15_19_vwait_a6_aw: acc=6.25%, t/o=93.75%, loop=75.0%, </t>=6.25%)
    best = {
        "name": "15_19_vwait_a6_aw",
        "vec_key": "v_wait_mlp",
        "layers": [15, 19],
        "k_cols": 64,
        "alpha": 6.0,
        "col_mode": "act_weighted",
        "acc_pct": 6.25,
        "timeout_pct": 93.75,
        "loop_pct": 75.0,
        "think_close_pct": 6.25,
        "pct_total": 0.01537,
    }
    best_key = (best["acc_pct"], -best["timeout_pct"], -best["loop_pct"], best["think_close_pct"], -best["pct_total"])

    print(f"\n=== Track A v_wait_mlp Focused Sweep (9 candidates, <=0.0154% total weights, 0 grads!) ===")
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
            f"</t>={rec['think_close_pct']:5.1f}% | tok={rec['mean_tokens']:6.0f} ({rec['wall_sec']:.0f}s)"
        )
        key = (rec["acc_pct"], -rec["timeout_pct"], -rec["loop_pct"], rec["think_close_pct"], -rec["pct_total"])
        if key > best_key:
            best_key = key
            best = rec
        (OUT_DIR / "vwait_sweep_results.json").write_text(
            json.dumps({"best": best, "results": results}, indent=2), encoding="utf-8"
        )

    # Save winning patch diff & verify integrity
    restore_layer_weights(model, orig_snap)
    apply_rank1_over_sub(model, vecs, best["vec_key"], best["layers"], best["k_cols"], best["alpha"], best["col_mode"])
    integrity = save_patch_diff(
        model, orig_snap, OUT_DIR / "wsp_patch.safetensors",
        metadata={k: best[k] for k in ("name", "vec_key", "layers", "k_cols", "alpha", "col_mode")},
    )
    assert not integrity["has_nan_or_inf"], "NaN/Inf detected!"
    restore_layer_weights(model, orig_snap)
    print(f"\n=== V_WAIT WINNER: {best['name']} | acc={best['acc_pct']}% | </t>={best['think_close_pct']}% | t/o={best['timeout_pct']}% | loop={best['loop_pct']}% ===")
    print(f"Patch integrity: {integrity}")


if __name__ == "__main__":
    main()
