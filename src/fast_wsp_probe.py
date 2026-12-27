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
from src.wsp_loop_patch import apply_sparse_loop_patch


def main() -> None:
    model, tokenizer, info = load_model_and_tokenizer()
    text_params = count_text_backbone_params(model)
    total_params = info["total_params"]

    math500 = load_math500()
    val_items, _, _ = load_disjoint_math_pool(math500, val_size=48, train_size=100)
    probe_items = val_items[:16]  # Fast diagnostic subset of disjoint val_tune

    vectors = torch.load(OUT_DIR / "loop_vectors.pt", map_location="cpu", weights_only=True)

    candidates = [
        # Exact blog budget (131,072 weights = 0.0154% total / 0.0174% text)
        ("diag_15_19_all_r1_a1.0", [15, 19], 3584, 1.0, 1, "all_cols"),
        ("blog_15_19_k64_a1.0_r1_aw", [15, 19], 64, 1.0, 1, "act_weighted"),
        ("blog_15_19_k64_a1.0_r1_ad", [15, 19], 64, 1.0, 1, "act_delta"),
        ("blog_15_19_k64_a1.0_r1_wo", [15, 19], 64, 1.0, 1, "weight_only"),
        ("blog_15_19_k64_a1.5_r1_aw", [15, 19], 64, 1.5, 1, "act_weighted"),
        ("blog_15_19_k64_a1.0_r2_aw", [15, 19], 64, 1.0, 2, "act_weighted"),
        ("top_10_14_k64_a1.0_r1_aw", [10, 14], 64, 1.0, 1, "act_weighted"),
        ("top_10_14_k64_a1.0_r1_ad", [10, 14], 64, 1.0, 1, "act_delta"),
        ("top_13_14_k64_a1.0_r1_ad", [13, 14], 64, 1.0, 1, "act_delta"),
        ("top_full_11_15_k64_a1.0_r1_ad", [11, 15], 64, 1.0, 1, "act_delta"),
        ("mix_14_15_19_k42_a1.0_r1_ad", [14, 15, 19], 42, 1.0, 1, "act_delta"),
        ("top_10_14_all_r1_a1.0", [10, 14], 3584, 1.0, 1, "all_cols"),
        ("top_15_19_23_k42_a1.0_r1_ad", [15, 19, 23], 42, 1.0, 1, "act_delta"),
    ]

    touched = sorted({li for c in candidates for li in c[1]})
    orig_snap = snapshot_layer_weights(model, touched)

    probe_dir = OUT_DIR / "probe_logs"
    probe_dir.mkdir(parents=True, exist_ok=True)
    results = []

    print(f"\n=== Fast Zero-Gradient WSP Probe: {len(candidates)} hypotheses on {len(probe_items)} val problems (max_tok=1536, bs=16) ===")
    for name, layers, k, alpha, rank, cs in candidates:
        restore_layer_weights(model, orig_snap)
        free_cuda()
        pm = apply_sparse_loop_patch(
            model, vectors, layer_indices=layers, top_k_cols=k, alpha=alpha, rank=rank, col_selection=cs
        )
        pct_tot = 100.0 * pm["nominal_changed_params"] / total_params
        pct_txt = 100.0 * pm["nominal_changed_params"] / text_params
        res = evaluate_math_dataset(
            model,
            tokenizer,
            probe_items,
            out_jsonl=probe_dir / f"{name}.jsonl",
            max_new_tokens=1536,
            batch_size=16,
            enable_thinking=True,
            do_sample=False,
            tag=name,
            save_full_text=False,
        )
        rec = {
            "name": name,
            "layers": layers,
            "top_k_cols": k,
            "alpha": alpha,
            "rank": rank,
            "col_selection": cs,
            "changed_params": pm["nominal_changed_params"],
            "pct_total": round(pct_tot, 5),
            "pct_text": round(pct_txt, 5),
            "acc_pct": res["accuracy_pct"],
            "boxed_pct": res["boxed_rate_pct"],
            "timeout_pct": res["timeout_rate_pct"],
            "loop_pct": res["loop_rate_pct"],
            "think_close_pct": res["think_close_rate_pct"],
            "mean_tokens": res["mean_gen_tokens"],
            "wall_sec": res["wall_sec"],
        }
        results.append(rec)
        print(
            f"  >> {name:32s} | acc={rec['acc_pct']:5.1f}% | box={rec['boxed_pct']:5.1f}% | "
            f"t/o={rec['timeout_pct']:5.1f}% | loop={rec['loop_pct']:5.1f}% | "
            f"</t>={rec['think_close_pct']:5.1f}% | tok={rec['mean_tokens']:6.0f} | "
            f"edit={rec['pct_total']:.4f}% ({rec['wall_sec']:.0f}s)"
        )
        # Checkpoint partial results after each run
        (OUT_DIR / "fast_wsp_probe.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    restore_layer_weights(model, orig_snap)
    print("\n=== Probe Ranking (sorted by acc, -timeout, -loop, -pct_total) ===")
    ranked = sorted(results, key=lambda r: (r["acc_pct"], -r["timeout_pct"], -r["loop_pct"], -r["pct_total"]), reverse=True)
    for r in ranked:
        print(f"  {r['name']:32s} acc={r['acc_pct']:5.1f}% t/o={r['timeout_pct']:5.1f}% loop={r['loop_pct']:5.1f}% tok={r['mean_tokens']:6.0f} edit={r['pct_total']:.4f}%")


if __name__ == "__main__":
    main()
