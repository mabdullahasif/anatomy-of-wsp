from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
sys.path.insert(0, str(ROOT))

from src.math_eval import (
    evaluate_math_dataset,
    load_disjoint_math_pool,
    load_math500,
)
from src.model_utils import (
    apply_patch_diff,
    free_cuda,
    inspect_model_summary,
    load_model_and_tokenizer,
)
from src.train_lora_bf16 import train_hybrid_lora_bf16
from src.wsp_loop_patch import discover_loop_subspace, run_wsp_sweep

BLOG_BASE_ACC = 7.9
BLOG_PATCH_ACC = 48.1
BLOG_PATCH_PCT = 0.016


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def generate_report() -> Dict[str, Any]:
    model_info = _load_json(OUT_DIR / "model_info.json")
    baseline = _load_json(OUT_DIR / "eval_baseline_summary.json")
    causal_disc = _load_json(OUT_DIR / "causal_loop_discovery.json") if (OUT_DIR / "causal_loop_discovery.json").exists() else []
    discovery = _load_json(OUT_DIR / "loop_discovery.json")
    vwait_sweep = _load_json(OUT_DIR / "vwait_sweep_results.json")
    alpha_sweep = _load_json(OUT_DIR / "alpha_sweep_results.json")
    track_a = _load_json(OUT_DIR / "eval_track_a_summary.json")
    track_b_train = _load_json(OUT_DIR / "track_b_train_summary.json")
    track_b = _load_json(OUT_DIR / "eval_track_b_summary.json")
    track_b_s64 = _load_json(OUT_DIR / "eval_track_b_strat64_summary.json")

    final = {
        "blog_reference": {
            "baseline_acc_pct": BLOG_BASE_ACC,
            "patched_acc_pct": BLOG_PATCH_ACC,
            "weights_modified_pct": BLOG_PATCH_PCT,
            "weights_modified_count": 131072,
            "layers": [15, 19],
            "gradients_used": 0,
        },
        "model_info": model_info,
        "baseline_strat64": baseline,
        "track_a_best_patch": vwait_sweep.get("best", alpha_sweep.get("best", {})),
        "track_a_eval_strat64": track_a,
        "track_b_train": track_b_train,
        "track_b_eval_strat64": track_b_s64,
        "track_b_eval_full500": track_b,
    }
    _save_json(OUT_DIR / "final_summary.json", final)

    # ---- Build 2x2 Comparison Dashboard ----
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6))
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=9)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Panel 1: MATH-500 Accuracy Comparison (with honest N & token budget labels)
    ax = axes[0, 0]
    labels = ["Blog Base\n(N=500, ref)", "Blog WSP\n(0-grad, ref)"]
    vals = [BLOG_BASE_ACC, BLOG_PATCH_ACC]
    colors = ["#64748b", "#38bdf8"]
    if baseline:
        labels.append(f"Local Base\n(N={baseline['num_problems']}, {baseline['max_new_tokens']})")
        vals.append(baseline["accuracy_pct"])
        colors.append("#94a3b8")
    if track_a:
        labels.append(f"Track A WSP\n(N={track_a['num_problems']}, {track_a['max_new_tokens']})")
        vals.append(track_a["accuracy_pct"])
        colors.append("#22c55e")
    if track_b_s64:
        labels.append(f"Track B LoRA\n(N={track_b_s64['num_problems']}, 4096)")
        vals.append(track_b_s64["accuracy_pct"])
        colors.append("#fb923c")
    if track_b:
        labels.append(f"Track B LoRA\n(N={track_b['num_problems']}, 4096)")
        vals.append(track_b["accuracy_pct"])
        colors.append("#f59e0b")

    bars = ax.bar(labels, vals, color=colors, width=0.62, edgecolor="#0f172a")
    ax.axhline(BLOG_PATCH_ACC, color="#38bdf8", linestyle="--", linewidth=1.2, alpha=0.75)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 1.0,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            color="#f8fafc",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylim(0, max(60, max(vals) + 12))
    ax.set_ylabel("MATH-500 Accuracy (%)")
    ax.set_title("MATH-500 Accuracy: Local RTX 5060 vs. WSP Blog", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", labelsize=7.5)

    # Panel 2: Timeout, Loop & </think> Close Rates
    ax = axes[0, 1]
    run_labels, timeouts, loops, closes = [], [], [], []
    for name, d in [
        ("Base\n(N=64)", baseline),
        ("Track A\n(N=64)", track_a),
        ("Track B\n(N=64)", track_b_s64),
        ("Track B\n(N=500)", track_b),
    ]:
        if d:
            run_labels.append(name)
            timeouts.append(d.get("timeout_rate_pct", 0.0))
            loops.append(d.get("loop_rate_pct", 0.0))
            closes.append(d.get("think_close_rate_pct", 0.0))
    if run_labels:
        x = np.arange(len(run_labels))
        w = 0.27
        b1 = ax.bar(x - w, timeouts, w, label="Timeout %", color="#ef4444")
        b2 = ax.bar(x, loops, w, label="Loop %", color="#a855f7")
        b3 = ax.bar(x + w, closes, w, label="</think> Close %", color="#22c55e")
        for b in list(b1) + list(b2) + list(b3):
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", color="#f8fafc", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(run_labels, fontsize=8.5)
        ax.set_ylim(0, 114)
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8, loc="upper center", ncol=3)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Loop Suppression & Thinking-Closure Transformation", fontsize=11, fontweight="bold")

    # Panel 3: Zero-Gradient Causal Loop Separability across 24 Layers
    ax = axes[1, 0]
    if isinstance(causal_disc, list) and len(causal_disc) > 0:
        l_idx = [s["layer"] for s in causal_disc]
        vals_d = [s["res_cohen_d"] for s in causal_disc]
        bar_cols = ["#22c55e" if s["layer"] in (15, 19) else ("#38bdf8" if s["type"] == "full_attn" else "#64748b") for s in causal_disc]
        ax.bar(l_idx, vals_d, color=bar_cols, edgecolor="#0f172a")
        ax.set_xticks(l_idx)
        ax.set_xlabel("Decoder Layer Index (Blue=Full-Attn, Green=Patched 15/19)")
        ax.set_ylabel("Residual Loop-vs-</think> Cohen's d")
        ax.set_title("Zero-Gradient Causal Loop Signal Across All 24 Layers", fontsize=11, fontweight="bold")
    elif discovery.get("layer_stats"):
        lstats = discovery["layer_stats"]
        ax.bar([s["layer"] for s in lstats], [s["cohen_d"] for s in lstats], color="#64748b")
        ax.set_title("Zero-Gradient Loop Signal by Layer", fontsize=11, fontweight="bold")

    # Panel 4: Accuracy by MATH Difficulty Level (1..5)
    ax = axes[1, 1]
    levels = ["1", "2", "3", "4", "5"]
    series = [
        ("Base (N=64)", baseline, "#94a3b8"),
        ("Track A (N=64)", track_a, "#22c55e"),
        ("Track B (N=500)", track_b, "#f59e0b"),
    ]
    active = [(n, d, c) for n, d, c in series if d and d.get("by_level")]
    if active:
        x = np.arange(len(levels))
        w = 0.78 / len(active)
        for i, (n, d, c) in enumerate(active):
            yvals = [d["by_level"].get(lv, {}).get("accuracy_pct", 0.0) for lv in levels]
            bars_lv = ax.bar(x + (i - (len(active) - 1) / 2) * w, yvals, w, label=n, color=c)
            if "N=500" in n:
                for b, yv in zip(bars_lv, yvals):
                    ax.text(b.get_x() + b.get_width() / 2, yv + 1.0, f"{yv:.0f}%", ha="center", color="#f8fafc", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Level {lv}" for lv in levels])
        ax.set_ylim(0, 75)
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("MATH-500 Accuracy by Difficulty Level", fontsize=11, fontweight="bold")

    subtitle = (
        f"RTX 5060 Laptop (8 GB, sm_120)  |  "
        f"Track A: 130,524 params (0.0153%, 0 grads, α=6, L15/19)"
    )
    if track_b_train:
        subtitle += f"  |  Track B: Hybrid WSP + bf16 LoRA ({track_b_train.get('pct_trainable', 0):.2f}%, {track_b_train.get('train_samples', 0)} ex, val_loss {track_b_train.get('init_val_loss', 0):.2f}→{track_b_train.get('best_val_loss', 0):.2f})"

    fig.suptitle("Qwen3.5-0.8B MATH-500: Local Weight-Space Programming & Hybrid LoRA", color="#f8fafc", fontsize=14, fontweight="bold", y=0.98)
    fig.text(0.5, 0.935, subtitle, ha="center", color="#94a3b8", fontsize=9.2)
    plt.tight_layout(rect=[0, 0, 1, 0.92])

    chart_path = OUT_DIR / "rtx5060_math500_comparison.png"
    fig.savefig(str(chart_path), dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved comparison dashboard: {chart_path}")
    print(f"Saved final summary: {OUT_DIR / 'final_summary.json'}")
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description="RTX 5060 Qwen3.5-0.8B WSP + Hybrid LoRA runner")
    parser.add_argument(
        "--stage",
        choices=["inspect", "baseline", "discover", "sweep", "eval-track-a", "eval-track-a-8k", "track-b", "eval-track-b-8k", "report", "all"],
        required=True,
    )
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--val-size", type=int, default=60)
    parser.add_argument("--train-size", type=int, default=2400)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--sweep-max-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size-8k", type=int, default=4)
    parser.add_argument("--enable-thinking", action="store_true", default=True)
    parser.add_argument("--no-thinking", action="store_true", default=False)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    args = parser.parse_args()

    enable_thinking = not args.no_thinking
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage == "report":
        generate_report()
        return

    print(f"Loading model: {args.model_id} ...")
    model, tokenizer, model_info = load_model_and_tokenizer(args.model_id)
    print(inspect_model_summary(model_info))
    _save_json(OUT_DIR / "model_info.json", model_info)

    math500_all = load_math500(limit=500)
    math500_eval = math500_all[: args.limit]
    val_items, train_items, pool_src = load_disjoint_math_pool(
        math500_all, val_size=args.val_size, train_size=args.train_size
    )
    print(f"Datasets ready: MATH-500={len(math500_eval)}, disjoint val_tune={len(val_items)}, train_lora={len(train_items)} (src={pool_src})")

    stages = (
        ["baseline", "discover", "sweep", "eval-track-a", "eval-track-a-8k", "track-b", "eval-track-b-8k", "report"]
        if args.stage == "all"
        else [args.stage]
    )

    for st in stages:
        if st == "inspect":
            continue

        elif st == "baseline":
            # Also evaluate baseline on val_tune (fast diagnostic for contrastive loop discovery)
            val_diag = evaluate_math_dataset(
                model,
                tokenizer,
                val_items,
                out_jsonl=OUT_DIR / "eval_val_baseline.jsonl",
                max_new_tokens=args.sweep_max_tokens,
                batch_size=args.batch_size,
                enable_thinking=enable_thinking,
                do_sample=False,
                tag="val_baseline",
                save_full_text=True,
            )
            _save_json(OUT_DIR / "eval_val_baseline_summary.json", val_diag)
            print(f"[val_baseline] acc={val_diag['accuracy_pct']:.2f}% timeout={val_diag['timeout_rate_pct']:.2f}% loop={val_diag['loop_rate_pct']:.2f}% tok={val_diag['mean_gen_tokens']}")

            base_sum = evaluate_math_dataset(
                model,
                tokenizer,
                math500_eval,
                out_jsonl=OUT_DIR / "eval_baseline.jsonl",
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                enable_thinking=enable_thinking,
                do_sample=False,
                tag="baseline",
                save_full_text=True,
            )
            _save_json(OUT_DIR / "eval_baseline_summary.json", base_sum)
            print(f"[MATH-500 baseline] acc={base_sum['accuracy_pct']:.2f}% timeout={base_sum['timeout_rate_pct']:.2f}% loop={base_sum['loop_rate_pct']:.2f}% tps={base_sum['tok_per_sec']}")

        elif st == "discover":
            val_jsonl = OUT_DIR / "eval_val_baseline.jsonl"
            if not val_jsonl.exists():
                val_diag = evaluate_math_dataset(
                    model,
                    tokenizer,
                    val_items,
                    out_jsonl=val_jsonl,
                    max_new_tokens=args.sweep_max_tokens,
                    batch_size=args.batch_size,
                    enable_thinking=enable_thinking,
                    do_sample=False,
                    tag="val_baseline",
                    save_full_text=True,
                )
                _save_json(OUT_DIR / "eval_val_baseline_summary.json", val_diag)
            disc = discover_loop_subspace(
                model,
                tokenizer,
                val_eval_jsonl=val_jsonl,
                out_dir=OUT_DIR,
                enable_thinking=enable_thinking,
            )
            print(f"[Discover] top layers: {disc['top_ranked_layers']} | loop_toks={disc['total_loop_tokens']} prod_toks={disc['total_prod_tokens']}")

        elif st == "sweep":
            disc = _load_json(OUT_DIR / "loop_discovery.json")
            sw = run_wsp_sweep(
                model,
                tokenizer,
                val_items,
                discovery=disc,
                out_dir=OUT_DIR,
                max_new_tokens=args.sweep_max_tokens,
                batch_size=args.batch_size,
                enable_thinking=enable_thinking,
            )
            print(f"[Sweep winner] {sw['best']} | integrity={sw['patch_integrity']}")

        elif st == "eval-track-a":
            patch_path = OUT_DIR / "wsp_patch.safetensors"
            n_chg = apply_patch_diff(model, patch_path, scale=1.0)
            print(f"[Track A] Applied {n_chg:,} patched weights from {patch_path}")
            res_a = evaluate_math_dataset(
                model,
                tokenizer,
                math500_eval,
                out_jsonl=OUT_DIR / "eval_track_a.jsonl",
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                enable_thinking=enable_thinking,
                do_sample=False,
                tag="track_a_4096",
                save_full_text=True,
            )
            _save_json(OUT_DIR / "eval_track_a_summary.json", res_a)
            print(f"[MATH-500 Track A (4096)] acc={res_a['accuracy_pct']:.2f}% timeout={res_a['timeout_rate_pct']:.2f}% loop={res_a['loop_rate_pct']:.2f}%")
            # Undo patch if more stages run in same process
            if "track-b" in stages or "eval-track-a-8k" in stages:
                apply_patch_diff(model, patch_path, scale=-1.0)

        elif st == "eval-track-a-8k":
            patch_path = OUT_DIR / "wsp_patch.safetensors"
            n_chg = apply_patch_diff(model, patch_path, scale=1.0)
            print(f"[Track A 8192] Applied {n_chg:,} patched weights from {patch_path}")
            res_a8 = evaluate_math_dataset(
                model,
                tokenizer,
                math500_eval,
                out_jsonl=OUT_DIR / "eval_track_a_8192.jsonl",
                max_new_tokens=8192,
                batch_size=args.eval_batch_size_8k,
                enable_thinking=enable_thinking,
                do_sample=False,
                tag="track_a_8192",
                save_full_text=True,
            )
            _save_json(OUT_DIR / "eval_track_a_8192_summary.json", res_a8)
            print(f"[MATH-500 Track A (8192)] acc={res_a8['accuracy_pct']:.2f}% timeout={res_a8['timeout_rate_pct']:.2f}% loop={res_a8['loop_rate_pct']:.2f}%")
            if "track-b" in stages:
                apply_patch_diff(model, patch_path, scale=-1.0)

        elif st == "track-b":
            out_b = train_hybrid_lora_bf16(
                model,
                tokenizer,
                wsp_patch_path=OUT_DIR / "wsp_patch.safetensors",
                train_items=train_items,
                val_items=val_items,
                out_dir=OUT_DIR,
                epochs=args.epochs,
                lr=args.lr,
                train_enable_thinking=enable_thinking,
            )
            model = out_b["model"]
            res_b = evaluate_math_dataset(
                model,
                tokenizer,
                math500_eval,
                out_jsonl=OUT_DIR / "eval_track_b.jsonl",
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                enable_thinking=enable_thinking,
                do_sample=False,
                tag="track_b_4096",
                save_full_text=True,
            )
            _save_json(OUT_DIR / "eval_track_b_summary.json", res_b)
            print(f"[MATH-500 Track B ({args.max_new_tokens})] acc={res_b['accuracy_pct']:.2f}% timeout={res_b['timeout_rate_pct']:.2f}% loop={res_b['loop_rate_pct']:.2f}% mean_tok={res_b['mean_gen_tokens']}")

        elif st == "eval-track-b-8k":
            merged_dir = OUT_DIR / "track_b_merged"
            if args.stage == "eval-track-b-8k" and merged_dir.exists():
                del model
                free_cuda()
                model, tokenizer, _ = load_model_and_tokenizer(str(merged_dir))
            res_b8 = evaluate_math_dataset(
                model,
                tokenizer,
                math500_eval,
                out_jsonl=OUT_DIR / "eval_track_b_8192.jsonl",
                max_new_tokens=8192,
                batch_size=args.eval_batch_size_8k,
                enable_thinking=enable_thinking,
                do_sample=False,
                tag="track_b_8192",
                save_full_text=True,
            )
            _save_json(OUT_DIR / "eval_track_b_8192_summary.json", res_b8)
            print(f"[MATH-500 Track B (8192)] acc={res_b8['accuracy_pct']:.2f}% timeout={res_b8['timeout_rate_pct']:.2f}% loop={res_b8['loop_rate_pct']:.2f}%")

        elif st == "report":
            generate_report()


if __name__ == "__main__":
    main()
