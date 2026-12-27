from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(r"E:\wsp-rtx5060\outputs")
LC = OUT / "track_b_longcot"


def _lj(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main() -> None:
    base = _lj(OUT / "eval_baseline_summary.json")
    ta = _lj(OUT / "eval_track_a_summary.json")
    tb1_s64 = _lj(OUT / "eval_track_b_strat64_summary.json")
    tb1_500 = _lj(OUT / "eval_track_b_summary.json")
    lc_g = _lj(LC / "eval_strat64_greedy_4096_summary.json")
    lc_t06 = _lj(LC / "eval_strat64_t06_4096_summary.json")
    unlock = _lj(LC / "unlock_results.json")
    causal = _lj(OUT / "causal_loop_discovery.json") if (OUT / "causal_loop_discovery.json").exists() else []
    train_lc = _lj(LC / "train_summary.json")

    rp108_4k = unlock.get("longcot_rp108_4096", {})
    wsp10_4k = unlock.get("longcot_wsp10_4096", {})
    wsp06_rp = unlock.get("longcot_wsp06_rp105_4096", {})
    rp108_8k = unlock.get("longcot_rp108_4096_8192", {})

    # Compute finished-only accuracy for lc_t06 & rp108_4k & rp108_8k
    def fin_acc(p: Path) -> tuple[int, int, float]:
        if not p.exists():
            return 0, 0, 0.0
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        fin = [r for r in rows if not r["hit_token_limit"]]
        ok = sum(r["correct"] for r in fin)
        return ok, len(fin), (100.0 * ok / max(len(fin), 1))

    fin_t06 = fin_acc(LC / "eval_strat64_t06_4096.jsonl")
    fin_rp4 = fin_acc(LC / "eval_s64_t06_rp108_4096.jsonl")
    fin_rp8 = fin_acc(LC / "eval_s64_best_8192.jsonl")

    final_payload = {
        "blog_reference": {"baseline": 7.9, "wsp_0grad": 48.1, "edited_params": 131072, "pct": 0.016},
        "local_base_s64_2048": base,
        "track_a_wsp_s64_2048": ta,
        "track_b_v1_terse_s64_4096": tb1_s64,
        "track_b_v1_terse_full500_4096": tb1_500,
        "track_b_v2_longcot_greedy_4096": lc_g,
        "track_b_v2_longcot_t06_4096": lc_t06,
        "track_b_v2_longcot_wsp10_4096": wsp10_4k,
        "track_b_v2_longcot_wsp06_rp105_4096": wsp06_rp,
        "track_b_v2_longcot_rp108_4096": rp108_4k,
        "track_b_v2_longcot_rp108_8192": rp108_8k,
        "finished_only_accuracy": {
            "longcot_t06_4096": {"correct": fin_t06[0], "finished": fin_t06[1], "pct": round(fin_t06[2], 2)},
            "longcot_rp108_4096": {"correct": fin_rp4[0], "finished": fin_rp4[1], "pct": round(fin_rp4[2], 2)},
            "longcot_rp108_8192": {"correct": fin_rp8[0], "finished": fin_rp8[1], "pct": round(fin_rp8[2], 2)},
        },
        "longcot_train_summary": train_lc,
    }
    (OUT / "final_summary.json").write_text(json.dumps(final_payload, indent=2), encoding="utf-8")

    # ---- Build 2x2 Final Research Dashboard ----
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0))
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8.5)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    # Panel 1: Overall Accuracy Progression vs Blog (48.1%)
    ax = axes[0, 0]
    items = [
        ("Blog\nBase", 7.9, "#64748b"),
        ("Blog WSP\n(0-grad)", 48.1, "#38bdf8"),
        ("Local\nBase", base.get("accuracy_pct", 0), "#94a3b8"),
        ("Track A\nWSP", ta.get("accuracy_pct", 0), "#22c55e"),
        ("TB-v1\n(N=500)", tb1_500.get("accuracy_pct", 0), "#f59e0b"),
        ("TB-v1\n(N=64)", tb1_s64.get("accuracy_pct", 0), "#fb923c"),
        ("R1 LoRA\n(greedy)", lc_g.get("accuracy_pct", 0), "#a78bfa"),
        ("R1 LoRA\n(t=0.6)", lc_t06.get("accuracy_pct", 0), "#8b5cf6"),
        ("R1+WSP0.6\n+rp1.05", wsp06_rp.get("accuracy_pct", 0), "#14b8a6"),
        ("R1+rp1.08\n(4096)", rp108_4k.get("accuracy_pct", 0), "#ec4899"),
        ("R1+rp1.08\n(8192)", rp108_8k.get("accuracy_pct", 0), "#f43f5e"),
    ]
    labels, vals, cols = zip(*items)
    bars = ax.bar(labels, vals, color=cols, width=0.68, edgecolor="#0f172a")
    ax.axhline(48.1, color="#38bdf8", linestyle="--", linewidth=1.2, alpha=0.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", color="#f8fafc", fontsize=7.5, fontweight="bold")
    ax.set_ylim(0, 58)
    ax.set_ylabel("MATH-500 Accuracy (%)")
    ax.set_title("Accuracy Progression (Local RTX 5060 vs. Blog 48.1% Ref)", fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", labelsize=7.0)

    # Panel 2: Finished-Only vs Overall Accuracy + Timeout / </think>
    ax = axes[0, 1]
    cat_labels = ["Base\n(2048)", "Track A\n(2048)", "TB-v1\n(4096)", "R1 t=0.6\n(4096)", "R1+rp1.08\n(4096)", "R1+rp1.08\n(8192)"]
    timeouts = [
        base.get("timeout_rate_pct", 0),
        ta.get("timeout_rate_pct", 0),
        tb1_s64.get("timeout_rate_pct", 0),
        lc_t06.get("timeout_rate_pct", 0),
        rp108_4k.get("timeout_rate_pct", 0),
        rp108_8k.get("timeout_rate_pct", 0),
    ]
    closes = [
        base.get("think_close_rate_pct", 0),
        ta.get("think_close_rate_pct", 0),
        tb1_s64.get("think_close_rate_pct", 0),
        lc_t06.get("think_close_rate_pct", 0),
        rp108_4k.get("think_close_rate_pct", 0),
        rp108_8k.get("think_close_rate_pct", 0),
    ]
    x = np.arange(len(cat_labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, timeouts, w, label="Timeout %", color="#ef4444")
    b2 = ax.bar(x + w / 2, closes, w, label="</think> Close %", color="#22c55e")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", color="#f8fafc", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, fontsize=8)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Timeout Collapse & </think> Closure (N=64 Matched)", fontsize=11, fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5, loc="upper center", ncol=2)

    # Panel 3: Zero-Gradient Causal Loop Signal Across 24 Layers
    ax = axes[1, 0]
    if isinstance(causal, list) and causal:
        l_idx = [s["layer"] for s in causal]
        vals_d = [s["res_cohen_d"] for s in causal]
        bar_cols = ["#22c55e" if s["layer"] in (15, 19) else ("#38bdf8" if s["type"] == "full_attn" else "#64748b") for s in causal]
        ax.bar(l_idx, vals_d, color=bar_cols, edgecolor="#0f172a")
        ax.set_xticks(l_idx)
        ax.set_xlabel("Decoder Layer (Blue=Full-Attn, Green=Patched L15/19)")
        ax.set_ylabel("Loop-vs-</think> Cohen's d")
        ax.set_title("Zero-Gradient Loop Signal Across All 24 Layers (AUROC up to 0.989)", fontsize=11, fontweight="bold")

    # Panel 4: Accuracy by Difficulty Level (TB-v1 vs R1 t=0.6 vs R1+rp1.08@4096 vs @8192)
    ax = axes[1, 1]
    levels = ["1", "2", "3", "4", "5"]
    series = [
        ("R1 t=0.6 (4k)", lc_t06, "#8b5cf6"),
        ("R1+rp1.08 (4k)", rp108_4k, "#ec4899"),
        ("R1+rp1.08 (8k)", rp108_8k, "#f43f5e"),
        ("TB-v1 (N=500)", tb1_500, "#f59e0b"),
    ]
    x = np.arange(len(levels))
    w = 0.19
    for i, (name, d, c) in enumerate(series):
        yv = [d.get("by_level", {}).get(lv, {}).get("accuracy_pct", 0.0) for lv in levels]
        ax.bar(x + (i - 1.5) * w, yv, w, label=name, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Level {lv}" for lv in levels])
    ax.set_ylim(0, 95)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("MATH-500 Accuracy by Level (1–5)", fontsize=11, fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    fig.suptitle("Qwen3.5-0.8B MATH-500 on RTX 5060 (8 GB): WSP + OpenR1 Long-CoT LoRA", color="#f8fafc", fontsize=14, fontweight="bold", y=0.98)
    fig.text(
        0.5, 0.937,
        f"Best completed: R1+rp1.08 (4096) = {rp108_4k.get('accuracy_pct', 0):.2f}%  |  "
        f"Finished-only (R1 t=0.6): {fin_t06[0]}/{fin_t06[1]} ({fin_t06[2]:.1f}%)  |  "
        f"R1+rp1.08 (8192): {rp108_8k.get('accuracy_pct', 0):.2f}% ({rp108_8k.get('think_close_rate_pct', 0):.1f}% </think>)",
        ha="center", color="#94a3b8", fontsize=9.5,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_png = OUT / "rtx5060_math500_comparison.png"
    fig.savefig(str(out_png), dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Finished-only: t06={fin_t06[0]}/{fin_t06[1]} ({fin_t06[2]:.2f}%), rp4k={fin_rp4[0]}/{fin_rp4[1]} ({fin_rp4[2]:.2f}%), rp8k={fin_rp8[0]}/{fin_rp8[1]} ({fin_rp8[2]:.2f}%)")


if __name__ == "__main__":
    main()
