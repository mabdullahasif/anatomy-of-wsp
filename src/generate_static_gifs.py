from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

OUT = Path(r"E:\wsp-rtx5060\outputs")
LC = OUT / "track_b_longcot"
ASSETS = OUT / "paper_assets"
ASSETS.mkdir(parents=True, exist_ok=True)

C_GRAY = "#64748b"
C_BLUE = "#0284c7"
C_TEAL = "#0d9488"
C_GREEN = "#16a34a"
C_AMBER = "#d97706"
C_ORANGE = "#ea580c"
C_PURPLE = "#7c3aed"
C_PINK = "#db2777"
C_RED = "#dc2626"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "#0f172a",
    "axes.labelcolor": "#0f172a",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
})


def _lj(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def make_fig6_progression() -> Path:
    base = _lj(OUT / "eval_baseline_summary.json")
    ta = _lj(OUT / "eval_track_a_summary.json")
    tb1_500 = _lj(OUT / "eval_track_b_summary.json")
    tb1_s64 = _lj(OUT / "eval_track_b_strat64_summary.json")
    lc_g = _lj(LC / "eval_strat64_greedy_4096_summary.json")
    lc_t06 = _lj(LC / "eval_strat64_t06_4096_summary.json")
    unlock = _lj(LC / "unlock_results.json")

    stages = [
        ("Local Base\n(2k, greedy)", base["accuracy_pct"], base["think_close_rate_pct"], "#94a3b8"),
        ("Track A WSP\n(0.015%, 0-grad)", ta["accuracy_pct"], ta["think_close_rate_pct"], C_GREEN),
        ("TB-v1 Terse\n(N=500, 4k)", tb1_500["accuracy_pct"], tb1_500["think_close_rate_pct"], C_AMBER),
        ("TB-v1 Terse\n(N=64, 4k)", tb1_s64["accuracy_pct"], tb1_s64["think_close_rate_pct"], C_ORANGE),
        ("OpenR1 R1\n(4k, greedy)", lc_g["accuracy_pct"], lc_g["think_close_rate_pct"], "#818cf8"),
        ("OpenR1 R1\n(4k, t=0.6)", lc_t06["accuracy_pct"], lc_t06["think_close_rate_pct"], C_PURPLE),
        ("R1+rp1.08\n(4k, t=0.6)", unlock["longcot_rp108_4096"]["accuracy_pct"], unlock["longcot_rp108_4096"]["think_close_rate_pct"], C_PINK),
        ("R1+rp1.08\n(8k, t=0.6)", unlock["longcot_rp108_4096_8192"]["accuracy_pct"], unlock["longcot_rp108_4096_8192"]["think_close_rate_pct"], C_RED),
    ]
    labels, vals, closes, cols = zip(*stages)
    x = np.arange(len(stages))

    fig, ax = plt.subplots(figsize=(10.6, 5.0))
    bars = ax.bar(x, vals, color=cols, width=0.62, edgecolor="white", linewidth=0.8, zorder=3)
    ax.plot(x, vals, color="#0f172a", linestyle="-", marker="o", linewidth=1.2, markersize=4.5, alpha=0.55, zorder=4, label="Local progression trend")
    ax.axhline(48.1, color=C_BLUE, linestyle="--", linewidth=1.4, zorder=2, label="Blog 0-grad WSP reference (48.1%)")
    ax.axhline(7.9, color=C_GRAY, linestyle=":", linewidth=1.1, zorder=2, label="Blog baseline reference (7.9%)")

    for b, v, cl in zip(bars, vals, closes):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 1.2,
            f"{v:.1f}%\n(</t>: {cl:.0f}%)",
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0f172a",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, 58)
    ax.set_ylabel("MATH-500 Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Figure 6. Step-by-Step Experiment Progression vs. WSP Blog Reference", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.3)
    plt.tight_layout()
    out = ASSETS / "fig6_experiment_progression.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig7_layers() -> Path:
    causal = _lj(OUT / "causal_loop_discovery.json")
    n = len(causal)
    res_d = [r["res_cohen_d"] for r in causal]
    cols = [C_GREEN if r["layer"] in (15, 19) else (C_BLUE if r["type"] == "full_attn" else "#94a3b8") for r in causal]

    fig, ax = plt.subplots(figsize=(10.6, 4.7))
    bars = ax.bar(range(n), res_d, color=cols, edgecolor="white", linewidth=0.6, width=0.74, zorder=3)

    # Annotate key layers cleanly with zero overlap
    annos = [
        (14, "Peak AUROC\n0.987", (13.1, res_d[14] + 0.36), "#0f172a"),
        (15, "Patched L15\nd=3.17", (15.55, res_d[15] + 0.68), C_GREEN),
        (19, "Patched L19\nd=3.10", (19.0, res_d[19] + 0.45), C_GREEN),
        (22, "Peak d\n3.57", (22.0, res_d[22] + 0.22), "#0f172a"),
    ]
    for li, note, xy_t, col in annos:
        ax.annotate(
            note,
            xy=(li, res_d[li] + 0.02),
            xytext=xy_t,
            ha="center", va="bottom", fontsize=7.2, fontweight="bold",
            color=col,
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.75),
        )

    ax.set_xticks(range(n))
    ax.set_xticklabels([str(i) for i in range(n)], fontsize=8.0)
    ax.set_ylim(0, 4.9)
    ax.set_xlabel("Qwen3.5-0.8B Decoder Layer Index (0–23)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Loop-vs-</think> Cohen's d (Residual)", fontsize=10.5, fontweight="bold")
    ax.set_title("Figure 7. Zero-Gradient Causal Loop-Signal Scan Across All 24 Hybrid Layers", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        handles=[
            Patch(facecolor="#94a3b8", label="Linear-Attn / GatedDeltaNet (18 layers)"),
            Patch(facecolor=C_BLUE, label="Full-Attn ([3, 7, 11, 15, 19, 23])"),
            Patch(facecolor=C_GREEN, label="Patched L15 & L19 (130,524 params, 0.0153%)"),
        ],
        loc="upper left", ncol=3, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.0,
    )
    plt.tight_layout()
    out = ASSETS / "fig7_loop_vs_closure_layers.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig8_alpha() -> Path:
    pts = [
        ("Base\n(α = 0)\n[0%]", 89.6, 0.0, "#94a3b8"),
        ("L15/19\n(α = 6)\n[0.0153%]", 75.0, 6.25, C_GREEN),
        ("L15/19\n(α = 10)\n[0.0154%]", 93.75, 0.0, C_BLUE),
        ("L15/19\n(α = 14)\n[0.0154%]", 87.5, 0.0, C_BLUE),
        ("L15/19\n(α = 18)\n[0.0154%]", 75.0, 0.0, "#0284c7"),
        ("L15/19\n(α = 24)\n[0.0154%]", 37.5, 0.0, C_TEAL),
        ("L15/19/23\n(α = 12, k=42)\n[0.0151%]", 6.2, 0.0, C_PURPLE),
    ]
    labels, loops, accs, cols = zip(*pts)
    x = np.arange(len(pts))

    fig, ax = plt.subplots(figsize=(9.8, 4.7))
    bars = ax.bar(x, loops, color=cols, width=0.6, edgecolor="white", linewidth=0.8, zorder=3)
    for b, lv, av in zip(bars, loops, accs):
        txt = f"{lv:.1f}%" + (f"\n(acc: {av:.2f}%)" if av > 0 else "")
        ax.text(b.get_x() + b.get_width() / 2, lv + 1.8, txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f172a")

    ax.annotate(
        "−83.4 pp loop collapse\n(0 gradients, 129,024 params)",
        xy=(6, 13.8), xytext=(4.95, 58),
        ha="center", fontsize=8.0, fontweight="bold", color=C_PURPLE,
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f5f3ff", edgecolor="#c4b5fd", lw=0.9),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Repetition Loop Rate (%) — Disjoint Val", fontsize=10.5, fontweight="bold")
    ax.set_title("Figure 8. Zero-Gradient Loop Control via v_wait_mlp Over-Subtraction (≤0.0154% Weights)", fontsize=12.0, fontweight="bold", pad=12)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out = ASSETS / "fig8_wsp_alpha_control.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    for fn in (make_fig6_progression, make_fig7_layers, make_fig8_alpha):
        p = fn()
        print(f"Generated: {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
