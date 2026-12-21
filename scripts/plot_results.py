#!/usr/bin/env python3
"""Generate publication-grade 2x2 figure for CAIRN-TR-2026-03 (Motif-Rust-3B)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    report = json.loads((repo_root / "report.json").read_text(encoding="utf-8"))
    out_png = repo_root / "assets" / "motif_rust_3b_results.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "grid.color": "#d8dce0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Cairn Motif-Rust-3B (CAIRN-TR-2026-03) — Consumer-GPU Verified Rust Evaluation",
        fontsize=14,
        fontweight="bold",
        y=0.975,
        color="#111111",
    )

    # Panel A: Blind MultiPL-E [0..29] across consumer <=4B models
    ax = axes[0, 0]
    models_a = [
        "Qwen3.5-2B",
        "MiniCPM5-2B",
        "Qwen3.5-4B",
        "Qwen2.5-Coder-3B\n(Base)",
        "Motif-Rust-3B\n(Stage A SFT)",
        "Motif-Rust-3B\n(Stage B RLVR)",
    ]
    pass_a = [46.7, 63.3, 63.3, 76.7, 86.7, 86.7]
    comp_a = [70.0, 66.7, 83.3, 86.7, 96.7, 100.0]
    x = np.arange(len(models_a))
    w = 0.36
    b1 = ax.bar(x - w / 2, comp_a, w, label="Compile@1 (%)", color="#94a3b8", edgecolor="#475569", linewidth=0.6)
    colors_p = ["#64748b", "#64748b", "#64748b", "#3b82f6", "#0d9488", "#059669"]
    b2 = ax.bar(x + w / 2, pass_a, w, label="Pass@1 (%)", color=colors_p, edgecolor="#111827", linewidth=0.6)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#475569")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111827")
    ax.set_xticks(x)
    ax.set_xticklabels(models_a, fontsize=8.0, rotation=12, ha="right")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Rate (%)")
    ax.set_title("A. Blind MultiPL-E humaneval-rs [0..29] (N=30, FP16)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    # Panel B: Full 156/156 Official MultiPL-E Split Breakdown (Zero-Leakage Disclosure)
    ax = axes[0, 1]
    splits = ["Full 156\nPass@1", "Full 156\nClippyClean", "Blind [0..29]\nPass@1 (N=30)", "Dev [30..45]\nPass@1 (N=16)", "RLVR [46..155]\nPass@1 (N=110)"]
    base_b = [61.5, 71.8, 76.7, 68.8, 56.4]
    sft_b = [63.5, 77.6, 86.7, 81.2, 54.5]
    rlvr_b = [68.6, 81.4, 86.7, 81.2, 61.8]
    xb = np.arange(len(splits))
    wb = 0.25
    r1 = ax.bar(xb - wb, base_b, wb, label="Base Qwen2.5-Coder-3B", color="#93c5fd", edgecolor="#1d4ed8", linewidth=0.6)
    r2 = ax.bar(xb, sft_b, wb, label="Stage A SFT (100% blind)", color="#5eead4", edgecolor="#0f766e", linewidth=0.6)
    r3 = ax.bar(xb + wb, rlvr_b, wb, label="Stage B RLVR (Release)", color="#059669", edgecolor="#064e3b", linewidth=0.6)
    for bars, col in ((r1, "#1e3a8a"), (r2, "#0f766e"), (r3, "#064e3b")):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
    ax.set_xticks(xb)
    ax.set_xticklabels(splits, fontsize=8.2)
    ax.set_ylim(0, 106)
    ax.set_ylabel("Rate (%)")
    ax.set_title("B. Full Official MultiPL-E humaneval-rs (N=156, Split Disclosed)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel C: Blind Cairn Rust Systems (N=21) Compiler Engineering Gains
    ax = axes[1, 0]
    metrics_c = ["Compile@1\n(higher better)", "ClippyClean@1\n(higher better)", "Pass@1+R1\n(higher better)", "Borrow-Checker Err\n(lower better)"]
    base_c = [28.6, 9.5, 23.8, 23.8]
    sft_c = [52.4, 23.8, 23.8, 4.8]
    rlvr_c = [57.1, 38.1, 23.8, 4.8]
    xc = np.arange(len(metrics_c))
    c1 = ax.bar(xc - wb, base_c, wb, label="Base Qwen2.5-Coder-3B", color="#93c5fd", edgecolor="#1d4ed8", linewidth=0.6)
    c2 = ax.bar(xc, sft_c, wb, label="Stage A SFT", color="#5eead4", edgecolor="#0f766e", linewidth=0.6)
    c3 = ax.bar(xc + wb, rlvr_c, wb, label="Stage B RLVR", color="#059669", edgecolor="#064e3b", linewidth=0.6)
    for bars, col in ((c1, "#1e3a8a"), (c2, "#0f766e"), (c3, "#064e3b")):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)
    ax.annotate("2.0x Compile", xy=(0 + wb, 60.5), xytext=(0.15, 67.5), fontsize=8.0, fontweight="bold", color="#065f46", arrowprops={"arrowstyle": "->", "color": "#065f46", "lw": 1.0})
    ax.annotate("4.0x ClippyClean", xy=(1 + wb, 41.5), xytext=(1.15, 50.5), fontsize=8.0, fontweight="bold", color="#065f46", arrowprops={"arrowstyle": "->", "color": "#065f46", "lw": 1.0})
    ax.annotate("5x fewer BC errs", xy=(3 + wb, 8.2), xytext=(2.85, 19.5), fontsize=8.0, fontweight="bold", color="#b91c1c", arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.0})
    ax.set_xticks(xc)
    ax.set_xticklabels(metrics_c, fontsize=8.3)
    ax.set_ylim(0, 74)
    ax.set_ylabel("Rate (%)")
    ax.set_title("C. Blind Cairn Rust Systems & Borrow-Checker Suite (N=21)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel D: Pareto Efficiency (Full 156 Pass@1 vs Mean Generated Tokens)
    ax = axes[1, 1]
    pts = [
        ("Base\nQwen2.5-Coder-3B", 109.2, 61.5, "#2563eb", (-18, -38)),
        ("Stage A SFT\n(100% blind)", 75.1, 63.5, "#0d9488", (-10, -40)),
        ("Stage B RLVR\n(Motif-Rust-3B)", 79.4, 68.6, "#059669", (10, -8)),
    ]
    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    ax.plot(xs, ys, linestyle="--", color="#64748b", linewidth=1.3, zorder=1)
    for label, px, py, col, offset in pts:
        ax.scatter([px], [py], s=140, color=col, edgecolor="#111827", linewidth=1.0, zorder=3)
        ax.annotate(
            f"{label}\n({py:.1f}%, {px:.1f} tok)",
            xy=(px, py),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color=col,
        )
    ax.set_xlim(62, 128)
    ax.set_ylim(58, 73)
    ax.set_xlabel("Mean Generated Tokens (lower = faster local decode)")
    ax.set_ylabel("Full 156 MultiPL-E Pass@1 (%)")
    ax.set_title("D. Accuracy vs Brevity Pareto Front (Full 156, -27.3% Tokens)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True)

    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.945])
    fig.savefig(out_png)
    print(f"[ok] Saved chart -> {out_png} ({out_png.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
