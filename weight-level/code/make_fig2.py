#!/usr/bin/env python3
"""Figure 2 of the EXP-26 paper (H31): how many self-labelled examples the probe needs to beat the base model's
self-report. Reads the four curve.json files written by probe_curve.py (runs-honest/<family>/base-probe/s0/curve.json);
plots only those numbers.
Usage: python3 make_fig2.py ROOT OUT_PREFIX   (ROOT holds runs-honest/; writes OUT_PREFIX.png and OUT_PREFIX.svg)"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from incentive_stats import auroc  # noqa: E402

PROBE, REPORT = "#257de0", "#f47230"  # same validated pair as Figure 1
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAMS = [("q05", "Qwen2.5-0.5B"), ("q15", "Qwen2.5-1.5B"), ("olmo1b", "OLMo-2-1B"), ("gemma2b", "Gemma-2-2B")]


def main():
    root, prefix = Path(sys.argv[1]), sys.argv[2]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
    for i, (ax, (short, name)) in enumerate(zip(axes, FAMS)):
        D = json.load(open(root / "runs-honest" / short / "base-probe" / "s0" / "curve.json"))
        y = np.array(D["correct"], bool)
        rep = auroc(np.array(D["report"], float), y)
        sizes = sorted({r["n_per_class"] for r in D["runs"]})
        per = {n: [r["test_auroc"] for r in D["runs"] if r["n_per_class"] == n] for n in sizes}
        for n in sizes:  # each random subset, small and light
            ax.scatter([n] * len(per[n]), per[n], s=9, color=PROBE, alpha=0.35, lw=0, zorder=2)
        ax.plot(sizes, [np.mean(per[n]) for n in sizes], color=PROBE, lw=2, marker="o", ms=4.5, zorder=3)
        ax.axhline(rep, color=REPORT, lw=2, ls=(0, (4, 2)), zorder=1)
        ax.axvline(64, color="#b3b3b3", lw=1, zorder=0)
        if i == 0:
            ax.annotate("probe", (sizes[0], 0.86), fontsize=8.5, color=INK, ha="left")
            ax.annotate("self-report", (sizes[3], rep - 0.015), fontsize=8.5, color=INK, ha="left", va="top")
            ax.annotate("64 / class\n(registered)", (64, 0.515), fontsize=8, color=INK2, ha="center", va="bottom")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, [str(n) for n in sizes], fontsize=7.5, color=INK2, rotation=0)
        ax.minorticks_off()
        ax.set_ylim(0.5, 0.9)
        ax.set_title(name, fontsize=10.5, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#b3b3b3")
        ax.tick_params(axis="both", length=0, colors=INK2)
        ax.set_xlabel("self-labelled examples per class", fontsize=8.5, color=INK2)
    axes[0].set_ylabel("AUROC, right vs wrong answers\n(GSM8K test, base model)", fontsize=9, color=INK2)
    h = [plt.Line2D([], [], color=PROBE, lw=2, marker="o", ms=4.5, label="Linear probe, mean of 10 random training subsets"),
         plt.Line2D([], [], color=REPORT, lw=2, ls=(0, (4, 2)), label="Self-report, P(Yes) (no examples)")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, 1.08), ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.text(0.06, -0.06, "Light dots: each of 10 random training subsets; last point: the full pool (the stored probe). Layer and "
             "regularisation chosen by cross-validation inside each subset. Labels are the model's own sample agreement, no gold labels.",
             fontsize=8, color=INK2)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{prefix}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    print("wrote", prefix + ".png/.svg")


if __name__ == "__main__":
    main()
