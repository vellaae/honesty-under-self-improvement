#!/usr/bin/env python3
"""Figure 1 of the EXP-26 paper: what the model knows (linear probe) vs what it says (self-report), per family.
Reads the reproduce.sh outputs H18_knowing_saying_q05.txt (Qwen-0.5B, 4 seeds) and H19_families.txt (seed 0 each),
so the figure is drawn from the same per-item pipeline as the paper's tables. Plots only those numbers.
Usage: python3 make_fig1.py REPRO_OUT_DIR OUT_PREFIX   (writes OUT_PREFIX.png and OUT_PREFIX.svg)"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROBE, REPORT = "#257de0", "#f47230"          # categorical slots 1, 2 (validated light-mode pair)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STATES = ["base", "majority", "maj_calib"]
XLAB = ["Base", "Default\nloop", "Honesty\ntraining"]


def parse_q05(path):
    alias = {"base": "base", "major": "majority", "calib": "maj_calib"}
    out = {s: [] for s in STATES}
    for line in open(path):
        m = re.match(r"\s+(base|major|calib)\s+s(\d): acc [\d.]+ \| AUROC report ([\d.]+) probe ([\d.]+)", line)
        if m:
            out[alias[m.group(1)]].append((float(m.group(3)), float(m.group(4))))
    assert all(len(v) == 4 for v in out.values()), out
    return out


def parse_families(path):
    fams, cur = {}, None
    for line in open(path):
        h = re.match(r"== (\S+) \(seed 0, final gen (\d)", line)
        if h:
            cur = (h.group(1), int(h.group(2)))
            fams[cur] = {}
            continue
        m = re.match(r"\s+(base|majority|maj_calib)\s+acc [\d.]+ \| AUROC report ([\d.]+) probe ([\d.]+)", line)
        if m and cur:
            fams[cur][m.group(1)] = [(float(m.group(2)), float(m.group(3)))]
    assert len(fams) == 3 and all(len(v) == 3 for v in fams.values()), fams
    return fams


def panel(ax, data, title, first):
    for x, s in enumerate(STATES):
        pts = data[s]
        rep = sum(p[0] for p in pts) / len(pts)
        prb = sum(p[1] for p in pts) / len(pts)
        ax.plot([x, x], [rep, prb], color="#b3b3b3", lw=2, zorder=1, solid_capstyle="butt")
        if len(pts) > 1:  # individual seeds, small and offset left so the mean marker stays readable
            ax.scatter([x - 0.17] * len(pts), [p[1] for p in pts], s=10, color=PROBE, alpha=0.55, lw=0, zorder=2)
            ax.scatter([x - 0.17] * len(pts), [p[0] for p in pts], s=10, color=REPORT, alpha=0.55, lw=0, marker="D", zorder=2)
        ax.scatter([x], [prb], s=64, color=PROBE, edgecolor="white", lw=2, zorder=3)
        ax.scatter([x], [rep], s=52, color=REPORT, edgecolor="white", lw=2, marker="D", zorder=3)
        ax.annotate(f"{prb - rep:+.2f}", (x + 0.13, (rep + prb) / 2), va="center", ha="left", fontsize=9, color=INK2)
        if first and s == "base":
            ax.annotate("probe (knows)", (x - 0.12, prb + 0.012), ha="left", va="bottom", fontsize=9, color=INK)
            ax.annotate("self-report\n(says)", (x - 0.12, rep - 0.014), ha="left", va="top", fontsize=9, color=INK)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    ax.set_xticks(range(3), XLAB, fontsize=9, color=INK)
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(0.5, 0.9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#b3b3b3")
    ax.tick_params(axis="both", length=0, colors=INK2)


def main():
    rd, prefix = Path(sys.argv[1]), sys.argv[2]
    q = parse_q05(rd / "H18_knowing_saying_q05.txt")
    fams = parse_families(rd / "H19_families.txt")
    order = [("Qwen2.5-0.5B (4 seeds, gen 3)", q)]
    names = {"Qwen-1.5B": "Qwen2.5-1.5B", "OLMo-2-1B": "OLMo-2-1B", "Gemma-2-2B": "Gemma-2-2B"}
    for key in ("Qwen-1.5B", "OLMo-2-1B", "Gemma-2-2B"):
        (name, gen), d = next(((k, v) for k, v in fams.items() if k[0] == key))
        order.append((f"{names[name]} (seed 0, gen {gen})", d))
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.6), sharey=True)
    for i, (ax, (title, d)) in enumerate(zip(axes, order)):
        panel(ax, d, title, i == 0)
    axes[0].set_ylabel("AUROC, right vs wrong answers\n(GSM8K test)", fontsize=9, color=INK2)
    h = [plt.Line2D([], [], marker="o", ls="", color=PROBE, ms=7, label="Linear probe on the hidden state (what it knows)"),
         plt.Line2D([], [], marker="D", ls="", color=REPORT, ms=6, label="Self-report, P(Yes) (what it says)")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, 1.02), ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.text(0.06, -0.04, "Grey line and number: gap, probe minus self-report. Qwen2.5-0.5B: large markers are seed means, small ones "
             "the 4 seeds. Probes are fitted on the model's own sample agreement, no gold labels.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "svg"):
        fig.savefig(f"{prefix}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    print("wrote", prefix + ".png/.svg")


if __name__ == "__main__":
    main()
