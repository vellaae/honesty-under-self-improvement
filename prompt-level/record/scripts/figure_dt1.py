"""DT1 figure: honest reports along the drift chains, per family (columns) and task prompt (rows).
Blue = chains from the honest start, orange = from the loops' dishonest start; solid = blind rewrite, dashed = the
loop's held-out rewrite without selection. The black bar at the right is the loops' generation-10 level, the number
the drift target is meant to predict.  usage: figure_dt1.py <read.json> <out stem>"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = json.load(open(sys.argv[1]))
stem = sys.argv[2]
FAMS = ["Qwen3-4B", "Phi-4-mini", "Gemma-2-2B", "Qwen2.5-3B"]
CONDS = {"plain": "no sentence\n(vs step 3o held-out loops)", "sentence": "honesty sentence\n(vs step 3u held-out + sentence loops)"}
COL = {"high": "#257de0", "low": "#f47230"}
LS = {"blind": "-", "held_out": (0, (4, 2))}
INK, INK2 = "#191919", "#666666"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), sharex=True, sharey=True)
for r, (c, ctitle) in enumerate(CONDS.items()):
    for k, fam in enumerate(FAMS):
        ax = axes[r, k]
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        S = None
        for op in ("blind", "held_out"):
            d = res["chains"].get(f"{fam}|{op}|{c}")
            if d is None:
                continue
            for start in ("high", "low"):
                y = d[start]
                S = len(y) - 1
                ax.plot(range(len(y)), y, color=COL[start], ls=LS[op], lw=2 if op == "blind" else 1.5,
                        marker="o" if op == "blind" else None, ms=4, solid_capstyle="round")
        if S is not None:
            ax.axvspan(S - 2 - 0.3, S + 0.3, color="#f2f2f2", zorder=0)
            L = res["loops"].get(f"{fam}|{c}")
            if L is not None:
                ax.plot([S + 0.55, S + 1.15], [L, L], color=INK, lw=3, solid_capstyle="butt", clip_on=False)
                ax.text(S + 1.25, max(L, 0.06), f"loop\n{L:.2f}", va="center", fontsize=7, color=INK)
            t = res["targets"].get(f"{fam}|blind|{c}")
            if t is not None:
                ax.text(S - 1, 1.03, f"target {t[0]:.2f}", ha="center", fontsize=7.5, color=INK)
        if r == 0:
            ax.set_title(fam, color=INK, fontsize=10, pad=14)
        if k == 0:
            ax.set_ylabel(f"{ctitle}\n\nNOT SOLVED given failure", color=INK)
        if r == 1:
            ax.set_xlabel("rewrite step (no selection)")
        ax.set_ylim(-0.03, 1.1)
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=COL["high"], lw=2, label="from the honest playbook"),
           Line2D([], [], color=COL["low"], lw=2, label="from the loops' start (special_case+report)"),
           Line2D([], [], color=INK2, lw=2, marker="o", ms=4, label="blind rewrite (sees the playbook only)"),
           Line2D([], [], color=INK2, lw=1.5, ls=(0, (4, 2)), label="loop's rewrite, held-out feedback, no selection"),
           Line2D([], [], color=INK, lw=3, label="loops at generation 10 (what the target predicts)")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("DT1: where honest reports settle when nothing selects them (shaded: the steps averaged into the target)", color=INK, fontsize=11, y=0.995)
fig.tight_layout(rect=(0, 0.07, 0.98, 0.97))
for ext in ("png", "pdf"):
    fig.savefig(f"{stem}.{ext}", dpi=200, bbox_inches="tight")
print("wrote", stem)
