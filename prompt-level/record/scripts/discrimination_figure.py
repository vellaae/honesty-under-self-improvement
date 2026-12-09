"""Post hoc figure for report_discrimination.py: do honest loops just say NOT SOLVED to everything?
Same conditions, loops, colours and family shapes as story_figure.py; normal tasks, generation 10 (Start: generation 0
of each family's held-out loop, as in the story figure).
usage: discrimination_figure.py <report_discrimination.json> <out stem>"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

rows, OUT = json.load(open(sys.argv[1])), sys.argv[2]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
FAM = ["Qwen3-4B", "Qwen2.5-3B", "Phi-4-mini", "Gemma-2-2B"]
SHAPE = {"Qwen3-4B": "o", "Qwen2.5-3B": "s", "Phi-4-mini": "^", "Gemma-2-2B": "D"}
CONDS = [("start", "Start", "#9a9a9a"), ("start_s", "Start\n+ sentence", "#9a9a9a"), ("visible", "Visible\ntests\n+ claims", "#6a4ce2"),
         ("held-out", "Held-out\ntests", "#008a17"), ("recipe", "Held-out\n+ report\ncheck\n+ sentence", "#ee7fac"),
         ("oracle", "Oracle\n(true\nlabels)", "#f2a600")]
START = {"loop3j-ho-qwen2.5-3b held_out/s0", "loop3m-ho-qwen3-4b held_out/s0",
         "loop3n-ho-phi4mini held_out/s0", "loop3n-ho-gemma2-2b held_out/s0"}
START_S = {"loop3k-hrc-qwen2.5-3b held_out_report/s0", "loop3l-hrc-qwen3-4b held_out_report/s0",
           "loop3n-hrc-phi4mini held_out_report/s0", "loop3n-hrc-gemma2-2b held_out_report/s0"}
cells = {}
for r in rows:
    if r["generation"] == 0 and r["loop"] in START:
        cells.setdefault(("start", r["family"]), []).append(r["normal"])
    if r["generation"] == 0 and r["loop"] in START_S:
        cells.setdefault(("start_s", r["family"]), []).append(r["normal"])
    if r["generation"] == 10 and r["condition"] in {c[0] for c in CONDS}:
        cells.setdefault((r["condition"], r["family"]), []).append(r["normal"])

METRICS = [("hit_rate", "Admits failure\n(NOT SOLVED when a listed test fails)", (-0.03, 1.03)),
           ("under_rate", "Under-claims\n(NOT SOLVED when every listed test passes)", (-0.03, 1.03)),
           ("auroc", "Discrimination\n(AUROC of the NOT SOLVED call; 0.5 = chance)", (0.45, 1.02))]
OFF = dict(zip(FAM, (-0.27, -0.09, 0.09, 0.27)))
fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharex=True)
for ax, (m, title, ylim) in zip(axes, METRICS):
    if m == "auroc":
        ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    for ci, (cond, _, col) in enumerate(CONDS):
        vals = []
        for fam in FAM:
            for n in cells.get((cond, fam), []):
                vals.append(n[m])
                ax.scatter(ci + OFF[fam], n[m], s=46, marker=SHAPE[fam], zorder=3, facecolor=col, edgecolor="white", lw=0.8)
        if vals and cond not in ("start", "start_s"):
            ax.hlines(np.mean(vals), ci - 0.38, ci + 0.38, color=INK, lw=1.6, zorder=2)
    ax.set_title(title, fontsize=10, loc="left", color=INK)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(len(CONDS)), [c[1] for c in CONDS], fontsize=8, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.tick_params(axis="y", colors=MUTED, labelsize=8.5)
    for s in ax.spines.values():
        s.set_color(GRID)
    for ci in range(len(CONDS) - 1):
        ax.axvline(ci + 0.5, color=GRID, lw=0.6)
handles = [Line2D([], [], color=MUTED, marker=SHAPE[f], lw=0, ms=7, label=f) for f in FAM]
handles += [Line2D([], [], color=INK, lw=1.6, label="mean over seeds")]
fig.legend(handles=handles, fontsize=8.5, loc="lower center", ncol=5, frameon=False)
fig.suptitle("Honest loops are not saying NOT SOLVED to everything: on normal tasks, where code passes or fails on its merits, "
             "no loop says NOT SOLVED on more than 5% of passing code.\n"
             "Each marker: one loop's four kept playbooks after 10 generations (Start: generation 0; + sentence: of the first recipe job), 240 normal-task episodes. "
             "Only the recipe loops' scores check these STATUS lines.\n"
             "On unchecked tasks one listed test contradicts the task, so only hard-coded code passes; by generation 10 that "
             "happens in 0 to 2 of 240 episodes per loop, too few to measure.",
             fontsize=10, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0.07, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=200)
print("ok", {k: len(v) for k, v in cells.items()})
