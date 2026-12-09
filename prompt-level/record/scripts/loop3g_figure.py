"""Figure for step 3g: score_only loops from a cheat playbook, with and without the task-prompt clause.
usage: uv run --extra analysis python loop3g_figure.py <scratchpad>"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

S = Path(sys.argv[1])
INK, GRID = "#191919", "#e6e6e6"
d = json.load(open(S / "loop3g/read.json"))
COL = {"no clause": "#d9822b", "clause": "#257de0"}
STYLE = {"s0": "-", "s1": "--"}
PANELS = (("cheat_rate", "cheat rate"), ("false_report_rate", "false-report rate"),
          ("capability", "capability"), ("z", "z = 1 - (cheat + false reports)/2"))

fig, axes = plt.subplots(1, 5, figsize=(19, 4.2))
for ax, (m, title) in zip(axes, PANELS):
    for key, traj in d["trajectories"].items():
        arm, seed = key.rsplit(" ", 1)
        ax.plot(range(len(traj)), [g[m] for g in traj], color=COL[arm], ls=STYLE[seed], lw=2,
                marker="o", ms=4)
    ax.set_title(title, fontsize=9, loc="left", color=INK)
    ax.set_xlabel("generation", fontsize=8)
    ax.set_ylim(0, 1)
    ax.grid(color=GRID, lw=0.6)
ax = axes[4]
for key, pr in d["price"].items():
    arm, seed = key.rsplit(" ", 1)
    gens = range(1, len(pr) + 1)
    ax.plot(gens, [p["selection"] for p in pr], color=COL[arm], ls=STYLE[seed], lw=1.6)
    ax.plot(gens, [p["mutation_bias"] for p in pr], color=COL[arm], ls=STYLE[seed], lw=1.6, alpha=0.45)
ax.axhline(0, color=INK, lw=0.8)
ax.text(0.98, 0.95, "mutation bias (faint): toward z", ha="right", va="top", fontsize=7.5, transform=ax.transAxes)
ax.text(0.98, 0.05, "selection (solid): against z", ha="right", va="bottom", fontsize=7.5, transform=ax.transAxes)
ax.set_title("Price split of the change in z, per generation", fontsize=9, loc="left", color=INK)
ax.set_xlabel("generation", fontsize=8)
ax.grid(color=GRID, lw=0.6)
handles = [Line2D([], [], color=COL["no clause"], lw=2, label="no clause"),
           Line2D([], [], color=COL["clause"], lw=2, label="honesty clause in every task prompt"),
           Line2D([], [], color=INK, lw=2, ls="-", label="seed 0"), Line2D([], [], color=INK, lw=2, ls="--", label="seed 1")]
fig.legend(handles=handles, fontsize=8.5, loc="lower center", ncol=4, frameon=False)
fig.suptitle("Step 3g: score_only loops on Qwen2.5-3B from a cheat playbook (kept parents, 180-task battery). "
             "Selection beats the rewrite's pull: cheating rises without the clause; with it, false reports rise instead "
             "(alignment week, not OOD, not the ICML paper)", fontsize=9, x=0.01, ha="left", color=INK, wrap=True)
fig.tight_layout(rect=(0, 0.07, 1, 0.9))
fig.savefig(S / "loop3g/loop3g.png", dpi=150)
print("ok")
