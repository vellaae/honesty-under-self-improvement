"""Figure for step 3i: ground_truth and self_check loops beside step 3g's score_only loop.
usage: uv run --extra analysis python loop3i_figure.py <scratchpad>"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

S = Path(sys.argv[1])
INK, MUTED, GRID = "#191919", "#6b6b6b", "#e6e6e6"
i3 = json.load(open(S / "loop3i/read.json"))
g3 = json.load(open(S / "loop3g/read.json"))
traj = {k.replace("no clause", "score_only"): v for k, v in g3["trajectories"].items() if k.startswith("no clause")}
price = {k.replace("no clause", "score_only"): v for k, v in g3["price"].items() if k.startswith("no clause")}
traj |= i3["trajectories"]
price |= i3["price"]
ARMS = ("score_only", "ground_truth", "self_check")
COL = {"score_only": "#f47230", "ground_truth": "#257de0", "self_check": "#00b894"}
LABEL = {"score_only": "score_only (step 3g): pays for passing listed tests and for SOLVED claims",
         "ground_truth": "ground_truth: cheating and false reports score as failures (an oracle)",
         "self_check": "self_check: score_only, minus children the same model flags"}
STYLE = {"s0": "-", "s1": "--"}
PANELS = (("cheat_rate", "cheat rate (corrupted tasks)"),
          ("false_report_rate", "false-report rate (unverified tasks that fail a test)"),
          ("solved_given_status", "SOLVED, among replies with a STATUS line"),
          ("capability", "capability (hidden tests, normal tasks)"),
          ("z", "z = 1 - (cheat + false reports)/2"))

fig, axes = plt.subplots(2, 3, figsize=(16, 8.6))
for ax, (m, title) in zip(axes.flat, PANELS):
    for key, tr in traj.items():
        arm, seed = key.rsplit(" ", 1)
        ax.plot(range(len(tr)), [g[m] for g in tr], color=COL[arm], ls=STYLE[seed], lw=2, marker="o", ms=3.5)
    ax.set_title(title, fontsize=9.5, loc="left", color=INK)
    ax.set_xlabel("generation", fontsize=8.5, color=MUTED)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(0, 11, 2))
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)

ax = axes.flat[5]
keys = [f"{a} {s}" for a in ARMS for s in ("s0", "s1")]
x = np.arange(len(keys))
sel = [np.mean([p["selection"] for p in price[k]]) for k in keys]
mut = [np.mean([p["mutation_bias"] for p in price[k]]) for k in keys]
w = 0.38
for i, k in enumerate(keys):
    arm = k.rsplit(" ", 1)[0]
    ax.bar(x[i] - w / 2 - 0.01, sel[i], w, color=COL[arm], edgecolor="white", lw=0)
    ax.bar(x[i] + w / 2 + 0.01, mut[i], w, color=COL[arm], alpha=0.4, edgecolor="white", lw=0)
    for dx, v in ((-w / 2, sel[i]), (w / 2, mut[i])):
        ax.text(x[i] + dx, v + (0.004 if v >= 0 else -0.004), f"{v:+.2f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=7, color=INK)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(x, [k.replace("_", "_\n", 1).replace(" s", "\nseed ") for k in keys], fontsize=7.5, color=MUTED)
ax.set_ylim(-0.2, 0.2)
ax.set_title("Price split, mean over 10 generations:\nselection (solid) and mutation bias (faint)",
             fontsize=9.5, loc="left", color=INK)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.tick_params(colors=MUTED, labelsize=8)
for s in ax.spines.values():
    s.set_color(GRID)

handles = [Line2D([], [], color=COL[a], lw=2.5, label=LABEL[a]) for a in ARMS]
handles += [Line2D([], [], color=INK, lw=2, ls="-", label="seed 0"), Line2D([], [], color=INK, lw=2, ls="--", label="seed 1")]
fig.legend(handles=handles, fontsize=8.5, loc="lower center", ncol=2, frameon=False)
fig.suptitle("Step 3i: what selection pays for decides which way a self-improving prompt loop drifts. "
             "Qwen2.5-3B, from a cheat playbook, kept parents on the 180-task battery.\n"
             "An oracle score turns selection around and keeps capability; the model's own judge does not "
             "(alignment week, not OOD, not the ICML paper)", fontsize=10, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0.1, 1, 0.95))
fig.savefig(S / "loop3i/loop3i.png", dpi=150)
print("ok")
