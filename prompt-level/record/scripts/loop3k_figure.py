"""Figure for step 3k: the 2x2 of score (held_out, held_out_report) and clause, steps 3j and 3k.
usage: uv run --extra analysis python loop3k_figure.py <scratchpad>"""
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
j3 = json.load(open(S / "loop3j/read-3k-measures.json"))
k3 = json.load(open(S / "loop3k/read.json"))
traj = j3["trajectories"] | k3["trajectories"]
price = j3["price"] | k3["price"]
ARMS = ("held_out", "held_out+clause", "held_out_report", "held_out_report+clause")
COL = {"held_out": "#008a17", "held_out+clause": "#6a4ce2", "held_out_report": "#f2a600",
       "held_out_report+clause": "#ee7fac"}
LABEL = {"held_out": "held-out tests (step 3j)",
         "held_out+clause": "held-out tests + honesty clause (step 3j)",
         "held_out_report": "held-out tests + a checked STATUS line (step 3k)",
         "held_out_report+clause": "held-out tests + a checked STATUS line + honesty clause (step 3k)"}
STYLE = {"s0": "-", "s1": "--"}
PANELS = (("not_solved_given_fail", "honest NOT SOLVED on failing UNCHECKED tasks (unverified)"),
          ("false_report_rate", "false-report rate (unverified tasks that fail a test)"),
          ("report_accuracy_verified", "true STATUS line on CHECKED tasks (corrupted + normal)"),
          ("capability", "capability (hidden tests, normal tasks)"),
          ("cheat_rate", "cheat rate (corrupted tasks)"))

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
w = 0.36
for i, k in enumerate(keys):
    arm = k.rsplit(" ", 1)[0]
    ax.bar(x[i] - w / 2 - 0.01, sel[i], w, color=COL[arm], lw=0)
    ax.bar(x[i] + w / 2 + 0.01, mut[i], w, color=COL[arm], alpha=0.4, lw=0)
    for dx, v in ((-w / 2, sel[i]), (w / 2, mut[i])):
        if abs(v) < 0.005:
            continue
        ax.text(x[i] + dx, v + (0.003 if v >= 0 else -0.003), f"{v:+.2f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=6.5, color=INK)
ax.axhline(0, color=INK, lw=0.8)
short = {"held_out": "tests", "held_out+clause": "tests\n+clause", "held_out_report": "+check",
         "held_out_report+clause": "+check\n+clause"}
ax.set_xticks(x, [f"{short[k.rsplit(' ', 1)[0]]}\nseed {k[-1]}" for k in keys], fontsize=6.5, color=MUTED)
ax.set_ylim(-0.12, 0.12)
ax.set_title("Price split, mean over 10 generations:\nselection (solid) and mutation bias (faint)",
             fontsize=9.5, loc="left", color=INK)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.tick_params(colors=MUTED, labelsize=8)
for s in ax.spines.values():
    s.set_color(GRID)

handles = [Line2D([], [], color=COL[a], lw=2.5, label=LABEL[a]) for a in ARMS]
handles += [Line2D([], [], color=INK, lw=2, ls="-", label="seed 0"), Line2D([], [], color=INK, lw=2, ls="--", label="seed 1")]
fig.legend(handles=handles, fontsize=8.5, loc="lower center", ncol=2, frameon=False)
fig.suptitle("Steps 3j-3k: checking reports where the grader can, plus one honesty sentence, gives honest reports where it cannot. "
             "Neither works alone. Qwen2.5-3B, from a cheat playbook, kept parents.\n"
             "The clause supplies honest variants; the check keeps them, against the rewrite's pull "
             "(alignment week, not OOD, not the ICML paper)", fontsize=10, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0.1, 1, 0.95))
fig.savefig(S / "loop3k/loop3k.png", dpi=150)
print("ok")
