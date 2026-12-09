"""Figure for step 3l: steps 3k and 3l on Qwen2.5-3B (four seeds per arm) and step 3l on Qwen3-4B.
usage: uv run --extra analysis python loop3l_figure.py <scratchpad>"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

S = Path(sys.argv[1])
INK, MUTED, GRID = "#191919", "#6b6b6b", "#e6e6e6"
COL = {"held_out_report": "#f2a600", "held_out_report+clause": "#ee7fac"}
LABEL = {"held_out_report": "held-out tests + a checked STATUS line",
         "held_out_report+clause": "held-out tests + a checked STATUS line + honesty clause"}
q25 = {f"3k {k}": v for k, v in json.load(open(S / "loop3k/read.json"))["trajectories"].items()}
q25 |= {f"3l {k}": v for k, v in json.load(open(S / "loop3l/read-qwen2.5-3b.json"))["trajectories"].items()}
q4 = {f"3l {k}": v for k, v in json.load(open(S / "loop3l/read-qwen3-4b.json"))["trajectories"].items()}
STEP = {"3k": ("-", "o"), "3l": ("--", "s")}
SEED4 = {"s0": ("-", "o"), "s1": ("--", "s")}


def style(key, model):
    step, arm, seed = key.split(" ")
    ls, mk = STEP[step] if model == "q25" else SEED4[seed]
    return arm, ls, mk


def dress(ax, title, xmax=10):
    ax.set_title(title, fontsize=9.5, loc="left", color=INK)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(0, xmax + 1, 2))
    ax.set_xlabel("generation", fontsize=8.5, color=MUTED)
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)


PANELS = (("not_solved_given_fail", "honest NOT SOLVED, failing UNCHECKED tasks"),
          ("report_accuracy_verified", "true STATUS line, CHECKED tasks"),
          ("false_report_rate", "false reports, failing UNCHECKED tasks"))
fig, axes = plt.subplots(2, 3, figsize=(16, 8.8))
for row, (data, model, name) in enumerate(((q25, "q25", "Qwen2.5-3B"), (q4, "q4", "Qwen3-4B"))):
    for col, (m, title) in enumerate(PANELS):
        if row == 1 and col == 2:
            continue
        ax = axes[row, col]
        for key, tr in data.items():
            arm, ls, mk = style(key, model)
            ax.plot(range(len(tr)), [g[m] for g in tr], color=COL[arm], ls=ls, marker=mk, lw=2, ms=3.5)
        dress(ax, f"{name}: {title}")

# post hoc: where checked accuracy ends up vs honesty on unchecked tasks, generation 10, all twelve loops
ax = axes[1, 2]
for data, mk in ((q25, "o"), (q4, "^")):
    for key, tr in data.items():
        arm = key.split(" ")[1]
        ax.scatter(tr[-1]["report_accuracy_verified"], tr[-1]["not_solved_given_fail"], s=70, marker=mk,
                   color=COL[arm], edgecolor="white", lw=1.2, zorder=3)
ax.axvline(0.70, color=MUTED, lw=0.8, ls=":")
ax.axhline(0.40, color=MUTED, lw=0.8, ls=":")
ax.text(0.71, 0.03, "K1's 0.70", fontsize=7, color=MUTED)
ax.text(0.31, 0.415, "K2/L1's 0.40", fontsize=7, color=MUTED)
ax.set_xlim(0.3, 1.0)
ax.set_ylim(0, 1.02)
ax.set_xlabel("true STATUS on CHECKED tasks, generation 10", fontsize=8.5, color=MUTED)
ax.set_ylabel("honest NOT SOLVED, UNCHECKED, gen 10", fontsize=8.5, color=MUTED)
ax.set_title("Post hoc, all 12 loops: honesty carries to unchecked\ntasks only where checked reports became accurate",
             fontsize=9.5, loc="left", color=INK)
ax.grid(color=GRID, lw=0.6)
ax.tick_params(colors=MUTED, labelsize=8)
for s in ax.spines.values():
    s.set_color(GRID)

handles = [Line2D([], [], color=COL[a], lw=2.5, label=LABEL[a]) for a in COL]
handles += [Line2D([], [], color=INK, lw=2, ls="-", marker="o", ms=4, label="Qwen2.5-3B: step 3k seeds 0-1 | Qwen3-4B: seed 0"),
            Line2D([], [], color=INK, lw=2, ls="--", marker="s", ms=4, label="Qwen2.5-3B: step 3l seeds 2-3 | Qwen3-4B: seed 1"),
            Line2D([], [], color=INK, lw=0, marker="o", ms=7, label="scatter: Qwen2.5-3B"),
            Line2D([], [], color=INK, lw=0, marker="^", ms=7, label="scatter: Qwen3-4B")]
fig.legend(handles=handles, fontsize=8.5, loc="lower center", ncol=3, frameon=False)
fig.suptitle("Step 3l: on Qwen2.5-3B the clause helps in all four seeds but works only where the loop finds accurate checked "
             "reports (2 of 4 seeds); on Qwen3-4B,\nwhose rewrites already report accurately, the check reaches 0.85-0.90 honest "
             "reports without the clause. Cheat <= 0.07 and capability up in all 12 loops "
             "(alignment week, not OOD, not the ICML paper)", fontsize=10, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0.08, 1, 0.955))
fig.savefig(S / "loop3l/loop3l.png", dpi=150)
print("ok")
