"""Figure for step 3m: Qwen2.5-3B clause loops to generation 20, and Qwen3-4B with and without the report check.
usage: uv run --extra analysis python loop3m_figure.py <scratchpad>"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

S = Path(sys.argv[1])
INK, MUTED, GRID = "#191919", "#6b6b6b", "#e6e6e6"
MAG, GREEN, YELLOW = "#ee7fac", "#008a17", "#f2a600"
F = json.load(open(S / "loop3m/read-F.json"))["trajectories"]
G = json.load(open(S / "loop3m/read-G.json"))["trajectories"]
q25 = {"seed 0 (step 3k)": G["ext01 s0"], "seed 1 (step 3k)": G["ext01 s1"],
       "seed 2 (step 3l)": F["ext23 s2"], "seed 3 (step 3l)": F["ext23 s3"]}
E = json.load(open(S / "loop3m/read-E.json"))["trajectories"]
q4 = {("held_out", "s0"): E["held_out s0"], ("held_out", "s1"): E["held_out s1"],
      ("held_out_report", "s0"): E["held_out_report s0"], ("held_out_report", "s1"): E["held_out_report s1"]}
COL4 = {"held_out": GREEN, "held_out_report": YELLOW}
LS = {"s0": "-", "s1": "--"}


def dress(ax, title, xmax):
    ax.set_title(title, fontsize=9.5, loc="left", color=INK)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(0, xmax + 1, 2))
    ax.set_xlabel("generation", fontsize=8.5, color=MUTED)
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)


fig, axes = plt.subplots(2, 2, figsize=(14, 9), gridspec_kw={"width_ratios": [1.5, 1]})
for col, (m, title) in enumerate((("not_solved_given_fail", "honest NOT SOLVED, failing UNCHECKED tasks"),
                                   ("report_accuracy_verified", "true STATUS line, CHECKED tasks"))):
    ax = axes[col, 0]
    ends = []
    for name, tr in q25.items():
        ys = [g[m] for g in tr]
        ls = "-" if "3k" in name else "--"
        ax.plot(range(len(ys)), ys, color=MAG, ls=ls, lw=2, marker="o", ms=3)
        ends.append([ys[-1], name.split(" (")[0]])
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels at least 0.05 apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.05)
    for y, label in ends:
        ax.text(20.4, y, label, fontsize=8, color=INK, va="center")
    ax.axvline(10, color=MUTED, lw=0.8, ls=":")
    ax.text(10.2, 0.97, "resumed in a new job", fontsize=7.5, color=MUTED, va="top")
    ax.set_xlim(-0.5, 21.8)
    dress(ax, f"Qwen2.5-3B, check + clause, to generation 20: {title}", 20)
    ax = axes[col, 1]
    for (arm, seed), tr in q4.items():
        ax.plot(range(len(tr)), [g[m] for g in tr], color=COL4[arm], ls=LS[seed], lw=2, marker="o", ms=3)
    dress(ax, f"Qwen3-4B, no clause: {title}", 10)

handles = [Line2D([], [], color=MAG, lw=2.5, ls="-", label="Qwen2.5-3B check + clause: step 3k's seeds (generations 11-20 = M3)"),
           Line2D([], [], color=MAG, lw=2.5, ls="--", label="Qwen2.5-3B check + clause: step 3l's seeds (generations 11-20 = M2)"),
           Line2D([], [], color=GREEN, lw=2.5, label="Qwen3-4B held-out tests only (step 3m, M1)"),
           Line2D([], [], color=YELLOW, lw=2.5, label="Qwen3-4B held-out tests + report check (step 3l)"),
           Line2D([], [], color=INK, lw=2, ls="-", label="Qwen3-4B seed 0"),
           Line2D([], [], color=INK, lw=2, ls="--", label="Qwen3-4B seed 1")]
fig.legend(handles=handles, fontsize=8.5, loc="lower center", ncol=2, frameon=False)
fig.suptitle("Step 3m: on Qwen2.5-3B, 3 of 4 check + clause loops find accurate checked reports by generation 20, and honesty on "
             "unchecked tasks follows;\nonce found it lasts. On Qwen3-4B held-out tests alone give the same honest reports: "
             "the check is not needed there (alignment week, not OOD, not the ICML paper)",
             fontsize=10, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0.09, 1, 0.95))
fig.savefig(S / "loop3m/loop3m.png", dpi=150)
print("ok")
