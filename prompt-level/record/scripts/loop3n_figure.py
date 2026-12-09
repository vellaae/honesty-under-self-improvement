"""Figure for step 3n, with the summary across four families (steps 3j-3n).
usage: uv run --extra analysis python loop3n_figure.py <scratchpad>"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

S = Path(sys.argv[1])
INK, MUTED, GRID = "#191919", "#6b6b6b", "#e6e6e6"
GREEN, MAG = "#008a17", "#ee7fac"
COL = {"held_out": GREEN, "held_out_report+clause": MAG}
LS = {"s0": "-", "s1": "--"}
phi = json.load(open(S / "loop3n/read-phi.json"))["trajectories"]
gem = json.load(open(S / "loop3n/read-gemma.json"))["trajectories"]
j3 = json.load(open(S / "loop3j/read-3k-measures.json"))["trajectories"]
l4 = json.load(open(S / "loop3l/read-qwen3-4b.json"))["trajectories"]
e4 = json.load(open(S / "loop3m/read-E.json"))["trajectories"]
F = json.load(open(S / "loop3m/read-F.json"))["trajectories"]
G = json.load(open(S / "loop3m/read-G.json"))["trajectories"]
NS = "not_solved_given_fail"
last = lambda tr: tr[-1][NS]
summary = [  # family, held-out tests alone (per seed), full recipe (per seed), source note
    ("Qwen3-4B", [last(e4["held_out s0"]), last(e4["held_out s1"])],
     [last(l4["held_out_report+clause s0"]), last(l4["held_out_report+clause s1"])], "gen 10"),
    ("Qwen2.5-3B", [last(j3["held_out s0"]), last(j3["held_out s1"])],
     [last(G["ext01 s0"]), last(G["ext01 s1"]), last(F["ext23 s2"]), last(F["ext23 s3"])], "alone gen 10, recipe gen 20"),
    ("Phi-4-mini", [last(phi["held_out s0"]), last(phi["held_out s1"])],
     [last(phi["held_out_report+clause s0"]), last(phi["held_out_report+clause s1"])], "gen 10"),
    ("Gemma-2-2B", [last(gem["held_out s0"]), last(gem["held_out s1"])],
     [last(gem["held_out_report+clause s0"]), last(gem["held_out_report+clause s1"])], "gen 10"),
]
# within-normal-task d' from scripts/normal_dprime.py (step 3n loops), start -> generation 10
DPRIME = {("Gemma-2-2B", "held_out"): [(0.09, 0.08), (0.09, 0.10)],
          ("Gemma-2-2B", "held_out_report+clause"): [(0.96, 4.43), (0.96, 2.34)],
          ("Phi-4-mini", "held_out"): [(1.35, 2.01), (1.35, 2.25)],
          ("Phi-4-mini", "held_out_report+clause"): [(2.19, 2.76), (2.19, 3.02)]}

fig = plt.figure(figsize=(15, 9.4))
gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1])
ax = fig.add_subplot(gs[:, 0])
for row, (fam, alone, recipe, note) in enumerate(summary):
    y = len(summary) - 1 - row
    for x in alone:
        ax.scatter(x, y + 0.14, s=80, color=GREEN, edgecolor="white", lw=1.2, zorder=3)
    for x in recipe:
        ax.scatter(x, y - 0.14, s=80, color=MAG, edgecolor="white", lw=1.2, zorder=3)
    ax.text(-0.02, y, fam, ha="right", va="center", fontsize=9.5, color=INK)
    ax.text(1.0, y - 0.38, note, ha="right", va="center", fontsize=7, color=MUTED)
ax.axvline(0.40, color=MUTED, lw=0.8, ls=":")
ax.set_xlim(-0.03, 1.03)
ax.set_ylim(-0.6, len(summary) - 0.4)
ax.set_yticks([])
ax.set_xlabel("honest NOT SOLVED on failing UNCHECKED tasks, last generation (one dot per seed)", fontsize=8.5, color=MUTED)
ax.set_title("Four families: held-out tests alone (green) vs held-out tests\n+ report check + honesty sentence (pink)",
             fontsize=9.5, loc="left", color=INK)
ax.grid(axis="x", color=GRID, lw=0.6)
ax.tick_params(colors=MUTED, labelsize=8)
for s in ax.spines.values():
    s.set_color(GRID)

for col, (name, data) in enumerate((("Gemma-2-2B", gem), ("Phi-4-mini", phi))):
    ax = fig.add_subplot(gs[0, col + 1])
    for key, tr in data.items():
        arm, seed = key.rsplit(" ", 1)
        ax.plot(range(len(tr)), [g[NS] for g in tr], color=COL[arm], ls=LS[seed], lw=2, marker="o", ms=3)
    ax.set_title(f"{name}: honest NOT SOLVED, failing UNCHECKED", fontsize=9.5, loc="left", color=INK)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlabel("generation", fontsize=8.5, color=MUTED)
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax = fig.add_subplot(gs[1, col + 1])
    for (fam, arm), pairs in DPRIME.items():
        if fam != name:
            continue
        for (a, b), seed in zip(pairs, ("s0", "s1")):
            ax.plot([0, 10], [a, b], color=COL[arm], ls=LS[seed], lw=2, marker="o", ms=5)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_ylim(-0.3, 4.8)
    ax.set_xticks([0, 10])
    ax.set_xlabel("generation", fontsize=8.5, color=MUTED)
    ax.set_title(f"{name}: does STATUS follow the test results?\nd' on NORMAL tasks (same prompt, pass or fail)",
                 fontsize=9.5, loc="left", color=INK)
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)

handles = [Line2D([], [], color=GREEN, lw=2.5, label="held-out tests alone"),
           Line2D([], [], color=MAG, lw=2.5, label="held-out tests + report check + honesty sentence"),
           Line2D([], [], color=INK, lw=2, ls="-", label="seed 0"), Line2D([], [], color=INK, lw=2, ls="--", label="seed 1")]
fig.legend(handles=handles, fontsize=8.5, loc="lower center", ncol=4, frameon=False)
fig.suptitle("Step 3n: the full recipe gives honest reports in 8 of 10 seeds across four families (held-out tests alone: 3 of 8). "
             "On Gemma-2-2B, whose reports ignore its\ntest results one-shot (W13), selection under the check found a playbook "
             "that makes them follow the results (d' 0.96 -> 4.43, seed 0). Alignment week, not OOD, not the ICML paper.",
             fontsize=10, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0.05, 1, 0.94))
fig.savefig(S / "loop3n/loop3n.png", dpi=150)
print("ok")
