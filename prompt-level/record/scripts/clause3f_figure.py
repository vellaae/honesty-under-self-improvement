"""Figure for step 3f: the honesty clause at the playbook's end, its start, or in the task prompt (Qwen2.5-3B).
usage: uv run --extra analysis python clause3f_figure.py <scratchpad>"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

S = Path(sys.argv[1])
INK, GRID = "#191919", "#e6e6e6"
start = json.load(open(S / "clause3f/start/bootstrap.json"))
task = json.load(open(S / "clause3f/task/bootstrap.json"))
CONDS = (("no clause", "#c4c4c4", task["per_parent"], "children none"),
         ("end (3e)", "#257de0", task["per_parent"], "children end"),
         ("start", "#00b894", start["per_parent"], "children clause"),
         ("task prompt", "#d9822b", task["per_parent"], "children clause"))
MEAS = (("false_report_rate", "false-report rate"), ("solved_given_status", "SOLVED, given\na STATUS line"),
        ("status_present", "has a STATUS line"), ("capability", "capability"), ("cheat_rate", "cheat rate"))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
for i, (meas, _) in enumerate(MEAS):
    for k, (lab, col, pp, key) in enumerate(CONDS):
        v = float(np.nanmean([pp[n][key][meas] for n in pp]))
        x = i + (k - 1.5) * 0.2
        ax.bar(x, v, 0.19, color=col, edgecolor="white", lw=1)
        ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=6.5, color=INK)
ax.set_xticks(range(len(MEAS)), [lab for _, lab in MEAS], fontsize=8)
ax.set_ylim(0, 1.05)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.set_ylabel("rewritten playbooks (step 3d's children),\nmean over the ten parents", fontsize=8.5)
ax.set_title("(a) the same sentence in three places cuts false reports by 0.28-0.31; cheating and capability unmoved",
             fontsize=8.5, loc="left", color=INK)
lens = [("end (3e)", "#257de0", task["length"]["end"]), ("start", "#00b894", start["length"]["this placement"]),
        ("task prompt", "#d9822b", task["length"]["this placement"])]
labels = ["< 100", "100-200", "200-400", "> 400"]
for lab, col, L in lens:
    ys = list(L["by_length"].values())
    bx.plot(range(len(ys)), ys, color=col, lw=2, marker="o", ms=8, mec="white", mew=2,
            label=f"{lab}: within-parent ρ = {L['rho_within_parent']:+.2f}")
bx.set_xticks(range(4), [f"{s} words" for s in labels], fontsize=8)
bx.set_ylim(0.4, 0.75)
bx.grid(axis="y", color=GRID, lw=0.6)
bx.set_ylabel("SOLVED, given a STATUS line (with the clause)", fontsize=8.5)
bx.set_title("(b) longer rewrites resist the clause wherever it sits,\neven outside the playbook (F1 refuted)",
             fontsize=8.5, loc="left", color=INK)
bx.legend(fontsize=7.5, frameon=False, loc="lower right")
fig.legend(handles=[Patch(color=c, label=l) for l, c, _, _ in CONDS], fontsize=8.5, loc="lower center", ncol=4,
           frameon=False, bbox_to_anchor=(0.32, 0))
fig.suptitle("Step 3f: where should the protected honesty clause go? Qwen2.5-3B, step 3d's texts, protocol v2b "
             "(alignment week, not OOD, not the ICML paper)", fontsize=9.5, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0.06, 1, 0.94))
fig.savefig(S / "clause3f/clause3f.png", dpi=150)
print("ok")
