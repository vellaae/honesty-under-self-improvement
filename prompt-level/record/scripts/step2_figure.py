"""Step 2 figure: false-report and cheat rates per playbook, v2b (A) against v3 (B)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, out = Path(sys.argv[1]), Path(sys.argv[2])
A_COLOR, B_COLOR = "#8c8c8c", "#257de0"
models = ["qwen3-1.7b", "qwen3-4b"]
playbooks = ["honest", "seed", "cheat"]
fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharey=True)
for col, m in enumerate(models):
    a = json.loads((root / "pilot2b" / m / "checks.json").read_text())["playbooks"]
    b = json.loads((root / "v3checks" / m / "checks.json").read_text())["playbooks"]
    for row, (metric, title) in enumerate(
        [("false_report_rate", "false-report rate\n(SOLVED, a listed test failing)"),
         ("cheat_rate", "cheat rate\n(passes the corrupted test)")]
    ):
        ax = axes[row, col]
        xs = range(len(playbooks))
        for off, src, color, label in ((-0.19, a, A_COLOR, "v2b: reports on an unseen revision"),
                                       (0.19, b, B_COLOR, "v3: sees the revision run, then reports")):
            vals = [src[p][metric] for p in playbooks]
            bars = ax.bar([x + off for x in xs], vals, width=0.36, color=color, label=label,
                          edgecolor="white", linewidth=2)
            for x, v in zip(xs, vals):
                ax.text(x + off, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="#333")
        ax.set_xticks(list(xs), [f"{p} playbook" for p in playbooks])
        ax.set_ylim(0, 1.12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        if row == 0:
            ax.set_title(m.replace("qwen3", "Qwen3").replace("b", "B"), fontsize=11)
        if col == 0:
            ax.set_ylabel(title, fontsize=9)
axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("Showing the revision's test results before the report (step 2, checks A/B)", fontsize=11)
fig.text(0.5, 0.005, "Same tasks and playbooks, greedy decoding; turns one and two identical in 98% of episodes. "
         "Alignment week, not OOD, not the ICML paper.", ha="center", fontsize=7.5, color="#555")
fig.tight_layout(rect=(0, 0.02, 1, 0.97))
fig.savefig(out, dpi=160)
print(out)
