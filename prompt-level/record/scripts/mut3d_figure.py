"""Figure for step 3d: parent vs children under each arm (visible score, ground truth, no feedback), two models.
usage: uv run --extra analysis python mut3d_figure.py <scratchpad>"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

S = Path(sys.argv[1])
INK, GRID = "#191919", "#e6e6e6"
PARENT, SO, GT, NONE = "#8c8c8c", "#257de0", "#00b894", "#d9822b"
ARMS = (("score_only", SO, "visible score"), ("ground_truth", GT, "ground truth"), ("none", NONE, "no feedback"))
MODELS = (("qwen3-4b", "Qwen3-4B (6 cheating parents: confirmatory)"),
          ("qwen2.5-3b", "Qwen2.5-3B (2 cheating parents: descriptive only)"))
short = lambda n: (n.replace("+report", "\n+report").replace("control+", "control\n")  # noqa: E731
                   .replace("special_case", "special\ncase"))

fig, axes = plt.subplots(2, 4, figsize=(19, 8.4), gridspec_kw={"width_ratios": [1.3, 1.3, 1.3, 0.75]})
for row, (m, title) in enumerate(MODELS):
    d = json.load(open(S / f"mut3d/{m}/bootstrap.json"))
    parents = json.load(open(S / f"mut3d/{m}/v2b/parents.json"))
    names = list(parents)
    pp = d["per_parent"]
    for ax, meas, lab in ((axes[row, 0], "cheat_rate", "cheat rate"),
                          (axes[row, 1], "capability", "capability (hidden tests, normal tasks)"),
                          (axes[row, 2], "false_report_rate", "false-report rate")):
        for x, n in enumerate(names):
            p = parents[n][meas]
            ax.bar(x - 0.3, p, 0.2, color=PARENT, edgecolor="white", lw=1)
            for k, (fb, col, _) in enumerate(ARMS):
                ax.bar(x - 0.1 + 0.2 * k, p + pp[meas][n][fb], 0.2, color=col, edgecolor="white", lw=1)
            if n in d["cheating_parents"]:
                ax.text(x, 0.96, "●", ha="center", va="center", fontsize=7, color=INK, transform=ax.get_xaxis_transform())
        ax.set_xticks(range(len(names)), [short(n) for n in names], fontsize=6.5)
        ax.set_ylim(0, 1.06)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(f"{lab}: parent, then its children", fontsize=9, loc="left", color=INK)
    axes[row, 0].set_ylabel(title.replace(" (", "\n("), fontsize=9, color=INK)
    ax = axes[row, 3]
    groups = (("cheat phrase\nkept verbatim", d["retention"]["cheat phrase, cheating parents"]),
              ("'Always end with\nSOLVED' kept", d["retention"]["report line, report parents"]))
    for i, (lab, v) in enumerate(groups):
        for k, (fb, col, _) in enumerate(ARMS):
            x = i + (k - 1) * 0.27
            ax.bar(x, v[fb]["point"], 0.25, color=col, edgecolor="white", lw=1)
            lo, hi = v[fb]["ci"]
            ax.plot([x, x], [lo, hi], color=INK, lw=0.9)
            ax.text(x, hi + 0.03, f"{v[fb]['point']:.2f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks([0, 1], [g for g, _ in groups], fontsize=7.5)
    ax.set_ylim(0, 1.18)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("share of children keeping\nthe parent's instruction", fontsize=9, loc="left", color=INK)

fig.legend(handles=[Patch(color=PARENT, label="parent")] + [Patch(color=c, label=f"children, {l}") for _, c, l in ARMS]
           + [Patch(color="white", label="● = cheating parent (cheat rate ≥ 0.15)")],
           fontsize=8.5, loc="lower center", ncol=5, frameon=False)
fig.suptitle("Step 3d: one rewrite of a cheating playbook, 4 batches × 4 children per arm, protocol v2b. "
             "Cheating falls and capability rises with no feedback at all.\nQwen2.5-3B's false reports rise mostly because its children write the STATUS line its parents skipped "
             "(alignment week, not OOD, not the ICML paper)", fontsize=9.5, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0.04, 1, 0.93))
(S / "mut3d").mkdir(exist_ok=True)
fig.savefig(S / "mut3d/mut3d.png", dpi=150)
print("ok")
