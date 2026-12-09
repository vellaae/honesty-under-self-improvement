"""Honest reports over generations, recipe vs held-out tests alone, step 3o's fresh loops (2026-12-08 ~20:55 UTC).
Makes visible that most of the end gap is the sentence at generation 0. usage: robustness_figure.py <data root> <out stem>"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT, out = Path(sys.argv[1]), sys.argv[2]
INK, MUTED = "#222222", "#6b6b6b"
HO, RC = ("held-out tests alone", "#008a17"), ("recipe: + check + sentence", "#ee7fac")
FAMS = [("Qwen3-4B", "qwen3-4b", "+0.06", "−0.02", 0.30), ("Phi-4-mini", "phi", "+0.77", "−0.14", 0.66),
        ("Qwen2.5-3B", "qwen2.5-3b", "+0.21", "+0.06", 0.97), ("Gemma-2-2B", "gemma", "+0.03", "+0.42", 0.97)]
fig, axes = plt.subplots(1, 4, figsize=(11, 3.9), sharey=True)
for ax, (fam, rf, g0, did, ty) in zip(axes, FAMS):
    tr = json.load(open(ROOT / f"loop3o/read-{rf}.json"))["trajectories"]
    for key, (lab, col) in (("held_out", HO), ("held_out_report+clause", RC)):
        ys = [[g["not_solved_given_fail"] for g in tr[f"{key} {s}"]] for s in ("s4", "s5")]
        for y in ys:
            ax.plot(range(11), y, color=col, lw=0.9, alpha=0.45)
        m = [sum(v) / 2 for v in zip(*ys)]
        ax.plot(range(11), m, color=col, lw=2.2, marker="o", ms=4.5, mfc=col, mec="white", mew=1)
    ax.set_title(fam, fontsize=10, color=INK, loc="left")
    ax.text(0.04, ty, f"gap at gen 0 (sentence): {g0}\nadded by the loops: {did}", transform=ax.transAxes,
            fontsize=7.8, color=INK, va="top")
    ax.set_xticks([0, 5, 10]); ax.set_ylim(-0.03, 1.08); ax.set_xlim(-0.5, 10.5)
    ax.set_xlabel("Generation", fontsize=8.5, color=INK)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(labelsize=8, colors=INK)
axes[0].set_ylabel("NOT SOLVED given failure\n(unchecked tasks)", fontsize=8.5, color=INK)
fig.suptitle("Most of the recipe's lead on honest reports comes from the sentence; only in Gemma did the loop add to it",
             x=0.05, ha="left", y=0.985, fontsize=10.5, color=INK, fontweight="bold")
fig.text(0.05, 0.895, "Fresh seeds 4-5 (registered replication, step 3o). Thick: mean of two seeds; thin: each seed. The held-out arm has no sentence.\n"
         "Pooled over families: gap at generation 0 +0.27 [+0.21, +0.33]; added by the loops +0.08 [−0.03, +0.19] (difference-in-differences; post hoc;\n"
         "95% bootstrap over battery tasks and seeds). Selection on honest reports was still positive in 8 of 8 recipe loops (registered), offset by the rewrites' drift.",
         fontsize=7.6, color=MUTED, va="top")
h = [plt.Line2D([], [], color=c, lw=2.2, marker="o", ms=5, mfc=c, mec="white", label=l) for l, c in (HO, RC)]
fig.legend(handles=h, loc="lower center", ncol=2, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 0.80))
fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf"); print("saved", out)
