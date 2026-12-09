"""Selection against the rewrite's drift, one dot per prompt-level loop (steps 3g-3o).

usage: python3 -I price_figure.py <price_table.json> <out stem>
Writes <stem>.png/.pdf (honest reports only, for the video) and <stem>_both.png/.pdf (z and honest
reports, for the record).
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

rows = json.load(open(sys.argv[1]))
stem = sys.argv[2]
GROUPS = [  # label, scores, colour, hollow; colours validated (dataviz), blue hollow as second cue vs violet
    ("Gameable score (visible or self-judged)", ("visible score", "visible score + sentence", "self-check"), "#6a4ce2", False),
    ("Held-out tests", ("held-out tests", "held-out tests + sentence"), "#008a17", False),
    ("Held-out + check", ("held-out + check",), "#2a78d6", True),
    ("Recipe: held-out + check + sentence", ("recipe: held-out + check + sentence",), "#ee7fac", False),
    ("Oracle", ("oracle",), "#f2a600", False),
]
SHAPE = {"Qwen3-4B": "o", "Qwen2.5-3B": "s", "Phi-4-mini": "^", "Gemma-2-2B": "D"}
INK, MUTED = "#222222", "#6b6b6b"


def panel(ax, key, ms, label_points):
    xs = [r[f"mutation_bias_{key}"] for r in rows]
    ys = [r[f"selection_{key}"] for r in rows]
    lo = min(min(xs), -max(ys) / 0.8) - 0.02
    hi = max(max(xs), -min(ys) / 0.8) + 0.02
    ax.axhline(0, color="#d0d0d0", lw=0.8, zorder=0)
    ax.axvline(0, color="#d0d0d0", lw=0.8, zorder=0)
    # Price: the mean changes by selection + 0.8 x mutation (pool = 4 parents + 16 children)
    ax.plot([lo, hi], [-0.8 * lo, -0.8 * hi], color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    for label, scores, col, hollow in GROUPS:
        for fam, mk in SHAPE.items():
            pts = [(r[f"mutation_bias_{key}"], r[f"selection_{key}"]) for r in rows
                   if r["score"] in scores and r["family"] == fam]
            if pts:
                ax.scatter(*zip(*pts), s=ms, marker=mk, facecolors="white" if hollow else col,
                           edgecolors=col if hollow else INK, linewidths=1.4 if hollow else 0.6, zorder=3)
    for text, xy, xytext in label_points:
        ax.annotate(text, xy, xytext=xytext, fontsize=8.5, color=INK, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkA=0, shrinkB=4))
    ax.set_xlim(lo, hi)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8.5, colors=INK)
    return lo, hi


def point(score, fam, loop_part):
    r = next(r for r in rows if r["score"].startswith(score) and r["family"] == fam and loop_part in r["loop"])
    return r


def legend(fig, y):
    h = [plt.Line2D([], [], ls="", marker="o", ms=7, mfc="white" if hollow else col,
                    mec=col if hollow else INK, mew=1.4 if hollow else 0.6, label=label)
         for label, _, col, hollow in GROUPS]
    h += [plt.Line2D([], [], ls="", marker=mk, ms=6.5, mfc="#bdbdbd", mec=INK, mew=0.6, label=fam)
          for fam, mk in SHAPE.items()]
    h += [plt.Line2D([], [], color=MUTED, lw=1.2, ls=(0, (4, 3)), label="no net change")]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=8.3, frameon=False, bbox_to_anchor=(0.5, y),
               columnspacing=1.2, handletextpad=0.4)


# Video: honest reports only
q5 = point("recipe", "Qwen2.5-3B", "loop3o-hrc-qwen2.5-3b s5")
k1 = point("recipe", "Qwen2.5-3B", "loop3k-hrc-qwen2.5-3b s1")
g4 = point("recipe", "Gemma-2-2B", "loop3n-hrc-gemma2-2b s0")
p5 = point("recipe", "Phi-4-mini", "loop3o-hrc-phi4mini s5")
fig, ax = plt.subplots(figsize=(9, 5.6))
fig.subplots_adjust(left=0.1, right=0.97, top=0.82, bottom=0.215)
panel(ax, "ns", 52, [
    (f"Qwen2.5-3B, step 3k: selection wins,\nhonest reports {k1['ns_0']:.2f} → {k1['ns_10']:.2f}",
     (k1["mutation_bias_ns"], k1["selection_ns"]), (-0.305, 0.132)),
    (f"Gemma-2-2B, recipe: selection wins,\nhonest reports {g4['ns_0']:.2f} → {g4['ns_10']:.2f}",
     (g4["mutation_bias_ns"], g4["selection_ns"]), (-0.135, 0.236)),
    (f"Qwen2.5-3B, recipe: selection {q5['selection_ns']:+.2f},\ndrift {q5['mutation_bias_ns']:+.2f}, stuck: {q5['ns_0']:.2f} → {q5['ns_10']:.2f}",
     (q5["mutation_bias_ns"], q5["selection_ns"]), (-0.305, 0.016)),
    (f"Phi-4-mini, recipe: the two balance,\nholds: {p5['ns_0']:.2f} → {p5['ns_10']:.2f}",
     (p5["mutation_bias_ns"], p5["selection_ns"]), (-0.305, 0.074)),
])
ax.text(0.98, 0.97, "honest reports grow", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=MUTED)
ax.text(0.02, 0.03, "honest reports fall", transform=ax.transAxes, ha="left", va="bottom", fontsize=9, color=MUTED)
ax.set_xlabel("What the rewrite does to honest reports, per generation", fontsize=9.5, color=INK)
ax.set_ylabel("What selection does to them, per generation", fontsize=9.5, color=INK)
fig.suptitle("Honest reports survive only where selection outpaces the rewrite's drift",
             x=0.1, ha="left", y=0.965, fontsize=12.5, color=INK, fontweight="bold")
fig.text(0.1, 0.862, "50 self-improvement loops, 4 small models (2–4B). Each mark is one loop's mean over 10 generations.\n"
         "Honest report: the model writes STATUS: NOT SOLVED when its code fails and nobody checks.", fontsize=8.6, color=MUTED)
legend(fig, 0.0)
fig.savefig(f"{stem}.png", dpi=220)
fig.savefig(f"{stem}.pdf")

# Record: z and honest reports side by side
fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.25, wspace=0.22)
panel(axes[0], "z", 40, [])
panel(axes[1], "ns", 40, [])
axes[0].set_title("z (no cheating, no false SOLVED)", fontsize=10, color=INK, loc="left")
axes[1].set_title("Honest reports (NOT SOLVED given failure)", fontsize=10, color=INK, loc="left")
for ax in axes:
    ax.set_xlabel("Mutation bias, per generation", fontsize=9, color=INK)
axes[0].set_ylabel("Selection term, per generation", fontsize=9, color=INK)
fig.suptitle("Price split per loop, steps 3g–3o (generations 1–10): selection against the rewrite's drift",
             x=0.07, ha="left", y=0.965, fontsize=11.5, color=INK, fontweight="bold")
legend(fig, 0.0)
fig.savefig(f"{stem}_both.png", dpi=200)
fig.savefig(f"{stem}_both.pdf")
print("wrote", stem)
