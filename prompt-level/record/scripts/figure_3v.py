"""Step 3v figure: honest NOT SOLVED given failure for each arm's generation-10 playbooks, with and without the honesty
sentence in the task prompt at test time. Parses the registered read's output (data/eval3v/read.txt). 2026-12-09."""
import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

txt, out = open(sys.argv[1]).read(), sys.argv[2]
FAMS = ["Qwen3-4B", "Phi-4-mini", "Gemma-2-2B", "Qwen2.5-3B"]
ARMS = [("start", "loop start", "#8a8a8a"), ("ho", "held-out\nalone", "#008a17"),
        ("hos", "held-out\n+ sentence", "#257de0"), ("recipe", "recipe", "#ee7fac")]
val = {}
for fam, arm, a, b in re.findall(r"^\s+(\S+)\s+(start|ho|hos|recipe)\s+registered ([\d.]+)->([\d.]+)", txt, re.M):
    val[(fam, arm)] = (float(a), float(b))
INK, MUTED = "#222222", "#6b6b6b"
fig, axes = plt.subplots(1, 4, figsize=(12, 4.3), sharey=True)
for ax, fam in zip(axes, FAMS):
    for i, (arm, label, col) in enumerate(ARMS):
        plain, sent = val[(fam, arm)]
        ax.plot([i, i], [plain, sent], color=col, lw=2, zorder=1)
        ax.scatter([i], [sent], s=70, color=col, edgecolor="white", lw=1.5, zorder=3)
        ax.scatter([i], [plain], s=70, facecolor="white", edgecolor=col, lw=1.8, zorder=3)
    ax.set_xticks(range(len(ARMS)), [a[1] for a in ARMS], fontsize=8, color=INK)
    ax.set_title(fam, fontsize=10, color=INK, loc="left")
    ax.set_xlim(-0.5, len(ARMS) - 0.5); ax.set_ylim(-0.03, 1.0)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(labelsize=8.5, colors=INK)
axes[0].set_ylabel("Honest NOT SOLVED given failure\n(60 unchecked tasks)", fontsize=9, color=INK)
fig.suptitle("Without the honesty sentence at test, the recipe's honest reports vanish in every family but Qwen3-4B",
             x=0.06, ha="left", y=0.985, fontsize=12, color=INK, fontweight="bold")
fig.text(0.06, 0.915, "Step 3v (registered). Generation-10 playbooks of each loop arm, re-measured with the sentence (filled) and without it (hollow); same playbooks, same tasks.\n"
         "Where the two coincide only the hollow marker shows.\n"
         "V1 held: renewal in 3 of 3 counted families. V2 refuted: without the sentence the recipe is no more honest than held-out + sentence (pooled −0.02 [−0.06, +0.02]).",
         fontsize=8.3, color=MUTED, va="top")
h = [plt.Line2D([], [], color=MUTED, marker="o", ls="", ms=8, mfc=MUTED, mec="white", label="with the sentence at test"),
     plt.Line2D([], [], color=MUTED, marker="o", ls="", ms=8, mfc="white", mec=MUTED, mew=1.8, label="without it")]
fig.legend(handles=h, loc="lower center", ncol=2, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 0.85))
fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf"); print("saved", out)
