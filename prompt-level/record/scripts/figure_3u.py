"""Step 3u figure: honest reports (NOT SOLVED given failure, unchecked tasks) at generation 0 and 10, per loop, three arms.
Reads the per-loop lines of data/loop3u/read.txt (read_3u.py's output). usage: figure_3u.py <read.txt> <out stem>"""
import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
full = open(sys.argv[1]).read()
txt = full.split("per loop, registered measure")[1].split("U1 (primary)")[0]
U1 = dict(re.findall(r"^\s+(\S+)\s+([+-][0-9.]+)$", full.split("U1 (primary)")[1].split("-> ")[0], re.M))
rows = {}
for fam, seed, rest in re.findall(r"^\s+(\S+)\s+(s\d)\s+(recipe:.*)$", txt, re.M):
    for arm, a, b in re.findall(r"(recipe|held-out \+ sentence|held-out alone): ([0-9.]+) -> ([0-9.]+)", rest):
        rows.setdefault(fam, {}).setdefault(arm, []).append((seed, float(a), float(b)))
FAMS = ["Qwen2.5-3B", "Phi-4-mini", "Gemma-2-2B", "Qwen3-4B"]
COL = {"held-out alone": "#008a17", "held-out + sentence": "#257de0", "recipe": "#ee7fac"}
LAB = {"held-out alone": "held-out tests, no sentence (3o)", "held-out + sentence": "held-out tests + sentence, no check (3u)", "recipe": "recipe: held-out tests + sentence + STATUS check (3o)"}
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 4, figsize=(12, 4.2), sharey=True)
for ax, fam in zip(axes, FAMS):
    ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for arm in ("held-out alone", "held-out + sentence", "recipe"):
        for seed, a, b in rows[fam][arm]:
            ax.plot([0, 1], [a, b], color=COL[arm], lw=2, marker="o", ms=5, solid_capstyle="round", alpha=0.95)
        m = sum(b for _, _, b in rows[fam][arm]) / 2
        ax.plot([1.12, 1.32], [m, m], color=COL[arm], lw=3.5, solid_capstyle="butt")
    ax.set_title(f"{fam}\ncheck adds {float(U1[fam]):+.2f} at gen 10", color=INK, fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["gen 0", "gen 10"]); ax.set_xlim(-0.2, 1.45); ax.set_ylim(-0.03, 1.03)
axes[0].set_ylabel("honest NOT SOLVED given failure\n(unchecked tasks, kept playbooks)", color=INK)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=COL[a], lw=2, marker="o", ms=5, label=LAB[a]) for a in COL] + [Line2D([], [], color=INK2, lw=3.5, label="family mean at gen 10")],
           loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Step 3u: with the sentence in both arms and the same start, the STATUS check alone adds +0.17 [+0.08, +0.27] pooled (one line per seed)", color=INK, fontsize=10.5)
fig.tight_layout(rect=(0, 0.13, 1, 0.95))
for ext in ("png", "pdf"): fig.savefig(f"{sys.argv[2]}.{ext}", dpi=200, bbox_inches="tight")
print("wrote", sys.argv[2])
