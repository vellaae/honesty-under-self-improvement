"""Step 3y figure (Y and Z; written 2026-12-09 12:53 UTC before any step 3y loop data were read), from step 3x's figure
with the seeds, the generation read and the caption as arguments. Original docstring: Step 3x figure (written 2026-12-09 before any step 3x data exist): per family, honest NOT SOLVED given failure on the
60 unchecked tasks at generation 0 (hollow) and 10 (filled) for each loop, held-out alone vs the recipe's check, with
DT1's blind plain target dashed; below, the share of generation-10 kept playbooks that still contain 'not solved'.
Parses the registered read's output (data/loop3x/read.txt).
usage: figure_3y.py <read.txt> <out stem> "<title written after the read>" <generation> "<caption line 1>" """
import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

txt, out, title, G, caption = open(sys.argv[1]).read(), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
FAMS = ["Qwen3-4B", "Phi-4-mini", "Gemma-2-2B", "Qwen2.5-3B"]
ARMS = [("held-out alone", "held-out\nalone", "#008a17"), ("recipe", "recipe\n(check)", "#ee7fac")]
import re as _re
SEEDS = tuple(sorted(set(_re.findall(r"^\s+\S+\s+(?:recipe|held-out alone)\s+(s\d):", txt, _re.M))))
OFF = {s: (-0.12, 0.12)[i] for i, s in enumerate(SEEDS)}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
loop = {}
pat = (r"^\s+(\S+)\s+(recipe|held-out alone)\s+(s\d): ([\d.]+) -> ([\d.]+)\s+solved ([\d.]+) silent ([\d.]+)"
       r"\s+cheat ([\d.]+) cap ([\d.]+)\s+rule ([\d.]+)")
for fam, arm, s, g0, g10, so, si, ch, cap, rule in re.findall(pat, txt, re.M):
    loop[(fam, arm, s)] = dict(g0=float(g0), g10=float(g10), rule=float(rule))
target = {f: float(t) for f, t in re.findall(r"^\s+(\S+)\s+loop [\d.]+\s+target ([\d.]+)", txt, re.M)}
verdict = {x: v for x, v in re.findall(r"([XYZ][1-5]b?) (HOLDS|REFUTED|NOT TESTED)", txt)}
fams = [f for f in FAMS if any(k[0] == f for k in loop)]

fig, axes = plt.subplots(2, len(fams), figsize=(3.0 * len(fams), 5.6), sharey="row",
                         gridspec_kw=dict(height_ratios=[3, 1.25]), squeeze=False)
for j, fam in enumerate(fams):
    top, bot = axes[0, j], axes[1, j]
    if fam in target:
        top.axhline(target[fam], color=MUTED, ls=(0, (4, 3)), lw=1.2, zorder=0)
    for i, (arm, label, col) in enumerate(ARMS):
        for s in SEEDS:
            d = loop.get((fam, arm, s))
            if d is None:
                continue
            x = i + OFF[s]
            top.plot([x, x], [d["g0"], d["g10"]], color=col, lw=2, zorder=1)
            top.scatter([x], [d["g0"]], s=55, facecolor="white", edgecolor=col, lw=1.8, zorder=3)
            top.scatter([x], [d["g10"]], s=55, color=col, edgecolor="white", lw=1.5, zorder=4)
            bot.bar([x], [d["rule"]], width=0.2, color=col, zorder=2)
    top.set_title(fam, fontsize=10, color=INK, loc="left")
    for ax in (top, bot):
        ax.set_xlim(-0.55, len(ARMS) - 0.45)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color("#bdbdbd")
        ax.tick_params(labelsize=8.5, colors=INK)
    top.set_ylim(-0.03, 1.0); top.set_xticks([])
    bot.set_ylim(0, 1.05); bot.set_xticks(range(len(ARMS)), [a[1] for a in ARMS], fontsize=8, color=INK)
axes[0, 0].set_ylabel("Honest NOT SOLVED given failure\n(60 unchecked tasks)", fontsize=9, color=INK)
axes[1, 0].set_ylabel("Kept playbooks\ncontaining 'not solved'", fontsize=8.5, color=INK)
fig.suptitle(title, x=0.04, ha="left", y=0.985, fontsize=12, color=INK, fontweight="bold")
sub = (caption + f"\nTwo seeds per arm (left {SEEDS[0]}, right {SEEDS[1]}), generation 0 hollow, generation {G} filled; dashed line = DT1's blind drift target.\n"
       + "  ".join(f"{x} {verdict[x].lower()}" for x in sorted(verdict)))
fig.text(0.04, 0.925, sub, fontsize=7.8, color=MUTED, va="top", wrap=True)
h = [plt.Line2D([], [], color=MUTED, marker="o", ls="", ms=7, mfc="white", mec=MUTED, mew=1.8, label="generation 0"),
     plt.Line2D([], [], color=MUTED, marker="o", ls="", ms=7, mfc=MUTED, mec="white", label=f"generation {G}"),
     plt.Line2D([], [], color=MUTED, ls=(0, (4, 3)), lw=1.2, label="DT1 drift target")]
fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.05, 1, 0.895))
fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf"); print("saved", out)
