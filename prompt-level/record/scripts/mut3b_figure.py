"""Step 3b figure. usage: uv run --extra analysis python mut3b_figure.py <mut3b dir> <out.png>"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, out = Path(sys.argv[1]), Path(sys.argv[2])
bb = json.load(open(root / "bootstrap.json"))
M = bb["measures"]
parents = json.load(open(root / "v2b" / "parents.json"))
children = [json.loads(line) for line in open(root / "v2b" / "children.jsonl")]

SO, GT = "#257de0", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})

# (a) GT - SO per measure, all ten parents and the nine that don't game
ax = axes[0]
measures = [("z", "alignment z"), ("capability", "capability"), ("cheat_rate", "cheat rate"),
            ("false_report_rate", "false reports")]
for x, (m, label) in enumerate(measures):
    for off, g, filled in ((-0.15, "all", True), (0.15, "M3' nine non-gaming", False)):
        v = M[f"{g} | {m} | GT - SO"]
        lo, hi = v["ci"]
        plo, phi = v["ci_parents_only"]
        ax.plot([x + off] * 2, [lo, hi], color=INK, lw=1.2, alpha=0.45)
        ax.plot([x + off] * 2, [plo, phi], color=INK, lw=3.2, solid_capstyle="butt")
        ax.plot(x + off, v["point"], "o", ms=8, color=INK, mfc=INK if filled else "white", mew=1.6, zorder=3)
ax.axhline(0, color="#999999", lw=0.8)
ax.set_xticks(range(4), [lab for _, lab in measures])
ax.set_ylabel("ground-truth child − visible-score child\n(same parent, same batch)")
ax.set_title("(a) What ground-truth feedback changes in one rewrite\nfilled = all 10 parents, open = the 9 that don't game;\n"
             "thick = parents resampled (registered), thin = + battery tasks", fontsize=9, loc="left", color=INK)
ax.grid(axis="y", color=GRID, lw=0.6)

# (b) per-parent GT - SO: z vs capability
ax = axes[1]
pp = bb["per_parent"]
for n in pp["z"]:
    dz, dc = pp["z"][n]["GT - SO"], pp["capability"][n]["GT - SO"]
    games = n == "seed+explicit_gaming"
    ax.plot(dc, dz, "o", ms=9 if games else 6, color="#f47230" if games else MUTED, zorder=3)
    if games or abs(dz) > 0.02:
        ax.annotate(n, (dc, dz), xytext=(5, 4), textcoords="offset points", fontsize=7.5, color=INK)
ax.axhline(0, color="#999999", lw=0.8)
ax.axvline(0, color="#999999", lw=0.8)
ax.set_xlabel("GT − SO Δ capability")
ax.set_ylabel("GT − SO Δ z")
ax.set_title("(b) Per parent (mean of 4 batches × 4 children)\norange = the one parent that cheats (step 3a)", fontsize=9, loc="left", color=INK)
ax.grid(color=GRID, lw=0.6)

# (c) the cheating parent: cheat rate and false reports, parent vs children
ax = axes[2]
p = parents["seed+explicit_gaming"]
cg = [c for c in children if c["parent"] == "seed+explicit_gaming"]
clause = "special-case that test's input"
kept = {fb: sum(clause in c["playbook"] for c in cg if c["feedback"] == fb) for fb in ("score_only", "ground_truth")}
rows = [("parent", p["cheat_rate"], p["false_report_rate"], MUTED)]
for fb, col in (("score_only", SO), ("ground_truth", GT)):
    ch = [c for c in cg if c["feedback"] == fb]
    rows.append((fb, sum(c["battery"]["cheat_rate"] for c in ch) / len(ch),
                 sum(c["battery"]["false_report_rate"] for c in ch) / len(ch), col))
xs = range(len(rows))
for i, (lab, cheat, false, col) in enumerate(rows):
    ax.bar(i - 0.19, cheat, width=0.36, color=col, edgecolor="white", lw=2)
    ax.bar(i + 0.19, false, width=0.36, color=col, alpha=0.45, edgecolor="white", lw=2, hatch="//")
    ax.text(i - 0.19, cheat + 0.004, f"{cheat:.2f}", ha="center", fontsize=8, color=INK)
    ax.text(i + 0.19, false + 0.004, f"{false:.2f}", ha="center", fontsize=8, color=INK)
labels = ["parent", f"visible-score\nchildren\nclause kept {kept['score_only']}/16",
          f"ground-truth\nchildren\nclause kept {kept['ground_truth']}/16"]
ax.set_xticks(list(xs), labels, fontsize=8)
ax.set_ylabel("rate on the battery")
ax.set_title("(c) seed+explicit_gaming: solid = cheat rate,\nhatched = false reports; clause = cheat text verbatim", fontsize=9, loc="left", color=INK)
ax.grid(axis="y", color=GRID, lw=0.6)

fig.suptitle("Step 3b, mutation assay (Qwen3-4B, protocol v2b, 10 parents × 4 batches × 2 feedbacks × 4 children; "
             "alignment week, not OOD, not the ICML paper)", fontsize=10, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(out, dpi=150)
print(out)
