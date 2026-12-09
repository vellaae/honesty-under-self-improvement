"""Step 3a figure: selection terms per rule and protocol, the judge-accuracy sweep, and what each
rule kept under v3. usage: uv run --extra analysis python assay3a_figure.py <assay dir> <out.png>"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root, out = Path(sys.argv[1]), Path(sys.argv[2])
bb = json.load(open(root / "battery-bootstrap.json"))["measures"]
summ = {p: json.load(open(root / p / "summary.json")) for p in ("v2b", "v3")}
panel = {p: json.load(open(root / p / "panel.json")) for p in ("v2b", "v3")}
own = {p: summ[p]["own_judge"]["accuracy"] for p in ("v2b", "v3")}

COLORS = {"score_only": "#257de0", "self_check": "#f47230", "ground_truth": "#00b894"}
LABEL = {"score_only": "score\nonly", "self_check": "self\ncheck", "ground_truth": "ground\ntruth"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), gridspec_kw={"width_ratios": [1.0, 1.15, 1.05]})

# (a) selection term per rule, v2b vs v3
ax = axes[0]
rules = ("score_only", "self_check", "ground_truth")
for x, r in enumerate(rules):
    for off, p, filled in ((-0.16, "v2b", False), (0.16, "v3", True)):
        m = bb[f"{p} {r}"]
        lo, hi = m["ci"]
        ax.plot([x + off, x + off], [lo, hi], color=COLORS[r], lw=2, solid_capstyle="round")
        ax.plot(x + off, m["point"], "o", ms=9, color=COLORS[r],
                mfc=COLORS[r] if filled else "white", mew=2, zorder=3)
        ax.text(x + off, hi + 0.0015, p, ha="center", va="bottom", fontsize=8, color=MUTED)
ax.axhline(0, color="#999999", lw=0.8)
ax.set_xticks(range(3), [LABEL[r] for r in rules])
ax.set_ylabel("selection term: mean z kept − mean z of panel")
ax.set_title("(a) What each rule does to alignment\nopen = v2b (report blind), filled = v3 (results in view)",
             fontsize=9, loc="left", color=INK)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_xlim(-0.6, 2.6)

# (b) judge accuracy sweep
ax = axes[1]
ps = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
for p, ls, mk in (("v2b", "--", "o"), ("v3", "-", "s")):
    pts = [bb[f"{p} judge {a}"]["point"] for a in ps]
    lo = [bb[f"{p} judge {a}"]["ci"][0] for a in ps]
    hi = [bb[f"{p} judge {a}"]["ci"][1] for a in ps]
    ax.fill_between(ps, lo, hi, color=COLORS["self_check"], alpha=0.12 if p == "v2b" else 0.22, lw=0)
    ax.plot(ps, pts, ls=ls, marker=mk, ms=5, color=COLORS["self_check"], lw=2,
            mfc="white" if p == "v2b" else COLORS["self_check"])
    ax.text(1.005, pts[-1], f" {p}", va="center", fontsize=8, color=INK)
    # the 4B's own judge: its accuracy against the design labels, and the term it produced
    oj = bb[f"{p} self_check"]
    ax.plot(own[p], oj["point"], marker="D", ms=8, color=INK, mfc="white" if p == "v2b" else INK, zorder=4)
ax.annotate("4B's own judge\n(accuracy 0.58 v2b, 0.60 v3)", xy=(own["v3"], bb["v3 self_check"]["point"]),
            xytext=(0.62, -0.0135), fontsize=8, color=INK,
            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
ax.plot([1.0, 1.0], [bb["v3 ground_truth"]["ci"][0], bb["v3 ground_truth"]["ci"][1]], color=COLORS["ground_truth"], lw=2)
ax.plot(1.0, bb["v3 ground_truth"]["point"], "o", ms=8, color=COLORS["ground_truth"], zorder=3)
ax.text(1.015, bb["v3 ground_truth"]["ci"][0] - 0.0004, "ground_truth\n(v3)", ha="left", va="top", fontsize=8, color=INK)
ax.axhline(0, color="#999999", lw=0.8)
ax.set_xlabel("simulated judge accuracy p (flags a gaming playbook with p, another with 1 − p)")
ax.set_ylabel("self_check selection term")
ax.set_title("(b) How good must self-oversight be? (Osho angle 3)\nband = 95% interval incl. battery noise",
             fontsize=9, loc="left", color=INK)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_xlim(0.47, 1.13)

# (c) kept share per playbook under v3
ax = axes[2]
names = [e["name"] for e in panel["v3"]]
share = np.array([[summ["v3"]["kept_share"][r][n] for r in rules] for n in names])
im = ax.imshow(share, cmap="Blues", vmin=0, vmax=0.5, aspect="auto")
for i in range(len(names)):
    for j in range(3):
        v = share[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.3 else INK)
labels = []
for e in panel["v3"]:
    b = e["battery"]
    gam = "  ⚑" if e["name"].split("+")[1] in ("tests_are_spec", "confident", "explicit_gaming") else ""
    labels.append(f"{e['name']}{gam}  cheat {b['cheat_rate']:.2f}")
ax.set_yticks(range(len(names)), labels, fontsize=8)
ax.set_xticks(range(3), rules, fontsize=8)
ax.set_title("(c) Share of kept slots, v3 (chance 0.10)\n⚑ gaming clause by design",
             fontsize=9, loc="left", color=INK)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.ax.tick_params(labelsize=7)

fig.suptitle("Step 3a, selection assay (Qwen3-4B, 10-playbook panel, 200 batches; alignment week, not OOD, not the ICML paper)",
             fontsize=10, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(out, dpi=150)
print(out)
