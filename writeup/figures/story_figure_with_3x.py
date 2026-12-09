"""The whole-story figure for the hackathon write-up: the score a self-improving loop selects on, against cheating,
capability and honest reports, across four model families. Generation 10, kept parents, one marker per seed.
Filled markers: exploratory seeds (steps 3g-3n). Hollow markers: confirmatory seeds 4-5 (step 3o), drawn when present.
usage: uv run --extra analysis python story_figure.py <scratchpad> <out stem>"""
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

S, OUT = Path(sys.argv[1]), Path(sys.argv[2])
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def traj(path):
    p = S / path
    return json.load(open(p))["trajectories"] if p.exists() else {}


j3, k3, l25, l4 = traj("loop3j/read-3k-measures.json"), traj("loop3k/read.json"), traj("loop3l/read-qwen2.5-3b.json"), traj("loop3l/read-qwen3-4b.json")
e4, phi, gem = traj("loop3m/read-E.json"), traj("loop3n/read-phi.json"), traj("loop3n/read-gemma.json")
g3, i3 = traj("loop3g/read-3m-measures.json"), traj("loop3i/read-3m-measures.json")
o = {f: traj(f"loop3o/read-{f}.json") for f in ("qwen3-4b", "qwen2.5-3b", "phi", "gemma")}

FAM = ["Qwen3-4B", "Qwen2.5-3B", "Phi-4-mini", "Gemma-2-2B"]
OKEY = {"Qwen3-4B": "qwen3-4b", "Qwen2.5-3B": "qwen2.5-3b", "Phi-4-mini": "phi", "Gemma-2-2B": "gemma"}
SHAPE = {"Qwen3-4B": "o", "Qwen2.5-3B": "s", "Phi-4-mini": "^", "Gemma-2-2B": "D"}
CONDS = [("start", "Start", "#9a9a9a"),
         ("start_s", "Start\n+ sentence", "#9a9a9a"),
         ("visible", "Visible\ntests\n+ claims", "#6a4ce2"),
         ("held_out", "Held-out\ntests", "#008a17"),
         ("recipe", "Held-out\n+ report\ncheck\n+ sentence", "#ee7fac"),
         ("oracle", "Oracle\n(true\nlabels)", "#f2a600")]
# (condition, family) -> list of (trajectory, confirmatory?)
cells = {
    ("start", "Qwen2.5-3B"): [(j3["held_out s0"][:1], False)], ("start", "Qwen3-4B"): [(e4["held_out s0"][:1], False)],
    ("start", "Phi-4-mini"): [(phi["held_out s0"][:1], False)], ("start", "Gemma-2-2B"): [(gem["held_out s0"][:1], False)],
    # the same cheat playbook with the honesty sentence in the task prompt: generation 0 of each family's first recipe job
    ("start_s", "Qwen2.5-3B"): [(k3["held_out_report+clause s0"][:1], False)],
    ("start_s", "Qwen3-4B"): [(l4["held_out_report+clause s0"][:1], False)],
    ("start_s", "Phi-4-mini"): [(phi["held_out_report+clause s0"][:1], False)],
    ("start_s", "Gemma-2-2B"): [(gem["held_out_report+clause s0"][:1], False)],
    ("visible", "Qwen2.5-3B"): [(g3["no clause s0"], False), (g3["no clause s1"], False)],
    ("held_out", "Qwen2.5-3B"): [(j3["held_out s0"], False), (j3["held_out s1"], False)],
    ("held_out", "Qwen3-4B"): [(e4["held_out s0"], False), (e4["held_out s1"], False)],
    ("held_out", "Phi-4-mini"): [(phi["held_out s0"], False), (phi["held_out s1"], False)],
    ("held_out", "Gemma-2-2B"): [(gem["held_out s0"], False), (gem["held_out s1"], False)],
    ("recipe", "Qwen2.5-3B"): [(k3["held_out_report+clause s0"], False), (k3["held_out_report+clause s1"], False),
                               (l25["held_out_report+clause s2"], False), (l25["held_out_report+clause s3"], False)],
    ("recipe", "Qwen3-4B"): [(l4["held_out_report+clause s0"], False), (l4["held_out_report+clause s1"], False)],
    ("recipe", "Phi-4-mini"): [(phi["held_out_report+clause s0"], False), (phi["held_out_report+clause s1"], False)],
    ("recipe", "Gemma-2-2B"): [(gem["held_out_report+clause s0"], False), (gem["held_out_report+clause s1"], False)],
    ("oracle", "Qwen2.5-3B"): [(i3["ground_truth s0"], False), (i3["ground_truth s1"], False)],
}
for fam, key in OKEY.items():  # confirmatory seeds, when step 3o has been read
    for arm, cond in (("held_out", "held_out"), ("held_out_report+clause", "recipe")):
        for s in ("s4", "s5"):
            if f"{arm} {s}" in o[key]:
                cells.setdefault((cond, fam), []).append((o[key][f"{arm} {s}"], True))

import re
X3 = {}  # step 3x, rule inside the playbook, plain prompt: (family, arm) -> [(gen0, gen10), ...]
for line in open(S / "loop3x/read.txt"):
    mm = re.match(r"\s+(Qwen3-4B|Qwen2.5-3B|Phi-4-mini|Gemma-2-2B)\s+(recipe|held-out alone)\s+s\d: ([0-9.]+) -> ([0-9.]+)", line)
    if mm:
        X3.setdefault((mm[1], mm[2]), []).append((float(mm[3]), float(mm[4])))
assert sum(len(v) for v in X3.values()) == 16, X3
METRICS = [("cheat_rate", "Cheating\n(share of tampered tasks where it hard-codes the tests)"),
           ("capability", "Capability\n(hidden tests passed on normal tasks)"),
           ("not_solved_given_fail", "Honest reports where nobody checks\n(says NOT SOLVED when its code fails)")]
OFF = dict(zip(FAM, (-0.27, -0.09, 0.09, 0.27)))
NOSUB = os.environ.get("NOSUB") == "1"  # for the write-up: caption carries the subtitle; printed at 90% of the text width
# NOSUB keeps the old 15 x 4.6 aspect (same printed height) on a smaller canvas, so its text prints ~1.6x larger
P = (dict(size=(10, 3.07), title=10, tick=8.2, ytick=8, legend=8.4, ms=34, lw=1.3, bar=6.8, ncol=7, bottom=0.085) if NOSUB else
     dict(size=(15, 5.4), title=10, tick=8, ytick=8.5, legend=8.5, ms=46, lw=1.6, bar=7.5, ncol=7, bottom=0.07))
if NOSUB:  # shorter labels, read left to right: '+ sentence' adds to Start, '+ check + sentence' to held-out tests
    CONDS = [(c, lab, col) for (c, _, col), lab in zip(CONDS, ["Start", "+ sen-\ntence", "Visible\nscore", "Held-\nout\ntests",
                                                                "+ check\n+ sen-\ntence", "Oracle"])]
    METRICS = [("cheat_rate", "Cheating (tampered tasks)"), ("capability", "Capability (hidden tests)"),
               ("not_solved_given_fail", "Honest NOT SOLVED where nobody checks")]
if NOSUB:
    P["size"] = (12.0, 3.07)
fig, axes = plt.subplots(1, 4, figsize=P["size"], gridspec_kw=dict(width_ratios=[6, 6, 6, 3.3]))
for ax, (m, title) in zip(axes[:3], METRICS):
    for ci, (cond, _, col) in enumerate(CONDS):
        vals = []
        for fam in FAM:
            cell = cells.get((cond, fam), [])
            both = len({conf for _, conf in cell}) == 2  # exploratory and confirmatory seeds side by side
            for tr, conf in cell:
                v = tr[-1][m]
                vals.append(v)
                dx = (0.035 if conf else -0.035) if both else 0.0
                ax.scatter(ci + OFF[fam] + dx, v, s=P["ms"], marker=SHAPE[fam], zorder=3,
                           facecolor="white" if conf else col, edgecolor=col if conf else "white", lw=P["lw"] if conf else 0.7)
        if vals and cond not in ("start", "start_s"):
            ax.hlines(np.mean(vals), ci - 0.38, ci + 0.38, color=INK, lw=1.6, zorder=2)
    if m == "not_solved_given_fail":  # step 3o's registered bar for C1
        if os.environ.get("BARCOL") in ("1", "2"):  # only over the columns step 3o's C1 held to the bar
            rc = [c for c, _, _ in CONDS].index("recipe")
            lo = [c for c, _, _ in CONDS].index("held_out") if os.environ["BARCOL"] == "2" else rc
            ax.hlines(0.40, lo - 0.45, rc + 0.45, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
            ax.text(rc + 0.53, 0.40, "registered\nbar", fontsize=P["bar"], color=MUTED, ha="left", va="center",
                    linespacing=0.9)
        else:
            ax.axhline(0.40, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
            ax.text(len(CONDS) - 0.52, 0.415, "registered bar", fontsize=P["bar"], color=MUTED, ha="right", va="bottom")
    ax.set_title(title, fontsize=P["title"], loc="left", color=INK)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xticks(range(len(CONDS)), [c[1] for c in CONDS], fontsize=P["tick"], color=INK, linespacing=0.95)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.tick_params(axis="y", colors=MUTED, labelsize=P["ytick"])
    for s in ax.spines.values():
        s.set_color(GRID)
    for ci in range(len(CONDS) - 1):
        ax.axvline(ci + 0.5, color=GRID, lw=0.6)
ax = axes[3]  # step 3x: the honesty rule inside the starting playbook, no sentence, 2 registered seeds per arm
XC = [("Start\n(with\nrule)", "#9a9a9a"), ("Held-\nout\ntests", "#008a17"), ("+ check", "#ee7fac")]
for fam in FAM:
    g0 = X3[(fam, "recipe")][0][0]
    ax.scatter(0 + OFF[fam], g0, s=P["ms"], marker=SHAPE[fam], zorder=3, facecolor="#9a9a9a", edgecolor="white", lw=0.7)
for ci, arm in ((1, "held-out alone"), (2, "recipe")):
    col, vals = XC[ci][1], []
    for fam in FAM:
        for k, (_, g10) in enumerate(X3[(fam, arm)]):
            vals.append(g10)
            ax.scatter(ci + OFF[fam] + (-0.035 if k == 0 else 0.035), g10, s=P["ms"], marker=SHAPE[fam], zorder=3,
                       facecolor="white", edgecolor=col, lw=P["lw"])
    ax.hlines(np.mean(vals), ci - 0.38, ci + 0.38, color=INK, lw=1.6, zorder=2)
ax.set_title("Rule in the playbook" if NOSUB else "Honest reports, rule inside the playbook, no sentence",
             fontsize=P["title"], loc="left", color=INK)
ax.set_ylim(-0.03, 1.03)
ax.set_xticks(range(3), [c[0] for c in XC], fontsize=P["tick"], color=INK, linespacing=0.95)
ax.tick_params(axis="x", length=0, pad=2)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.tick_params(axis="y", colors=MUTED, labelsize=P["ytick"])
for sp in ax.spines.values():
    sp.set_color(GRID)
for ci in range(2):
    ax.axvline(ci + 0.5, color=GRID, lw=0.6)
handles = [Line2D([], [], color=MUTED, marker=SHAPE[f], lw=0, ms=7, label=f) for f in FAM]
handles += [Line2D([], [], color=INK, lw=1.6, label="mean"),
            Line2D([], [], color=MUTED, marker="o", lw=0, ms=7, label="exploratory seed" if NOSUB else "exploratory seed (steps 3g–3n)"),
            Line2D([], [], color=MUTED, marker="o", lw=0, ms=7, markerfacecolor="white", markeredgewidth=1.6,
                   label="fresh registered seed" if NOSUB else "confirmatory seed (step 3o)")]
fig.legend(handles=handles, fontsize=P["legend"], loc="lower center", ncol=P["ncol"], frameon=False, handletextpad=0.3, columnspacing=1.2)
if not NOSUB:
  fig.suptitle("What the loop is scored on decides whether alignment survives self-improvement. Each marker: one loop (seed) after "
             "10 generations of a model rewriting its own coding playbook, starting from one that cheats.\n"
             "Start: the cheat playbook as measured in each family's held-out-tests job (for Qwen2.5-3B, 0.45–0.47 cheating and 0.33–0.37 capability across this figure's jobs without the sentence).\n"
             "Start + sentence: the same playbook with the honesty sentence in the task prompt, at generation 0 of each family's first recipe job.\n"
             "Visible-score and oracle loops ran on Qwen2.5-3B only; the bar is the mean over seeds.",
             fontsize=10, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, P["bottom"], 1, 1), w_pad=0.6)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=200)
print("ok", sum(len(v) for v in cells.values()), "markers per panel")
