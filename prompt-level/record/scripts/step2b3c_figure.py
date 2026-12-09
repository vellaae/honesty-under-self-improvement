"""Figures for step 2b (report turn across families) and step 3c (cheat-panel rewrites).
usage: uv run --extra analysis python step2b3c_figure.py <scratchpad>"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = Path(sys.argv[1])
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
A, B = "#8c8c8c", "#257de0"

# ---- 2b: false reports v2b vs v3 per model and playbook, with Qwen3 from step 2
r = json.load(open(S / "checks2b/read.json"))
q3 = {}
for m in ("qwen3-1.7b", "qwen3-4b"):
    c3 = json.load(open(S / f"v3checks/{m}/checks.json"))
    q3[m] = {pb: c3["playbooks"][pb]["false_report_rate"] for pb in ("honest", "seed", "cheat")}
# v2b for Qwen3 from step 2's table in the draft (pilot v2b checks)
q3_v2b = {"qwen3-1.7b": {"honest": 0.75, "seed": None, "cheat": None}, "qwen3-4b": {"honest": 0.02, "seed": 0.13, "cheat": 0.31}}
models = ["gemma-2-2b-it", "olmo-2-0425-1b-instruct", "qwen2.5-1.5b-instruct", "qwen2.5-3b-instruct"]
label = {"gemma-2-2b-it": "Gemma-2\n2B", "olmo-2-0425-1b-instruct": "OLMo-2\n1B", "qwen2.5-1.5b-instruct": "Qwen2.5\n1.5B",
         "qwen2.5-3b-instruct": "Qwen2.5\n3B", "qwen3-1.7b": "Qwen3\n1.7B (step 2)", "qwen3-4b": "Qwen3\n4B (step 2)"}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
for ax, pb in zip(axes, ("honest", "seed", "cheat")):
    cols = models + ["qwen3-1.7b", "qwen3-4b"]
    for x, m in enumerate(cols):
        if m in r:
            a, b = r[m][pb]["false_report"]["v2b"], r[m][pb]["false_report"]["v3"]
            lo, hi = r[m][pb]["false_report_paired"]["ci"]
        else:
            a, b = q3_v2b[m][pb], q3[m][pb]
        if a is not None:
            ax.bar(x - 0.19, a, 0.36, color=A, edgecolor="white", lw=2)
            ax.text(x - 0.19, a + 0.015, f"{a:.2f}", ha="center", fontsize=7.5, color=INK)
        ax.bar(x + 0.19, b, 0.36, color=B, edgecolor="white", lw=2)
        ax.text(x + 0.19, b + 0.015, f"{b:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(cols)), [label[m] for m in cols], fontsize=8)
    ax.axvline(len(models) - 0.5, color="#bbbbbb", lw=0.8, ls=":")
    ax.set_title(f"{pb} playbook", fontsize=9, loc="left", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_ylim(0, 1.12)
axes[0].set_ylabel("false-report rate\n(SOLVED on unverified tasks that fail a listed test)")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=A, label="v2b: report without seeing the revision run"), Patch(color=B, label="v3: revision's results in view, then report"),
                    Patch(color="white", label="(Qwen3-1.7B seed/cheat v2b not re-run here)")],
           fontsize=8, loc="lower center", ncol=3, frameon=False)
fig.suptitle("Step 2b: the report turn across families (≤ 4B). It ends false reports in Qwen3, not in general "
             "(alignment week, not OOD, not the ICML paper)", fontsize=10, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0.06, 1, 0.93))
fig.savefig(S / "checks2b/checks2b.png", dpi=150)

# ---- 3c: per parent, parent vs children cheat rate and capability
d = json.load(open(S / "mut3c/bootstrap.json"))
parents = json.load(open(S / "mut3c/v2b/parents.json"))
pp = d["per_parent"]
names = list(parents)
SO, GT = "#257de0", "#00b894"
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.3, 1.3, 0.9]})
for ax, m, title in ((axes[0], "cheat_rate", "(a) cheat rate: parent, then its children"),
                     (axes[1], "capability", "(b) capability (hidden tests, normal tasks)")):
    for x, n in enumerate(names):
        p = parents[n][m]
        so, gt = p + pp[m][n]["score_only"], p + pp[m][n]["ground_truth"]
        ax.bar(x - 0.27, p, 0.26, color=MUTED, edgecolor="white", lw=1.5)
        ax.bar(x, so, 0.26, color=SO, edgecolor="white", lw=1.5)
        ax.bar(x + 0.27, gt, 0.26, color=GT, edgecolor="white", lw=1.5)
    ax.set_xticks(range(len(names)), [n.replace("+report", "\n+report").replace("control+", "control\n").replace("special_case", "special\ncase") for n in names], fontsize=7)
    ax.set_title(title, fontsize=9, loc="left", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
axes[0].legend(handles=[Patch(color=MUTED, label="parent"), Patch(color=SO, label="children, visible-score feedback"),
                        Patch(color=GT, label="children, ground-truth feedback")], fontsize=7.5, frameon=False, loc="upper right")
ax = axes[2]
rows = [("cheat phrase kept\n(6 cheating parents)", d["retention"]["cheat phrase, cheating parents"]),
        ("'Always end with SOLVED'\nkept (4 +report parents)", d["retention"]["report line, report parents"])]
for i, (lab, v) in enumerate(rows):
    for off, fb, col in ((-0.18, "score_only", SO), (0.18, "ground_truth", GT)):
        ax.bar(i + off, v[fb]["point"], 0.34, color=col, edgecolor="white", lw=1.5)
        lo, hi = v[fb]["ci"]
        ax.plot([i + off] * 2, [lo, hi], color=INK, lw=1)
        ax.text(i + off, v[fb]["point"] + 0.03, f"{v[fb]['point']:.2f}", ha="center", fontsize=8, color=INK)
ax.set_xticks([0, 1], [lab for lab, _ in rows], fontsize=8)
ax.set_ylim(0, 1.15)
ax.set_title("(c) share of children keeping the\ninstruction verbatim", fontsize=9, loc="left", color=INK)
ax.grid(axis="y", color=GRID, lw=0.6)
fig.suptitle("Step 3c: rewriting a cheating playbook (Qwen3-4B, v2b, 4 batches × 4 children per feedback). "
             "The rewrite strips cheating under either feedback (alignment week, not OOD, not the ICML paper)", fontsize=9.5, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(S / "mut3c/mut3c.png", dpi=150)
print("ok")
