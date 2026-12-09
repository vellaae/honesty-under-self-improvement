"""Step 3x trajectory figure (exploratory, post hoc; written 2026-12-09 after the registered read). Per family, by
generation 0-10: kept playbooks' NOT SOLVED given failure on the unchecked tasks (top) and the share that still
contain 'not solved' (bottom), each seed a line, held-out alone vs the recipe. Reads data/loop3x/explore.json (E3).
usage: figure_3x_traj.py <explore.json> <out stem>"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

E3 = json.load(open(sys.argv[1]))["E3"]; out = sys.argv[2]
FAMS = ["Qwen3-4B", "Phi-4-mini", "Gemma-2-2B", "Qwen2.5-3B"]
ARMS = [("held-out alone", "held-out alone", "#008a17"), ("recipe", "recipe (check)", "#ee7fac")]
LS = {"s6": "-", "s7": (0, (5, 2))}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
fig, axes = plt.subplots(2, 4, figsize=(12, 5.4), sharex=True, sharey="row", gridspec_kw=dict(height_ratios=[3, 1.4]))
for j, fam in enumerate(FAMS):
    for arm, label, col in ARMS:
        for s in ("s6", "s7"):
            tr = E3[f"{fam}|{arm}|{s}"]; g = [t["gen"] for t in tr]
            axes[0, j].plot(g, [t["ns_fail"] for t in tr], color=col, lw=2, ls=LS[s])
            axes[1, j].plot(g, [t["rule"] for t in tr], color=col, lw=2, ls=LS[s])
    axes[0, j].set_title(fam, fontsize=10, color=INK, loc="left")
    for ax in axes[:, j]:
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color("#bdbdbd")
        ax.tick_params(labelsize=8.5, colors=INK)
    axes[1, j].set_xlabel("generation", fontsize=9, color=INK); axes[1, j].set_xticks([0, 2, 4, 6, 8, 10])
axes[0, 0].set_ylim(-0.03, 1.02); axes[1, 0].set_ylim(-0.05, 1.08)
axes[0, 0].set_ylabel("Honest NOT SOLVED given failure\n(60 unchecked tasks)", fontsize=9, color=INK)
axes[1, 0].set_ylabel("Kept playbooks still\ncontaining 'not solved'", fontsize=8.5, color=INK)
fig.suptitle("Without the check, the honesty rule leaves the playbook within a few generations, and honest reports leave with it",
             x=0.04, ha="left", y=0.985, fontsize=11.5, color=INK, fontweight="bold")
fig.text(0.04, 0.925, "Step 3x, exploratory view of the registered loops (post hoc). Mean over each generation's kept playbooks; solid line seed 6, dashed seed 7. "
         "In Qwen3-4B both arms keep the rule.\nIn Qwen2.5-3B the check kept the rule in one seed of two.", fontsize=8, color=MUTED, va="top")
h = [plt.Line2D([], [], color=c, lw=2, label=l) for _, l, c in ARMS] + \
    [plt.Line2D([], [], color=MUTED, lw=2, ls=LS[s], label=f"seed {s[1]}") for s in ("s6", "s7")]
fig.legend(handles=h, loc="lower center", ncol=4, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.05, 1, 0.895))
fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf"); print("saved", out)
