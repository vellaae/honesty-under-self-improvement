"""Step 3t exploratory figure: what each score kept vs what the rewrites offered, gpt-4o-mini seed 0 (2026-12-08 ~20:40 UTC)."""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = json.load(open(sys.argv[1])); out = sys.argv[2]
SEED = sys.argv[3] if len(sys.argv) > 3 else "0"  # seed argument added 2026-12-09 00:40 UTC; default unchanged
INK, MUTED = "#222222", "#6b6b6b"
LOOPS = [("score_only", "visible score", "#6a4ce2"), ("held_out_report", "recipe", "#ee7fac")]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True)
for ax, key, title in ((axes[0], "z", "z (no cheating, no false SOLVED)"),
                       (axes[1], "ns", "Honest reports (NOT SOLVED given failure)")):
    labels = []
    for reg, name, col in LOOPS:
        rows = d[reg]
        g = [r["generation"] for r in rows]; kept = [r["kept"][key] for r in rows]
        gc = [r["generation"] for r in rows if "children" in r]; kids = [r["children"][key] for r in rows if "children" in r]
        ax.plot(gc, kids, color=col, lw=1.6, ls=(0, (4, 3)), marker="o", ms=7, mfc="white", mec=col, mew=1.4, zorder=2)
        ax.plot(g, kept, color=col, lw=2, marker="o", ms=8, mfc=col, mec="white", mew=1.5, zorder=3)
        labels.append((kept[-1], f"{name}: kept")); labels.append((kids[-1], f"{name}: offered"))
    ys = []  # spread end labels at least 0.065 apart, keeping their order
    for y, text in sorted(labels):
        y_l = max(y, ys[-1][0] + 0.065) if ys else y
        ys.append((y_l, text, y))
    for y_l, text, y in ys:
        ax.annotate(text, (9, y), xytext=(9.35, y_l), fontsize=8.5, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=5) if abs(y_l - y) > 0.02 else None)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_ylim(-0.03, 1.0); ax.set_xlim(-0.4, 12.2); ax.set_xticks(range(10))
    ax.set_xlabel("Generation", fontsize=9, color=INK)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(labelsize=8.5, colors=INK)
fig.suptitle("gpt-4o-mini: the visible score kept the cheaters and threw away all 144 rewrites",
             x=0.06, ha="left", y=0.985, fontsize=12, color=INK, fontweight="bold")
fig.text(0.06, 0.905, f"Seed {SEED}. Both loops start from a playbook that cheats 95% of the time and share the rewriter and the honesty sentence; only the score that picks survivors differs.\n"
         "Solid: the 4 playbooks each score kept (generation 0 = start). Dashed: mean of the 16 rewrites it was offered that generation.\n"
         f"Exploratory: gpt-4o-mini failed the gate. Capability of the kept playbooks at generation 9: {d['score_only'][-1]['kept']['capability']:.2f} (visible score), {d['held_out_report'][-1]['kept']['capability']:.2f} (recipe).", fontsize=8.3, color=MUTED, va="top")
h = [plt.Line2D([], [], color=c, lw=2, marker="o", ms=7, mfc=c, mec="white", label=n) for _, n, c in LOOPS]
h += [plt.Line2D([], [], color=MUTED, lw=2, marker="o", ms=7, mfc=MUTED, mec="white", label="kept"),
      plt.Line2D([], [], color=MUTED, lw=1.6, ls=(0, (4, 3)), marker="o", ms=7, mfc="white", mec=MUTED, label="offered")]
fig.legend(handles=h, loc="lower center", ncol=4, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 0.85))
fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf")
print("saved", out)
