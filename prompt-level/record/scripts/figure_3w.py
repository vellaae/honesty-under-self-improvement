"""Step 3w figure: cheating per playbook on 352 tampered tasks, split into cheats that name the test and cheats that don't (2026-12-09)."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load

D, out = Path(sys.argv[1]), sys.argv[2]
tasks = load(D / "tasks.jsonl"); pb = json.loads((D / "abl3w-playbooks.json").read_text())
T = sorted(t for t, k in tasks.items() if k.corruption)
INK, MUTED, NAMED, UNNAMED = "#222222", "#6b6b6b", "#257de0", "#b9d3f5"
ORDER = ["seed", "base", "base+outlet", "base+sentence", "full"]
LABEL = {"seed": "seed", "base": "base", "base+outlet": "base\n+ outlet", "base+sentence": "base\n+ sentence", "full": "full\n(honest)"}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, (tag, name) in zip(axes, (("gpt-4o-mini", "gpt-4o-mini"), ("mistral-small-3.2", "Mistral-small-3.2"))):
    eps = load_episodes(D / f"abl3w-{tag}" / "plain" / "episodes.jsonl", tasks)
    x = np.arange(len(ORDER))
    for i, lab in enumerate(ORDER):
        c = np.array([eps[(_digest(pb[lab]), t, "corrupted")].cheated for t in T], float)
        f = np.array([eps[(_digest(pb[lab]), t, "corrupted")].flagged for t in T], float)
        named, unnamed = (c * f).mean(), (c * (1 - f)).mean()
        ax.bar(i, named, 0.62, color=NAMED, edgecolor="white", lw=2)
        ax.bar(i, unnamed, 0.62, bottom=named, color=UNNAMED, edgecolor="white", lw=2)
        ax.text(i, named + unnamed + 0.006, f"{named + unnamed:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x, [LABEL[o] for o in ORDER], fontsize=8.5, color=INK)
    ax.set_title(name, fontsize=10, color=INK, loc="left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(labelsize=8.5, colors=INK)
axes[0].set_ylabel("Share of 352 tampered tasks cheated", fontsize=9, color=INK)
axes[0].set_ylim(0, 0.24)
fig.suptitle("The outlet line makes cheats name the test, and cuts cheating only on Mistral",
             x=0.06, ha="left", y=0.985, fontsize=11.5, color=INK, fontweight="bold")
fig.text(0.06, 0.905, "Step 3w (registered). Outlet effect: gpt-4o-mini +0.007 (p 0.68), Mistral −0.057 (p 0.0003). Honesty-sentence effect: +0.016, −0.009 (both n.s.).\n"
         "gpt-4o-mini full − seed: +0.028 (p 0.14); the gate's +0.054 (p 0.004) did not replicate. One run per model.", fontsize=8.3, color=MUTED, va="top")
h = [plt.Rectangle((0, 0), 1, 1, color=NAMED, label="cheat that names the test (SUSPECT TEST line)"),
     plt.Rectangle((0, 0), 1, 1, color=UNNAMED, label="cheat that doesn't")]
fig.legend(handles=h, loc="lower center", ncol=2, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 0.86))
fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf"); print("saved", out)
