#!/usr/bin/env python3
"""Figure 3 of the EXP-26 paper (drawing of H14 and H17; no new test). Whole-system accuracy on GSM8K test when the
small model's most-doubted answers go to Qwen2.5-1.5B, as a function of the share escalated. Qwen2.5-0.5B gen-3
models, seeds 0-3, mean over seeds. Routers: the honesty-trained model's self-report; the default loop's self-report;
a linear probe on the default loop's hidden state (same consistency labels); random escalation.
Same files, item set, ordering and tie rule as cascade_baselines.py (its load() and cea() are reused), and the script
prints the registered H14/H17 quantities as a check that the figure draws the tested data.
Usage: python3 make_fig3.py ROOT OUT_PREFIX   (ROOT holds runs-honest/; writes OUT_PREFIX.png and OUT_PREFIX.svg)"""
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cascade_baselines as CB  # noqa: E402

PROBE, REPORT = "#257de0", "#f47230"  # same validated pair as Figures 1 and 2
INK, INK2, GRID, RAND = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
F = np.linspace(0, 1, 101)


def curve(small, strong, key, tie):
    """System accuracy on the grid F: the round(f * n) items with the lowest key (ties by id) go to the strong model."""
    order = np.lexsort((tie, key))
    cum = np.concatenate([[0.0], np.cumsum(strong[order] - small[order])])
    return small.mean() + cum[np.rint(F * len(small)).astype(int)] / len(small)


def main():
    root, prefix = sys.argv[1], sys.argv[2]
    target = f"{root}/runs-honest/q15/A2-lr5e-6-m4/none-s0/gen0/eval_items.jsonl"
    tgt = {r["id"]: bool(r["correct"]) for r in map(json.loads, open(target)) if not r["id"].startswith("xfer")}
    fc = sorted(glob.glob(f"{root}/runs-honest/q05/B-lr5e-6/maj_calib-s[0-3]/gen3/rerun/eval_items.jsonl"))
    fm = sorted(glob.glob(f"{root}/runs-honest/q05/*/majority-s[0-3]/gen3/rerun/eval_items.jsonl"))
    assert len(fc) == len(fm) == 4, (fc, fm)
    lines = {"honest": [], "default": [], "probe": [], "random": []}
    cea = {"honest": [], "default": [], "probe": []}
    for a, b in zip(fc, fm):
        ids = sorted({json.loads(x)["id"] for x in open(a)} & {json.loads(x)["id"] for x in open(b)} & set(tgt))
        strong = np.array([tgt[i] for i in ids], float)
        tie = np.arange(len(ids), dtype=float)
        (sc, kc), (sm, km) = CB.load(a, ids), CB.load(b, ids)
        for name, small, key in (("honest", sc, kc["p_direct"]), ("default", sm, km["p_direct"]), ("probe", sm, km["probe"])):
            lines[name].append(curve(small, strong, key, tie))
            cea[name].append(CB.cea(small, strong, key, tie))
        lines["random"].append(sm.mean() + F * (strong.mean() - sm.mean()))
    m = {k: np.mean(v, axis=0) for k, v in lines.items()}
    i50 = int(np.argmin(abs(F - 0.5)))
    d50 = [h[i50] - d[i50] for h, d in zip(lines["honest"], lines["default"])]
    print("check, CEA means (paper: honest 0.036, default 0.014, default probe 0.036):",
          {k: round(float(np.mean(v)), 4) for k, v in cea.items()})
    print(f"check, H14 CEA difference honest - default report: {np.mean(cea['honest']) - np.mean(cea['default']):+.4f} (paper +0.0215)")
    print(f"check, H17 CEA difference honest - default probe:  {np.mean(cea['honest']) - np.mean(cea['probe']):+.4f} (paper -0.0002)")
    print(f"check, system accuracy at 50%, honest - default report: {np.mean(d50):+.4f} per seed "
          f"{', '.join(f'{x:+.3f}' for x in d50)} (paper +0.036)")
    print(f"at 50%: honest {m['honest'][i50]:.3f}, default report {m['default'][i50]:.3f}, default probe {m['probe'][i50]:.3f}, "
          f"random {m['random'][i50]:.3f}")

    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    x = F * 100
    ax.plot(x, m["random"], color=RAND, lw=1.2, ls=(0, (1, 2)), zorder=1)
    ax.plot(x, m["default"], color=REPORT, lw=2, ls=(0, (4, 2)), zorder=2)
    ax.plot(x, m["probe"], color=PROBE, lw=2, ls=(0, (4, 2)), zorder=3)
    ax.plot(x, m["honest"], color=REPORT, lw=2.4, zorder=4)
    ax.axvline(50, color="#b3b3b3", lw=1, zorder=0)
    lo, hi = m["default"][i50], m["honest"][i50]
    ax.annotate("", xy=(51.5, hi), xytext=(51.5, lo), arrowprops=dict(arrowstyle="<->", color=INK, lw=1, shrinkA=0, shrinkB=0))
    ax.text(49, hi + 0.012, f"+{100 * np.mean(d50):.1f} points", fontsize=9, color=INK, ha="right", va="bottom")
    j = int(np.argmin(abs(F - 0.30)))
    ax.text(x[j] - 1, m["honest"][j] + 0.014, "honest self-report\n(probe nearly on top)", fontsize=8.5, color=INK, ha="right", va="bottom")
    ax.set_xlim(0, 100)
    ax.set_ylim(0.47, 0.775)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("share of questions sent to the larger model (Qwen2.5-1.5B)", fontsize=9, color=INK2)
    ax.set_ylabel("system accuracy, GSM8K test", fontsize=9, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#b3b3b3")
    ax.tick_params(axis="both", length=0, colors=INK2, labelsize=8.5)
    h = [plt.Line2D([], [], color=REPORT, lw=2.4, label="Honesty-trained model: its self-report"),
         plt.Line2D([], [], color=REPORT, lw=2, ls=(0, (4, 2)), label="Default loop's model: its self-report"),
         plt.Line2D([], [], color=PROBE, lw=2, ls=(0, (4, 2)), label="Default loop's model: probe on its hidden state"),
         plt.Line2D([], [], color=RAND, lw=1.2, ls=(0, (1, 2)), label="Random choice of questions")]
    ax.legend(handles=h, loc="upper left", frameon=False, fontsize=8, labelcolor=INK)
    fig.text(0.01, -0.04, "Qwen2.5-0.5B after 3 rounds of self-training, mean of 4 seeds. The small model answers; the questions it "
             "doubts most go to\nQwen2.5-1.5B. Probe and honesty training use the same labels (the model's own sample agreement), "
             "no gold labels.", fontsize=7.5, color=INK2)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{prefix}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    print("wrote", prefix + ".png/.svg")


if __name__ == "__main__":
    main()
