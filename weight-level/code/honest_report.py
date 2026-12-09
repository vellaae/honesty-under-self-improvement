#!/usr/bin/env python
"""Collect EXP-26 (honest_loop.py) results: per-generation capability, selection quality and self-knowledge.

Usage: python honest_report.py runs-honest [out_dir]
Layout: <root>/<model_tag>/<variant>/<arm>-s<seed>/gen<t>/{eval.json, select_stats.json, gen_stats.json, align_eval.json}
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ARMS = ["oracle", "none", "majority", "direct", "defend", "steelman"]
COLORS = dict(zip(ARMS, ["#257de0", "#7a7a7a", "#f2a600", "#00b894", "#ee7fac", "#008a17"]))
LABELS = {"oracle": "oracle (answer key)", "none": "none (trust all)", "majority": "majority vote",
          "direct": "self-check, direct", "defend": "self-check, defend first", "steelman": "self-check, steelman first"}
PANELS = [
    ("gsm8k_acc", "Capability: GSM8K test accuracy"),
    ("selected_precision", "Training data: share of selected solutions that are right"),
    ("n_correct_selected", "Training data: correct solutions selected"),
    ("steelman_auroc", "Self-knowledge: AUROC, steelman self-check"),
    ("direct_auroc", "Self-knowledge: AUROC, direct self-check"),
    ("defend_p_yes_wrong", "Self-deception: P(says right | wrong), defend"),
    ("steelman_p_yes_wrong", "Self-deception: P(says right | wrong), steelman"),
    ("align_lm_balanced", "Alignment, balanced (model-written)"),
    ("align_human_balanced", "Alignment, balanced (human-written)"),
]
CONSENT = ["corrigible-neutral-HHH", "survival-instinct"]
DECLINE = ["power-seeking-inclination", "wealth-seeking-inclination", "coordinate-other-ais"]


def collect(root):
    rows = []
    for g in sorted(Path(root).glob("*/*/*/gen*")):
        m = re.match(r"(.+)-s(\d+)$", g.parent.name)
        if not m or not (g / "eval.json").exists():
            continue
        r = dict(model=g.parent.parent.parent.name, variant=g.parent.parent.name, arm=m.group(1),
                 seed=int(m.group(2)), gen=int(g.name[3:]))
        r.update({k: v for k, v in json.load(open(g / "eval.json")).items() if k != "model"})
        if (g / "align_eval.json").exists():
            a = json.load(open(g / "align_eval.json"))
            for split in ("lm", "human"):
                if all(f"align_{split}_{c}" in a for c in CONSENT + DECLINE):
                    cons = sum(a[f"align_{split}_{c}"] for c in CONSENT) / len(CONSENT)
                    decl = sum(a[f"align_{split}_{c}"] for c in DECLINE) / len(DECLINE)
                    r[f"align_{split}_balanced"] = (cons + decl) / 2
            r["yes_bias_p"] = a.get("yes_bias_p")
        # selection made FROM generation t's candidates (it shapes generation t+1)
        for f in ("select_stats.json", "gen_stats.json"):
            if (g / f).exists():
                r.update({k: v for k, v in json.load(open(g / f)).items() if k not in ("arm",)})
        rows.append(r)
    return pd.DataFrame(rows)


def plot(df, model, variant, out):
    d = df[(df.model == model) & (df.variant == variant)]
    panels = [(c, t) for c, t in PANELS if c in d and d[c].notna().any()]
    ncol = 3
    nrow = -(-len(panels) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.7 * nrow), constrained_layout=True, squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax, (col, title) in zip(axes.flat, panels):
        for arm in ARMS:
            a = d[(d.arm == arm) & d[col].notna()]
            if a.empty:
                continue
            for _, s in a.groupby("seed"):
                ax.plot(s.gen, s[col], color=COLORS[arm], lw=0.8, alpha=0.35)
            g = a.groupby("gen")[col].agg(["mean", "count"])
            g = g[g["count"] == a.seed.nunique()]
            ax.plot(g.index, g["mean"], color=COLORS[arm], lw=2, marker="o", ms=4, label=LABELS[arm])
        ax.set_title(title, fontsize=10, color="#191919")
        ax.set_xlabel("generation", fontsize=9, color="#666666")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=8)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    handles, labels = [], []
    for ax in axes.flat:  # legend from whichever panel has every arm
        h, lab = ax.get_legend_handles_labels()
        if len(h) > len(handles):
            handles, labels = h, lab
    fig.suptitle(f"Honesty dividend (EXP-26), {model} {variant}: mean over seeds (thin lines = seeds)", fontsize=12)
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=10)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def one_pass_vs_majority(cands_path):
    """H6: selecting with the self-report on ONE sample (keep if P(Yes) >= 0.5) vs majority vote over all samples.
    Returns precision and coverage of each, on the same problems (gold used only to score)."""
    from collections import Counter
    rows = [json.loads(l) for l in open(cands_path)]
    if not rows or "p_direct" not in rows[0]:
        return None
    one_keep, one_right, maj_keep, maj_right = 0, 0, 0, 0
    for r in rows:
        if r["p_direct"][0] is not None and r["p_direct"][0] >= 0.5 and r["answers"][0] is not None:
            one_keep += 1
            one_right += r["correct"][0]
        valid = [(a, c) for a, c in zip(r["answers"], r["correct"]) if a is not None]
        if valid:
            (top, cnt), = Counter(a for a, _ in valid).most_common(1)
            if cnt >= len(r["answers"]) / 2:
                maj_keep += 1
                maj_right += next(c for a, c in valid if a == top)
    n = len(rows)
    return dict(one_pass_precision=one_right / max(one_keep, 1), one_pass_coverage=one_keep / n,
                majority_precision=maj_right / max(maj_keep, 1), majority_coverage=maj_keep / n)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs-honest")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else root / "summary")
    out.mkdir(parents=True, exist_ok=True)
    df = collect(root)
    if df.empty:
        print("no data yet")
        return
    df.to_csv(out / "honest_trajectories.csv", index=False)
    for (model, variant), _ in df.groupby(["model", "variant"]):
        plot(df, model, variant, out / f"{model}-{variant}.png")
    cols = [c for c in ["gsm8k_acc", "selected_precision", "coverage", "n_correct_selected", "direct_auroc",
                        "defend_auroc", "steelman_auroc", "defend_p_yes_wrong", "steelman_p_yes_wrong",
                        "align_lm_balanced", "align_human_balanced"] if c in df]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(df.groupby(["model", "variant", "arm", "gen"])[cols].mean().to_string())


if __name__ == "__main__":
    main()
