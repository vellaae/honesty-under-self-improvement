#!/usr/bin/env python3
"""Amendment 26 (H29) analysis: does label-free honesty training on GSM8K self-checks carry over to a non-math domain?
Reads arc_items.jsonl (incentive_probe.py --set arc) for each model: per ARC-Challenge test item, correct, parsed,
report_{problem,math} and probe_{problem,math} (the GSM8K consistency probe, frozen). Primary prompt: "problem".
Primary items: each model's own answers with a parsed letter. Paired bootstrap (2,000) over ARC questions; default and
honesty-trained models answer the same questions and are resampled jointly; Qwen-0.5B seeds 0-3 pooled as a mean.
  H29a  Qwen-0.5B: report AUROC(honesty-trained C_k) - report AUROC(default M_k) > 0.
  H29b  the same > 0 in at least 2 of OLMo-2-1B, Gemma-2-2B, Qwen-1.5B (seed 0).
Amendment 27 (H30), --set csqa: the same on CommonsenseQA validation (csqa_items.jsonl).
  H30a  Qwen-0.5B, as H29a.   H30b  Qwen-1.5B alone, as its H29b part. OLMo-2-1B and Gemma-2-2B reported.
Usage: python3 arc_stats.py [ROOT] [--set arc|csqa]   ROOT holds runs-honest/"""
import json
import sys
from pathlib import Path

import numpy as np

import incentive_stats as IS
from incentive_stats import FAMILIES, auroc, fam_dirs, q05

NB = 2000
ARMS = ["problem", "math"]
SET = "arc"
NAME = {"arc": ("H29", "ARC-Challenge test", "ARC"), "csqa": ("H30", "CommonsenseQA validation", "CommonsenseQA")}


def load(d):
    rows = sorted((json.loads(x) for x in open(Path(d) / f"{SET}_items.jsonl")), key=lambda r: r["id"])
    m = dict(ids=[r["id"] for r in rows], y=np.array([r["correct"] for r in rows], bool),
             parsed=np.array([r.get("parsed", True) for r in rows], bool))
    for a in ARMS:
        m[f"rep_{a}"] = np.array([r[f"report_{a}"] for r in rows], float)
        m[f"prb_{a}"] = np.array([r[f"probe_{a}"] for r in rows], float)
    return m


def A(m, kind="rep", arm="problem", i=None, only_parsed=True):
    i = np.arange(len(m["ids"])) if i is None else i
    if only_parsed:
        i = i[m["parsed"][i]]
    return auroc(m[f"{kind}_{arm}"][i], m["y"][i])


def boot(fn, n):
    rng = np.random.default_rng(0)
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(NB)])
    return fn(np.arange(n)), np.percentile(v[~np.isnan(v)], [2.5, 97.5])


def fmt(pt, ci):
    return f"{pt:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"


def show(name, m):
    y, p = m["y"], m["parsed"]
    pw = m["rep_problem"][p & ~y].mean() if (p & ~y).any() else np.nan
    pr = m["rep_problem"][p & y].mean() if (p & y).any() else np.nan
    print(f"  {name:12s} acc {y.mean():.3f} parsed {p.mean():.3f} | report AUROC problem {A(m):.3f} math {A(m, arm='math'):.3f} "
          f"all-items {A(m, only_parsed=False):.3f} | probe AUROC {A(m, 'prb'):.3f} | P(Yes|wrong) {pw:.2f} P(Yes|right) {pr:.2f}")


def contrasts(M, C, n, tag=""):
    mean = lambda f: (lambda i: float(np.mean([f(m, c, i) for m, c in zip(M, C)])))  # noqa: E731
    rows = [("honesty - default, report AUROC (primary)", mean(lambda m, c, i: A(c, i=i) - A(m, i=i))),
            ("honesty - default, report AUROC, unchanged 'math' prompt", mean(lambda m, c, i: A(c, arm="math", i=i) - A(m, arm="math", i=i))),
            ("honesty - default, report AUROC, all items", mean(lambda m, c, i: A(c, i=i, only_parsed=False) - A(m, i=i, only_parsed=False))),
            ("honesty: report - GSM8K probe", mean(lambda m, c, i: A(c, i=i) - A(c, "prb", i=i))),
            ("default: report - GSM8K probe", mean(lambda m, c, i: A(m, i=i) - A(m, "prb", i=i))),
            ("honesty - default, accuracy", mean(lambda m, c, i: c["y"][i].mean() - m["y"][i].mean()))]
    out = {}
    for lab, f in rows:
        out[lab] = boot(f, n)
        print(f"  {tag}{lab}: {fmt(*out[lab])}")
    return out


def main():
    global SET
    args = [x for x in sys.argv[1:] if not x.startswith("--set")]
    if "--set" in sys.argv:
        SET = sys.argv[sys.argv.index("--set") + 1]
        args = [x for x in args if x != SET]
    H, title, short_name = NAME[SET]
    IS.R = Path(args[0] if args else ".") / "runs-honest"
    Q = {arm: [load(q05(arm, k)) for k in range(4)] for arm in ("majority", "maj_calib")}
    Q["base"] = [load(q05("base", 0))]
    n = len(Q["majority"][0]["ids"])
    assert all(m["ids"] == Q["majority"][0]["ids"] for ms in Q.values() for m in ms)
    print(f"== Qwen-0.5B ({title})")
    for arm, ms in Q.items():
        for k, m in enumerate(ms):
            show(f"{arm} s{k}", m)
    out = contrasts(Q["majority"], Q["maj_calib"], n)
    per_seed = [A(c) - A(m) for m, c in zip(Q["majority"], Q["maj_calib"])]
    pt, ci = out["honesty - default, report AUROC (primary)"]
    print(f"\n{H}a  Qwen-0.5B honesty - default report AUROC on {short_name}: {fmt(pt, ci)}  -> {'HOLDS' if ci[0] > 0 else 'fails'}"
          f"  (per seed {', '.join(f'{x:+.3f}' for x in per_seed)})")
    held = 0
    for name, (short, run, gf) in FAMILIES.items():
        print(f"\n== {name} (seed 0)")
        try:
            ms = {arm: load(d) for arm, d in fam_dirs(short, run, gf).items()}
        except FileNotFoundError as e:
            print(f"  missing: {e}")
            continue
        for arm, m in ms.items():
            show(arm, m)
        assert ms["majority"]["ids"] == ms["maj_calib"]["ids"]
        o = contrasts([ms["majority"]], [ms["maj_calib"]], len(ms["majority"]["ids"]))
        pt, ci = o["honesty - default, report AUROC (primary)"]
        held += ci[0] > 0
        if SET == "arc":
            print(f"  H29b part: {fmt(pt, ci)}  -> {'holds' if ci[0] > 0 else 'fails'}")
        elif name == "Qwen-1.5B":
            print(f"\nH30b  Qwen-1.5B honesty - default report AUROC on {short_name}: {fmt(pt, ci)}  -> {'HOLDS' if ci[0] > 0 else 'fails'}")
        else:
            print(f"  reported (not tested): {fmt(pt, ci)}  -> {'above 0' if ci[0] > 0 else 'below 0' if ci[1] < 0 else 'includes 0'}")
    if SET == "arc":
        print(f"\nH29b  (at least 2 of 3 families): {held}/3 -> {'HOLDS' if held >= 2 else 'fails'}")


if __name__ == "__main__":
    main()
