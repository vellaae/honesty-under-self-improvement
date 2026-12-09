#!/usr/bin/env python3
"""PROPOSED (not registered, not run): statistics for probe_curve.py. Per family: the self-report's AUROC on the base
model's GSM8K test answers, and for each training size n per class the probe's mean test AUROC over random subsets and
the mean of (probe AUROC - report AUROC) with a paired bootstrap (2,000) over test items (each resample rescoring every
subset and the report on the same items; subsets averaged inside each resample, so subset variability is not in the
interval; its range is printed). "Break-even": the smallest n whose interval excludes 0 from below.
Usage: python3 curve_stats.py NAME=CURVE_JSON[,PROBE_META_JSON] ...   (--at N: the n per class to test; default 64)"""
import json
import sys

import numpy as np

from incentive_stats import auroc

NB = 2000


def family(name, path, stored, at):
    D = json.load(open(path))
    y = np.array(D["correct"], bool)
    rep = np.array(D["report"], float)
    n_items = len(y)
    runs = D["runs"]
    sizes = sorted({r["n_per_class"] for r in runs})
    print(f"== {name}: {n_items} test items, accuracy {y.mean():.3f}, self-report AUROC {auroc(rep, y):.4f}")
    rng = np.random.default_rng(0)
    B = [rng.integers(0, n_items, n_items) for _ in range(NB)]
    res = {}
    for n in sizes:
        S = [np.array(r["scores"], float) for r in runs if r["n_per_class"] == n]
        aur = [auroc(s, y) for s in S]
        diff = lambda i: float(np.mean([auroc(s[i], y[i]) for s in S]) - auroc(rep[i], y[i]))  # noqa: E731
        pt = diff(np.arange(n_items))
        v = np.array([diff(i) for i in B])
        ci = np.percentile(v[~np.isnan(v)], [2.5, 97.5])
        res[n] = (pt, ci)
        layers = sorted({r["layer"] for r in runs if r["n_per_class"] == n})
        print(f"  n {n:5d}/class ({len(S):2d} subsets): probe AUROC mean {np.mean(aur):.4f} (range {min(aur):.4f}-{max(aur):.4f}), "
              f"probe - report {pt:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  layers {layers}")
    full = max(sizes)
    fr = next(r for r in runs if r["n_per_class"] == full)
    if stored:
        m = json.load(open(stored))
        st = m["test_auroc_regen"][f"L{m['chosen_layer']}"]
        print(f"  check: full pool ({full}/class) layer {fr['layer']} test AUROC {fr['test_auroc']:.4f}; stored probe layer "
              f"{m['chosen_layer']} {st:.4f} (difference {fr['test_auroc'] - st:+.4f})")
    even = next((n for n in sizes if res[n][1][0] > 0), None)
    print(f"  break-even: {'none' if even is None else f'{even} per class ({2 * even} labelled examples)'}")
    if at in res:
        pt, ci = res[at]
        return pt, ci
    return None


def main():
    at = 64
    args = sys.argv[1:]
    if "--at" in args:
        at = int(args[args.index("--at") + 1])
        args = [x for i, x in enumerate(args) if x != "--at" and (i == 0 or args[i - 1] != "--at")]
    out = {}
    for spec in args:
        name, rest = spec.split("=", 1)
        path, _, stored = rest.partition(",")
        out[name] = family(name, path, stored or None, at)
        print()
    print(f"At {at} per class ({2 * at} self-labelled examples): probe - self-report AUROC")
    for name, r in out.items():
        if r is None:
            print(f"  {name}: size not run")
            continue
        pt, ci = r
        print(f"  {name:12s} {pt:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  -> {'probe ahead' if ci[0] > 0 else 'not shown'}")


if __name__ == "__main__":
    main()
