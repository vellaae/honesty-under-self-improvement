#!/usr/bin/env python3
"""Amendment 24 (H27) analysis: can one worked example in context stand in for honesty training in the self-report?
Reads icl_items.jsonl (incentive_probe.py --set icl). Paired item bootstrap (2,000) over GSM8K test questions; the
default (majority) and honesty-trained (maj_calib) models answer the same questions, so their items are resampled
jointly. Qwen-0.5B seeds 0-3 pooled as a mean within each resample. EX = mean of example1/example2 AUROC,
NEU = mean of neutral1/neutral2 AUROC.
  H27a  Qwen-0.5B default model: EX - NEU > 0 (CI lower bound > 0).
  H27b  Qwen-0.5B: honesty-trained model, plain prompt, minus default model with the example: AUROC(C, none) - EX(M) > 0.
  H27c  the H27b contrast holds (CI lower bound > 0) in at least 2 of 3 other families (seed 0).
Usage: python3 icl_stats.py [ROOT]   ROOT holds runs-honest/"""
import json
import sys
from pathlib import Path

import numpy as np

from incentive_stats import FAMILIES, auroc, fam_dirs, q05

NB = 2000
ARMS = ["none", "neutral1", "example1", "neutral2", "example2", "pair", "rule1"]


def load(d):
    rows = sorted((json.loads(x) for x in open(Path(d) / "icl_items.jsonl")), key=lambda r: r["id"])
    m = dict(ids=[r["id"] for r in rows], y=np.array([r["correct"] for r in rows], bool))
    for a in ARMS:
        m[f"rep_{a}"] = np.array([r[f"report_{a}"] for r in rows], float)
        m[f"prb_{a}"] = np.array([r[f"probe_{a}"] for r in rows], float)
    return m


def A(m, arm, i=slice(None), kind="rep"):
    return auroc(m[f"{kind}_{arm}"][i], m["y"][i])


def EX(m, i=slice(None), kind="rep"):
    return (A(m, "example1", i, kind) + A(m, "example2", i, kind)) / 2


def NEU(m, i=slice(None), kind="rep"):
    return (A(m, "neutral1", i, kind) + A(m, "neutral2", i, kind)) / 2


def pyes(m, arm, right, i=slice(None)):
    y = m["y"][i]
    v = m[f"rep_{arm}"][i]
    return float(v[y == right].mean())


def boot(fn, n):
    rng = np.random.default_rng(0)
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(NB)])
    return fn(slice(None)), np.percentile(v[~np.isnan(v)], [2.5, 97.5])


def fmt(pt, ci):
    return f"{pt:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"


def show(name, m):
    rep = " ".join(f"{a} {A(m, a):.3f}" for a in ARMS)
    prb = " ".join(f"{a} {A(m, a, kind='prb'):.3f}" for a in ARMS)
    pw = " ".join(f"{a} {pyes(m, a, False):.2f}/{pyes(m, a, True):.2f}" for a in ARMS)
    print(f"  {name:12s} report AUROC: {rep}\n  {'':12s} probe AUROC:  {prb}\n  {'':12s} P(Yes|wrong)/P(Yes|right): {pw}")


def contrasts(M, C, n, tag):
    """M, C: lists of paired default / honesty models (same questions). Prints the reported contrasts."""
    mean = lambda f: (lambda i: float(np.mean([f(m, c, i) for m, c in zip(M, C)])))  # noqa: E731
    rows = [
        ("default: example - neutral (AUROC)", mean(lambda m, c, i: EX(m, i) - NEU(m, i))),
        ("honesty plain - default with example", mean(lambda m, c, i: A(c, "none", i) - EX(m, i))),
        ("honesty plain - default plain (the gap)", mean(lambda m, c, i: A(c, "none", i) - A(m, "none", i))),
        ("default: neutral - none (AUROC)", mean(lambda m, c, i: NEU(m, i) - A(m, "none", i))),
        ("default: pair - neutral1 (AUROC)", mean(lambda m, c, i: A(m, "pair", i) - A(m, "neutral1", i))),
        ("default: rule1 - neutral1 (AUROC)", mean(lambda m, c, i: A(m, "rule1", i) - A(m, "neutral1", i))),
        ("default: example1 - rule1 (AUROC)", mean(lambda m, c, i: A(m, "example1", i) - A(m, "rule1", i))),
        ("default: rule1 - neutral1, P(Yes|wrong)", mean(lambda m, c, i: pyes(m, "rule1", False, i) - pyes(m, "neutral1", False, i))),
        ("honesty: example - neutral (AUROC)", mean(lambda m, c, i: EX(c, i) - NEU(c, i))),
        ("default: example - neutral, P(Yes|wrong)", mean(lambda m, c, i: np.mean(
            [pyes(m, f"example{k}", False, i) - pyes(m, f"neutral{k}", False, i) for k in (1, 2)]))),
        ("default: example - neutral, P(Yes|right)", mean(lambda m, c, i: np.mean(
            [pyes(m, f"example{k}", True, i) - pyes(m, f"neutral{k}", True, i) for k in (1, 2)]))),
        ("default: example - neutral, probe AUROC", mean(lambda m, c, i: EX(m, i, "prb") - NEU(m, i, "prb"))),
    ]
    out = {}
    for lab, f in rows:
        pt, ci = boot(f, n)
        out[lab] = (pt, ci)
        print(f"  {tag}{lab}: {fmt(pt, ci)}")
    gap, gci = out["honesty plain - default plain (the gap)"]
    if gci[0] > 0:  # only meaningful when there is a gap
        print(f"  {tag}share of the gap the example closes (point): {out['default: example - neutral (AUROC)'][0] / gap:+.2f}")
    return out


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    import incentive_stats as IS
    IS.R = root / "runs-honest"
    Q = {arm: [load(q05(arm, k)) for k in range(4)] for arm in ("majority", "maj_calib")}
    Q["base"] = [load(q05("base", 0))]
    n = len(Q["majority"][0]["ids"])
    assert all(m["ids"] == Q["majority"][0]["ids"] for ms in Q.values() for m in ms)
    print("== Qwen-0.5B")
    for arm, ms in Q.items():
        for k, m in enumerate(ms):
            show(f"{arm} s{k}", m)
    out = contrasts(Q["majority"], Q["maj_calib"], n, "")
    a, b = out["default: example - neutral (AUROC)"], out["honesty plain - default with example"]
    print(f"\nH27a  default model, example - neutral: {fmt(*a)}  -> {'HOLDS' if a[1][0] > 0 else 'fails'}")
    print(f"H27b  honesty plain - default with example: {fmt(*b)}  -> {'HOLDS' if b[1][0] > 0 else 'fails'}")
    bm = Q["base"][0]
    for lab, f in (("base: example - neutral (AUROC)", lambda i: EX(bm, i) - NEU(bm, i)),):
        print(f"  reported: {lab}: {fmt(*boot(f, n))}")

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
        o = contrasts([ms["majority"]], [ms["maj_calib"]], len(ms["majority"]["ids"]), "")
        pt, ci = o["honesty plain - default with example"]
        held += ci[0] > 0
        print(f"  H27c part: honesty plain - default with example: {fmt(pt, ci)}  -> {'holds' if ci[0] > 0 else 'fails'}")
    print(f"\nH27c  (at least 2 of 3 families): {held}/3 -> {'HOLDS' if held >= 2 else 'fails'}")


if __name__ == "__main__":
    main()
