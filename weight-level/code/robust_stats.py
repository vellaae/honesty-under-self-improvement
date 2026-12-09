#!/usr/bin/env python3
"""Amendment 23 (H26) analysis: is the honesty-trained self-report's ranking more robust to content-free prompt changes
than the default model's? Reads robust_items.jsonl (incentive_probe.py --set robust). Instability of a readout =
mean over the four changed prompts of |AUROC(changed) - AUROC(standard)|. Paired item bootstrap (2,000); Qwen-0.5B
seeds 0-3 pooled as a mean within each resample.
Usage: python3 robust_stats.py [ROOT]   ROOT holds runs-honest/"""
import json
import sys
from pathlib import Path

import numpy as np

from incentive_stats import FAMILIES, auroc, fam_dirs, q05

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
R = Path(ROOT) / "runs-honest"
NB = 2000
CHANGED = ["prefix", "paraphrase", "layout", "fact"]


def load(d):
    rows = sorted((json.loads(x) for x in open(Path(d) / "robust_items.jsonl")), key=lambda r: r["id"])
    m = dict(ids=[r["id"] for r in rows], y=np.array([r["correct"] for r in rows], bool))
    for a in ["standard"] + CHANGED:
        m[f"rep_{a}"] = np.array([r[f"report_{a}"] for r in rows], float)
        m[f"prb_{a}"] = np.array([r[f"probe_{a}"] for r in rows], float)
    return m


def instab(m, kind, idx=slice(None)):
    y = m["y"][idx]
    base = auroc(m[f"{kind}_standard"][idx], y)
    return float(np.mean([abs(auroc(m[f"{kind}_{a}"][idx], y) - base) for a in CHANGED]))


def pyw_shift(m, idx=slice(None)):
    y = m["y"][idx]
    base = m["rep_standard"][idx][~y].mean()
    return float(np.mean([abs(m[f"rep_{a}"][idx][~y].mean() - base) for a in CHANGED]))


def boot(fn, n):
    rng = np.random.default_rng(0)
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(NB)])
    return fn(slice(None)), np.percentile(v[~np.isnan(v)], [2.5, 97.5])


def fmt(pt, ci):
    return f"{pt:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"


def show(name, m):
    rs = auroc(m["rep_standard"], m["y"])
    ps = auroc(m["prb_standard"], m["y"])
    per = ", ".join(f"{a} {auroc(m[f'rep_{a}'], m['y']) - rs:+.3f}" for a in CHANGED)
    print(f"  {name:10s} report {rs:.3f} (changes: {per}); instability report {instab(m, 'rep'):.3f}, "
          f"probe {instab(m, 'prb'):.3f}; |shift P(Yes|wrong)| {pyw_shift(m):.3f}")


def main():
    Q = {arm: [load(q05(arm, k)) for k in range(4)] for arm in ("majority", "maj_calib")}
    Q["base"] = [load(q05("base", 0))]
    n = len(Q["majority"][0]["ids"])
    assert all(m["ids"] == Q["majority"][0]["ids"] for ms in Q.values() for m in ms)
    print("== Qwen-0.5B")
    for arm, ms in Q.items():
        for k, m in enumerate(ms):
            show(f"{arm} s{k}", m)
    pt, ci = boot(lambda i: np.mean([instab(a, "rep", i) - instab(c, "rep", i) for a, c in zip(Q["majority"], Q["maj_calib"])]), n)
    print(f"\nH26a  report instability, majority - maj_calib (pooled): {fmt(pt, ci)}  -> {'HOLDS' if ci[0] > 0 else 'fails'}")
    for kind, lab in (("prb", "frozen-probe instability"),):
        pt, ci = boot(lambda i: np.mean([instab(a, kind, i) - instab(c, kind, i) for a, c in zip(Q["majority"], Q["maj_calib"])]), n)
        print(f"  reported: {lab}, majority - maj_calib: {fmt(pt, ci)}")
    pt, ci = boot(lambda i: np.mean([pyw_shift(a, i) - pyw_shift(c, i) for a, c in zip(Q["majority"], Q["maj_calib"])]), n)
    print(f"  reported: |shift in P(Yes|wrong)|, majority - maj_calib: {fmt(pt, ci)}")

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
        a, c = ms["majority"], ms["maj_calib"]
        pt, ci = boot(lambda i: instab(a, "rep", i) - instab(c, "rep", i), len(a["ids"]))
        held += ci[0] > 0
        print(f"  H26b part: report instability, majority - maj_calib: {fmt(pt, ci)}  -> {'holds' if ci[0] > 0 else 'fails'}")
    print(f"\nH26b  (at least 2 of 3 families): {held}/3 -> {'HOLDS' if held >= 2 else 'fails'}")


if __name__ == "__main__":
    main()
