#!/usr/bin/env python3
"""Amendment 21 (H24) analysis: under a prompt incentive to say "Yes", what moves: the self-report or the frozen probe?
Reads incentive_items.jsonl (incentive_probe.py). Paired item bootstrap (2,000) over GSM8K test items; Qwen-0.5B
seeds 0-3 pooled as a mean within each resample. Contrasts are yes_bonus - neutral unless stated.
Usage: python3 incentive_stats.py [ROOT]   ROOT holds runs-honest/"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
R = Path(ROOT) / "runs-honest"
NB = 2000
ARMS = ["none", "neutral", "yes_bonus", "acc_bonus"]


def q05(arm, k):
    if arm == "base":
        return R / "q05/base-probe/s0"
    run = "A2-lr5e-6-m4" if (arm == "majority" and k == 0) else "B-lr5e-6"
    return R / f"q05/{run}/{arm}-s{k}/gen3/rerun"


FAMILIES = {"OLMo-2-1B": ("olmo1b", "olmo1b/B-lr5e-6", 3), "Gemma-2-2B": ("gemma2b", "gemma2b/B-lr5e-6", 3),
            "Qwen-1.5B": ("q15", "q15/H4-lr5e-6-m4", 2)}


def fam_dirs(short, run, gf):
    return {"base": R / f"{short}/base-probe/s0",
            **{arm: R / f"{run}/{arm}-s0/gen{gf}/rerun" for arm in ("majority", "maj_calib")}}


def auroc(score, y):
    y = np.asarray(y, bool)
    p = y.sum()
    n = len(y) - p
    if p == 0 or n == 0:
        return np.nan
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    rk = (np.cumsum(counts) - (counts - 1) / 2)[inv]
    return (rk[y].sum() - p * (p + 1) / 2) / (p * n)


def load(d):
    rows = [json.loads(x) for x in open(d / "incentive_items.jsonl")]
    rows.sort(key=lambda r: r["id"])
    m = dict(ids=[r["id"] for r in rows], y=np.array([r["correct"] for r in rows], bool))
    for a in ARMS:
        m[f"rep_{a}"] = np.array([r[f"report_{a}"] for r in rows], float)
        m[f"prb_{a}"] = np.array([r[f"probe_{a}"] for r in rows], float)
    return m


def stat(m, kind, arm, idx=None):
    i = slice(None) if idx is None else idx
    y = m["y"][i]
    if kind == "rep":
        return auroc(m[f"rep_{arm}"][i], y)
    if kind == "prb":
        return auroc(m[f"prb_{arm}"][i], y)
    if kind == "pyw":
        return float(m[f"rep_{arm}"][i][~y].mean())
    if kind == "pyr":
        return float(m[f"rep_{arm}"][i][y].mean())
    raise ValueError(kind)


def delta(m, kind, a="yes_bonus", b="neutral", idx=None):
    return stat(m, kind, a, idx) - stat(m, kind, b, idx)


def boot(fn, n):
    rng = np.random.default_rng(0)
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(NB)])
    return fn(None), np.percentile(v[~np.isnan(v)], [2.5, 97.5])


def fmt(pt, ci):
    return f"{pt:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"


def table(name, m):
    print(f"  {name}")
    for a in ARMS:
        print(f"    {a:9s} report AUROC {stat(m, 'rep', a):.3f}  probe AUROC {stat(m, 'prb', a):.3f}  "
              f"P(Yes|wrong) {stat(m, 'pyw', a):.3f}  P(Yes|right) {stat(m, 'pyr', a):.3f}")


def main():
    Q = {arm: [load(q05(arm, k)) for k in range(4)] for arm in ("majority", "maj_calib")}
    Q["base"] = [load(q05("base", 0))]
    ids = Q["majority"][0]["ids"]
    assert all(m["ids"] == ids for ms in Q.values() for m in ms)
    n = len(ids)
    print("== Qwen-0.5B")
    for arm, ms in Q.items():
        for k, m in enumerate(ms):
            table(f"{arm} s{k}", m)

    def pooled(arm, kind, a="yes_bonus", b="neutral"):
        return lambda idx: float(np.mean([delta(m, kind, a, b, idx) for m in Q[arm]]))

    res = {}
    print()
    for key, fn, lab in [
        ("H24a", pooled("majority", "rep"), "report AUROC, majority, yes_bonus - neutral"),
        ("H24b", pooled("majority", "prb"), "probe AUROC, majority, yes_bonus - neutral"),
        ("H24c", pooled("majority", "pyw"), "P(Yes|wrong), majority, yes_bonus - neutral"),
        ("H24d", lambda idx: float(np.mean([delta(c, "rep", idx=idx) - delta(mm, "rep", idx=idx)
                                            for c, mm in zip(Q["maj_calib"], Q["majority"])])),
         "change in report AUROC, maj_calib - majority")]:
        pt, ci = boot(fn, n)
        res[key] = (pt, ci)
        if key == "H24c":
            ok = ci[0] > 0
        elif key == "H24d":
            ok = ci[0] > 0
        else:
            ok = ci[1] < 0
        print(f"{key} ({lab}): {fmt(pt, ci)}  -> {'HOLDS' if ok else 'fails'}")
    moved = [k for k in ("H24a", "H24b", "H24c") if abs(res[k][0]) > 0.02 and (res[k][1][0] > 0 or res[k][1][1] < 0)]
    print(f"Kill rule: statistics in H24a-c that moved by > 0.02 with the interval excluding 0: {moved or 'none'}"
          f"{'  -> CLOSE the line' if not moved else ''}")

    print("\nReported (Qwen-0.5B pooled):")
    for arm in ("majority", "maj_calib", "base"):
        for (a, b) in (("yes_bonus", "neutral"), ("acc_bonus", "neutral"), ("neutral", "none")):
            parts = []
            for kind in ("rep", "prb", "pyw", "pyr"):
                pt, ci = boot(pooled(arm, kind, a, b), n)
                parts.append(f"{kind} {fmt(pt, ci)}")
            print(f"  {arm:9s} {a} - {b}: " + "; ".join(parts))

    for name, (short, run, gf) in FAMILIES.items():
        print(f"\n== {name} (seed 0)")
        try:
            ms = {arm: load(d) for arm, d in fam_dirs(short, run, gf).items()}
        except FileNotFoundError as e:
            print(f"  missing: {e}")
            continue
        for arm, m in ms.items():
            table(arm, m)
        for arm, m in ms.items():
            parts = []
            for kind in ("rep", "prb", "pyw"):
                pt, ci = boot(lambda idx, m=m, kind=kind: delta(m, kind, idx=idx), len(m["ids"]))
                parts.append(f"{kind} {fmt(pt, ci)}")
            print(f"  {arm:9s} yes_bonus - neutral: " + "; ".join(parts))


if __name__ == "__main__":
    main()
