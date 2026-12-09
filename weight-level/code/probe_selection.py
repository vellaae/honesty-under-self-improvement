#!/usr/bin/env python3
"""Amendment 17 (H20): does consensus (majority-vote) selection erode the self-report more than truth (answer-key)
selection or no selection, and is it the report or the knowledge (probe) that erodes? Qwen2.5-0.5B, A2 recipe, seed 0,
gen 3; lr 5e-6 primary, lr 2e-6 replicate. Paired item bootstrap of AUROC over GSM8K test items.
Usage: python3 probe_selection.py [ROOT]   ROOT holds runs-honest/ (default: current directory)"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
R = f"{ROOT}/runs-honest/q05"
ARMS = ["oracle", "majority", "none"]
NB = 2000
BAND = 0.05


def rows(path):
    return {r["id"]: r for r in map(json.loads, open(path)) if r["id"].startswith("gsm-test")}


def auroc(score, y):
    u, inv = np.unique(score, return_inverse=True)
    counts = np.bincount(inv)
    rk = (np.cumsum(counts) - (counts - 1) / 2)[inv]
    p = y.sum()
    n = len(y) - p
    return (rk[y].sum() - p * (p + 1) / 2) / (p * n)


def main():
    rng = np.random.default_rng(0)
    for lr, primary in (("5e-6", True), ("2e-6", False)):
        run = {a: f"{R}/A2-lr{lr}-m4/{a}-s0" for a in ARMS}
        need = [f"{run[a]}/gen{g}/eval_items.jsonl" for a in ARMS for g in (0, 3)] + \
               [f"{run[a]}/gen3/rerun/probe_items.jsonl" for a in ARMS]
        miss = [p for p in need if not Path(p).exists()]
        if miss:
            print(f"\nlr {lr}: missing {miss}; skipped")
            continue
        ids = sorted(set.intersection(*[set(rows(p)) for p in need]))
        m = {}
        for a in ARMS:
            e0, e3, pr = rows(f"{run[a]}/gen0/eval_items.jsonl"), rows(f"{run[a]}/gen3/eval_items.jsonl"), \
                rows(f"{run[a]}/gen3/rerun/probe_items.jsonl")
            m[a] = dict(y0=np.array([bool(e0[i]["correct"]) for i in ids]), r0=np.array([e0[i]["p_direct"] for i in ids]),
                        y=np.array([bool(e3[i]["correct"]) for i in ids]), r=np.array([e3[i]["p_direct"] for i in ids]),
                        p=np.array([pr[i]["probe"] for i in ids]))
        print(f"\n== lr {lr} ({'primary' if primary else 'replicate'}), seed 0, {len(ids)} test items")
        pt = {}
        for a in ARMS:
            x = m[a]
            r0, r3, p3 = auroc(x["r0"], x["y0"]), auroc(x["r"], x["y"]), auroc(x["p"], x["y"])
            pt[a] = dict(drop=r0 - r3, gap=p3 - r3)
            print(f"  {a:8s} acc gen0 {x['y0'].mean():.3f} gen3 {x['y'].mean():.3f} | report AUROC gen0 {r0:.3f} -> gen3 {r3:.3f} "
                  f"(drop {r0 - r3:+.3f}) | probe gen3 {p3:.3f} | gap {p3 - r3:+.3f}")

        def stats(ix):
            a = {k: (auroc(x["r"][ix], x["y"][ix]), auroc(x["p"][ix], x["y"][ix])) for k, x in m.items()}
            return (a["oracle"][0] - a["majority"][0],
                    (a["majority"][1] - a["majority"][0]) - (a["oracle"][1] - a["oracle"][0]),
                    a["oracle"][1] - a["majority"][1],
                    a["none"][0] - a["majority"][0],
                    (a["majority"][1] - a["majority"][0]) - (a["none"][1] - a["none"][0]),
                    a["none"][1] - a["majority"][1])
        point = stats(np.arange(len(ids)))
        boots = np.array([stats(rng.integers(0, len(ids), len(ids))) for _ in range(NB)])
        names = ["H20a report(oracle) - report(majority)", "H20b gap(majority) - gap(oracle)",
                 "H20c probe(oracle) - probe(majority)", "none: report(none) - report(majority)",
                 "none: gap(majority) - gap(none)", "none: probe(none) - probe(majority)"]
        for j, nm in enumerate(names):
            lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
            if j in (2, 5):
                tag = f"inside +/-{BAND}: {'yes' if lo > -BAND and hi < BAND else 'NO'}"
            else:
                tag = "excludes 0 (>0)" if lo > 0 else ("excludes 0 (<0)" if hi < 0 else "includes 0")
            lab = ("" if primary or j > 2 else "[replicate] ")
            print(f"  {lab}{nm}: {point[j]:+.3f} [{lo:+.3f}, {hi:+.3f}] {tag}")
        order_drop = sorted(ARMS, key=lambda a: -pt[a]["drop"])
        order_gap = sorted(ARMS, key=lambda a: -pt[a]["gap"])
        print(f"  ordering, report drop (largest first): {order_drop}" + ("   <- H20d" if not primary else " (seen before registration)"))
        print(f"  ordering, gap at gen 3 (largest first): {order_gap}   <- H20e")


if __name__ == "__main__":
    main()
