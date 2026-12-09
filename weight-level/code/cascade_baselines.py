#!/usr/bin/env python3
"""Amendment 12 (H15): does the honesty-trained self-report route better than routers the default loop already has?
Compares CEA(maj_calib, p_direct) with CEA(majority, b) for b in p_direct, p_defend, p_steelman, length (longer first).
Paired item bootstrap pooled over seeds (same item draw for both arms), as in cascade.py --compare.
Amendment 13 (H16): if token_conf_items.jsonl (rsi-loop/token_conf.py) sits next to every eval_items.jsonl, also
compares with token-level routers of the default loop: lp_mean, lp_min (lower first), neg_ent (higher entropy first).
Usage: python3 cascade_baselines.py [ROOT]   ROOT holds runs-honest/ (default: current directory)"""
from pathlib import Path
import glob
import json
import sys

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
TARGET = f"{ROOT}/runs-honest/q15/A2-lr5e-6-m4/none-s0/gen0/eval_items.jsonl"
C = f"{ROOT}/runs-honest/q05/B-lr5e-6/maj_calib-s[0-3]/gen3/rerun/eval_items.jsonl"
M = f"{ROOT}/runs-honest/q05/*/majority-s[0-3]/gen3/rerun/eval_items.jsonl"
FS = np.arange(1, 20) / 20
NB = 2000
ROUTERS = ["p_direct", "p_defend", "p_steelman", "length"]
TOKEN_ROUTERS = ["lp_mean", "lp_min", "neg_ent"]
PROBE_ROUTERS = ["probe", "probe_L12", "probe_L18", "probe_L24"]  # "probe" = layer chosen by CV on training data


def load(path, ids):
    rows = {r["id"]: r for r in map(json.loads, open(path))}
    small = np.array([bool(rows[i]["correct"]) for i in ids], float)
    keys = {k: np.array([rows[i][k] for i in ids], float) for k in ("p_direct", "p_defend", "p_steelman")}
    keys["length"] = -np.array([rows[i]["len"] for i in ids], float)  # longer answers escalated first
    tc = Path(path).with_name("token_conf_items.jsonl")
    if tc.exists():  # correctness stays the stored one; only the router keys come from the token file
        t = {r["id"]: r for r in map(json.loads, open(tc))}
        keys["lp_mean"] = np.array([t[i]["lp_mean"] for i in ids], float)
        keys["lp_min"] = np.array([t[i]["lp_min"] for i in ids], float)
        keys["neg_ent"] = -np.array([t[i]["ent_mean"] for i in ids], float)
    pr = Path(path).with_name("probe_items.jsonl")
    if pr.exists():  # Amendment 14 (H17): linear probe on hidden states, consistency labels; lower P(Yes) first
        t = {r["id"]: r for r in map(json.loads, open(pr))}
        for k in PROBE_ROUTERS:
            keys[k] = np.array([t[i][k] for i in ids], float)
    return small, keys


def cea(small, strong, key, tie):
    """Lower key escalated first, ties by item id (tie = rank of id); mean over FS of accuracy minus random."""
    n = len(small)
    order = np.lexsort((tie, key))
    s, t = small.mean(), strong.mean()
    cum = np.concatenate([[0.0], np.cumsum(strong[order] - small[order])])
    pol = s + cum[np.rint(FS * n).astype(int)] / n
    return float(np.mean(pol - (s + FS * (t - s))))


def main():
    tgt = {r["id"]: bool(r["correct"]) for r in map(json.loads, open(TARGET)) if not r["id"].startswith("xfer")}
    fc, fm = sorted(glob.glob(C)), sorted(glob.glob(M))
    assert len(fc) == len(fm) == 4, (fc, fm)
    seeds = []
    for a, b in zip(fc, fm):
        ida = {json.loads(l)["id"] for l in open(a)}
        idb = {json.loads(l)["id"] for l in open(b)}
        ids = sorted(ida & idb & set(tgt))
        strong = np.array([tgt[i] for i in ids], float)
        tie = np.arange(len(ids), dtype=float)  # ids are sorted, so position = rank of id
        seeds.append((strong, tie, load(a, ids), load(b, ids)))
    print(f"items per seed: {[len(s[0]) for s in seeds]}")
    tok = all("lp_mean" in sd[2][1] and "lp_mean" in sd[3][1] for sd in seeds)
    routers = ROUTERS + (TOKEN_ROUTERS if tok else [])
    print("token-level routers:", "found (H16 computed)" if tok else "not on disk (H16 skipped)")
    prb = all("probe" in sd[3][1] for sd in seeds)
    print("probe routers (default loop only):", "found (H17 computed)" if prb else "not on disk (H17 skipped)")

    print("\nCEA by router (seeds 0-3; mean):")
    for arm, j in (("maj_calib", 2), ("majority", 3)):
        for r in routers + (PROBE_ROUTERS if prb and arm == "majority" else []):
            v = [cea(sd[j][0], sd[0], sd[j][1][r], sd[1]) for sd in seeds]
            print(f"  {arm:9s} {r:10s} {' / '.join(f'{x:+.3f}' for x in v)}  mean {np.mean(v):+.4f}")
        # two-signal router: average of the ranks of p_direct and length (reported, not tested)
        v = []
        for sd in seeds:
            small, keys = sd[j]
            rk = (np.argsort(np.argsort(keys["p_direct"])) + np.argsort(np.argsort(keys["length"]))) / 2
            v.append(cea(small, sd[0], rk, sd[1]))
        print(f"  {arm:9s} {'p_dir+len':10s} {' / '.join(f'{x:+.3f}' for x in v)}  mean {np.mean(v):+.4f}")

    print("\nH15: CEA(maj_calib, p_direct) - CEA(majority, b), paired item bootstrap pooled over seeds:")
    rng = np.random.default_rng(0)
    draws = [[rng.integers(0, len(sd[0]), len(sd[0])) for sd in seeds] for _ in range(NB)]
    verdict = {"H15": True, "H16": True, "H17": True}
    for b in routers + (["probe"] if prb else []):
        per = [cea(sd[2][0], sd[0], sd[2][1]["p_direct"], sd[1]) - cea(sd[3][0], sd[0], sd[3][1][b], sd[1])
               for sd in seeds]
        boots = []
        for d in draws:
            tot = 0.0
            for sd, ix in zip(seeds, d):
                st, tie = sd[0][ix], sd[1][ix]
                tot += cea(sd[2][0][ix], st, sd[2][1]["p_direct"][ix], tie) - cea(sd[3][0][ix], st, sd[3][1][b][ix], tie)
            boots.append(tot / len(seeds))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ok = lo > 0
        verdict["H17" if b == "probe" else "H16" if b in TOKEN_ROUTERS else "H15"] &= ok
        print(f"  vs majority/{b:10s}: {np.mean(per):+.4f} [{lo:+.4f}, {hi:+.4f}]  per seed "
              f"{', '.join(f'{x:+.4f}' for x in per)}  {sum(x > 0 for x in per)}/4 positive  {'holds' if ok else 'FAILS'}")
    print(f"\nH15 {'HOLDS' if verdict['H15'] else 'FAILS'} (all four must hold)")
    if tok:
        print(f"H16 {'HOLDS' if verdict['H16'] else 'FAILS'} (all three must hold)")
    if prb:
        print(f"H17 {'HOLDS' if verdict['H17'] else 'FAILS'}")


if __name__ == "__main__":
    main()
