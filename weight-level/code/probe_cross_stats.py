#!/usr/bin/env python3
"""Amendment 20 (H23) analysis: cross-model probe application on Qwen-0.5B (probe_cross.py output).
Paired item bootstrap (2,000) over the GSM8K test items, seeds 0-3 pooled as a mean within each resample.
Usage: python3 probe_cross_stats.py CROSS_JSON"""
import json
import sys

import numpy as np

NB = 2000
MARGIN = 0.05


def auroc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    p = y.sum()
    n = len(y) - p
    if p == 0 or n == 0:
        return np.nan
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    rk = (np.cumsum(counts) - (counts - 1) / 2)[inv]
    return (rk[y].sum() - p * (p + 1) / 2) / (p * n)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    d = json.load(open(sys.argv[1]))
    F, P = d["feats"], d["probes"]
    ids = F["base"]["ids"]
    assert all(F[f]["ids"] == ids for f in F), "feature sets must cover the same items in the same order"
    n = len(ids)
    y = {f: np.array(F[f]["correct"], bool) for f in F}
    S = {p: {f: np.array(v, float) for f, v in P[p].items()} for p in P}

    def A(p, f, idx=None):
        i = slice(None) if idx is None else idx
        return auroc(S[p][f][i], y[f][i])

    feats = ["base"] + [f"M{k}" for k in range(4)] + [f"C{k}" for k in range(4)]
    print("Refit checks:", json.dumps(d["checks"]))
    print("\nAUROC of probe (row) on model (column), GSM8K test:")
    print(f"{'':7s}" + "".join(f"{f:>7s}" for f in feats))
    for p in [f"base{k}" for k in range(4)] + feats[1:]:
        print(f"{p:7s}" + "".join(f"{A(p, f):7.3f}" for f in feats))
    print("\nSelf-report AUROC (HF read, same prompts):", {f: round(auroc(F[f]["report"], y[f]), 3) for f in feats})

    tests = {
        "H23a  probe M_k on C_k - probe C_k on C_k": lambda i: np.mean([A(f"M{k}", f"C{k}", i) - A(f"C{k}", f"C{k}", i) for k in range(4)]),
        "H23b  probe C_k on M_k - probe M_k on M_k": lambda i: np.mean([A(f"C{k}", f"M{k}", i) - A(f"M{k}", f"M{k}", i) for k in range(4)]),
        "H23c  base probe k on C_k - on M_k       ": lambda i: np.mean([A(f"base{k}", f"C{k}", i) - A(f"base{k}", f"M{k}", i) for k in range(4)]),
        "(rep) base probe k on M_k - on base       ": lambda i: np.mean([A(f"base{k}", f"M{k}", i) - A(f"base{k}", "base", i) for k in range(4)]),
        "(rep) base probe k on C_k - on base       ": lambda i: np.mean([A(f"base{k}", f"C{k}", i) - A(f"base{k}", "base", i) for k in range(4)]),
        "(rep) probe M_j on M_k - own, j != k      ": lambda i: np.mean([A(f"M{j}", f"M{k}", i) - A(f"M{k}", f"M{k}", i) for j in range(4) for k in range(4) if j != k]),
        "(rep) probe C_j on C_k - own, j != k      ": lambda i: np.mean([A(f"C{j}", f"C{k}", i) - A(f"C{k}", f"C{k}", i) for j in range(4) for k in range(4) if j != k]),
    }
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(NB)]
    print()
    for name, fn in tests.items():
        pt = fn(None)
        v = np.array([fn(b) for b in boots])
        lo, hi = np.percentile(v[~np.isnan(v)], [2.5, 97.5])
        verdict = ""
        if name.startswith("H23"):
            verdict = "HOLDS (inside ±0.05)" if (lo > -MARGIN and hi < MARGIN) else "FAILS"
        print(f"{name}: {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]  {verdict}")

    cos = d["cosine"]

    def mean_cos(pairs):
        return np.mean([cos[a][b] for a, b in pairs])
    print("\nCosine of probe directions (raw hidden-state units), means:")
    print(f"  M_k vs C_k (same seed):        {mean_cos([(f'M{k}', f'C{k}') for k in range(4)]):.3f}")
    print(f"  M_j vs M_k (j != k):           {mean_cos([(f'M{j}', f'M{k}') for j in range(4) for k in range(4) if j < k]):.3f}")
    print(f"  C_j vs C_k (j != k):           {mean_cos([(f'C{j}', f'C{k}') for j in range(4) for k in range(4) if j < k]):.3f}")
    print(f"  base_k vs M_k / base_k vs C_k: {mean_cos([(f'base{k}', f'M{k}') for k in range(4)]):.3f} / "
          f"{mean_cos([(f'base{k}', f'C{k}') for k in range(4)]):.3f}")
    print(f"  base_j vs base_k (j != k):     {mean_cos([(f'base{j}', f'base{k}') for j in range(4) for k in range(4) if j < k]):.3f}")
    print("\nSpearman(self-report, own probe) on own test answers (does what it says follow what it knows?):")
    for f in feats:
        own = f if f != "base" else "base0"
        print(f"  {f:5s} {spearman(F[f]['report'], S[own][f]):+.3f}")


if __name__ == "__main__":
    main()
