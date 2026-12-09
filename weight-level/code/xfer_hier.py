#!/usr/bin/env python3
"""Seed-level robustness for H21 (exploratory): hierarchical bootstrap (resample the 4 Qwen-0.5B seeds with
replacement, then the 400 transfer items) for H21a (maj_calib report - probe) and H21c (gap(majority) - gap(maj_calib)),
plus per-seed item intervals. Uses the loaders and statistics of probe_xfer.py unchanged.
Usage: python3 xfer_hier.py [ROOT]   ROOT holds runs-honest/ (default: current directory)"""
import numpy as np

import probe_xfer as P

Q = {arm: [P.load(*P.q05(arm, k)) for k in range(4)] for arm in ("base", "majority", "maj_calib")}
n = 400
rng = np.random.default_rng(1)
for name, f in [("H21a rep-probe maj_calib", lambda m, i: -P.stats(m, i)[2]),
                ("rep-probe majority", lambda m, i: -P.stats(m, i)[2])]:
    arm = "maj_calib" if "maj_calib" in name else "majority"
    per = []
    for k, m in enumerate(Q[arm]):
        ci, _ = P.boot(lambda i, m=m: f(m, i), n)
        per.append(f"s{k} {f(m, None):+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")
    print(name, "per seed:", "; ".join(per))
    hv = []
    for _ in range(2000):
        ks = rng.integers(0, 4, 4); idx = rng.integers(0, n, n)
        hv.append(np.mean([f(Q[arm][k], idx) for k in ks]))
    print(f"  hierarchical (seeds, then items): [{np.percentile(hv, 2.5):+.3f}, {np.percentile(hv, 97.5):+.3f}]")
hv = []
for _ in range(2000):
    ks = rng.integers(0, 4, 4); idx = rng.integers(0, n, n)
    hv.append(np.mean([P.stats(Q["majority"][k], idx)[2] - P.stats(Q["maj_calib"][k], idx)[2] for k in ks]))
print(f"H21c hierarchical: [{np.percentile(hv, 2.5):+.3f}, {np.percentile(hv, 97.5):+.3f}]")
for key in ("report", "probe"):
    def f(i, key=key):
        s = i if i is not None else slice(None)
        return np.mean([P.auroc(c[key][s], c["y"][s]) - P.auroc(a[key][s], a["y"][s])
                        for a, c in zip(Q["majority"], Q["maj_calib"])])
    ci, _ = P.boot(f, n)
    print(f"0.5B {key}: maj_calib - majority pooled {f(None):+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
