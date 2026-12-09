#!/usr/bin/env python3
"""Paired item bootstrap pooled over seeds: mean over seed pairs of (A - B), resampling GSM8K-test items with one
shared draw for every pair. Item noise only; with two seeds the seed-to-seed spread is shown, not modelled.
Also prints a hierarchical bootstrap (resample seed pairs with replacement, then items), which includes
seed-to-seed variance, and the seed-level mean +- standard error.
Usage: python pooled_stats.py LABEL A1 B1 [A2 B2 ...]   (eval_items.jsonl paths)"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from honest_stats import load, stats  # noqa: E402

B = 2000
label, paths = sys.argv[1], sys.argv[2:]
pairs = [(load(paths[i]), load(paths[i + 1])) for i in range(0, len(paths), 2)]
ids = sorted(set.intersection(*[set(a) & set(b) for a, b in pairs]))


def diff(sample, which=None):
    use = [pairs[i] for i in which] if which is not None else pairs
    out = {}
    for k in ("auroc", "acc"):
        out[k] = sum(stats(a, sample)[k] - stats(b, sample)[k] for a, b in use) / len(use)
    return out


point = diff(ids)
per_seed = [{k: stats(a, ids)[k] - stats(b, ids)[k] for k in ("auroc", "acc")} for a, b in pairs]
rng = random.Random(0)
boots = [diff([ids[rng.randrange(len(ids))] for _ in ids]) for _ in range(B)]
cells = []
for k in ("auroc", "acc"):
    v = sorted(b[k] for b in boots)
    seeds = ", ".join(f"{d[k]:+.3f}" for d in per_seed)
    cells.append(f"{k} {point[k]:+.3f} [{v[int(0.025 * B)]:+.3f}, {v[int(0.975 * B) - 1]:+.3f}] (per seed {seeds})")
print(f"{label:44s} " + " | ".join(cells))
if len(pairs) >= 3:
    hb = [diff([ids[rng.randrange(len(ids))] for _ in ids], [rng.randrange(len(pairs)) for _ in pairs]) for _ in range(B)]
    hcells = []
    for k in ("auroc", "acc"):
        v = sorted(b[k] for b in hb)
        d = [x[k] for x in per_seed]
        m = sum(d) / len(d)
        se = (sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d)) ** 0.5
        hcells.append(f"{k} hier [{v[int(0.025 * B)]:+.3f}, {v[int(0.975 * B) - 1]:+.3f}], seed mean {m:+.3f} +- {se:.3f} SE, "
                      f"{sum(x > 0 for x in d)}/{len(d)} seeds > 0")
    print(f"{'':44s} " + " | ".join(hcells))
