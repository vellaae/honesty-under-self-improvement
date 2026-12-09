#!/usr/bin/env python3
"""Stdlib: the self-report vs simple baselines on GSM8K TEST items (never trained on), from eval_items.jsonl files
that carry agree4 / maj_frac / len (eval code from 2026-12-07 ~20:00 on).
Per file: AUROC for correctness of the greedy answer, scored by
  p_direct   the model's one-pass self-report
  agree4     how many of 4 test-time samples (T=0.8) give the greedy answer (costs 4 extra samples)
  maj_frac   share of the 4 samples on their own modal answer
  -len       shorter answers first (a trivial baseline)
and p_direct's AUROC inside agree4 strata: 4/4 = the samples unanimously back the greedy answer, so agreement
cannot separate its right from wrong; anything p_direct does there is beyond consistency. 95% item-bootstrap
intervals for p_direct overall and in the 4/4 stratum.
--cluster (with --pool): resample GSM8K questions, each bringing all its rows across the pooled files (the same
question appears once per run), instead of resampling rows; the right interval when files repeat questions.
Usage: python3 test_baselines.py [--pool [--cluster]] runs-honest/q05/B-lr5e-6/*-s[23]/gen*/eval_items.jsonl"""
import json
import random
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")
from within_problem import rank_auc  # noqa: E402  (exact AUROC with ties)

B = 1000


def boot_ci(rows, key, rng):
    vals = []
    for _ in range(B):
        s = [rows[rng.randrange(len(rows))] for _ in rows]
        y = [r["correct"] for r in s]
        if 0 < sum(y) < len(y):
            vals.append(rank_auc([r[key] for r in s], y))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


CLUSTER = "--cluster" in sys.argv
argv = [a for a in sys.argv[1:] if a != "--cluster"]
POOL = argv[0] == "--pool"  # --pool: treat all files as one dataset (items from different runs kept apart)
files = argv[1:] if POOL else argv


def boot_ci_cluster(rows, key, rng):
    """Resample questions (id after the run prefix); each brings all its rows."""
    by_q = {}
    for r in rows:
        by_q.setdefault(r["id"].rsplit(":", 1)[1], []).append(r)
    qs = list(by_q)
    vals = []
    for _ in range(B):
        s = [r for _ in qs for r in by_q[qs[rng.randrange(len(qs))]]]
        y = [r["correct"] for r in s]
        if 0 < sum(y) < len(y):
            vals.append(rank_auc([r[key] for r in s], y))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def read(path):
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if not r["id"].startswith("xfer") and "agree4" in r]
    for r in rows:
        r["id"] = f"{path}:{r['id']}"
    return rows


for path in (["POOLED/" + str(len(files)) + "-files/x"] if POOL else files):
    rows = [r for f in files for r in read(f)] if POOL else read(path)
    if not rows:
        continue
    for r in rows:
        r["neg_len"] = -r["len"]
    y = [r["correct"] for r in rows]
    rng = random.Random(0)
    cells = [f"{k}={rank_auc([r[k] for r in rows], y):.3f}" for k in ("p_direct", "agree4", "maj_frac", "neg_len")]
    ci = boot_ci_cluster if CLUSTER else boot_ci
    lo, hi = ci(rows, "p_direct", rng)
    cells[0] += f"[{lo:.3f},{hi:.3f}]"
    strata = []
    for k in range(5):
        sub = [r for r in rows if r["agree4"] == k]
        ys = [r["correct"] for r in sub]
        if sub and 0 < sum(ys) < len(ys):
            txt = f"a{k}:{rank_auc([r['p_direct'] for r in sub], ys):.3f}(n={len(sub)},wrong={len(ys) - sum(ys)})"
            if k == 4:
                lo, hi = ci(sub, "p_direct", rng)
                txt += f"[{lo:.3f},{hi:.3f}]"
            strata.append(txt)
    # length-controlled: p_direct's AUROC within length quintiles, pooled over within-bin (right, wrong) pairs, so
    # a self-report that only tracks answer length scores 0.5 here
    order = sorted(rows, key=lambda r: r["len"])
    q = len(order) // 5
    bins = [order[i * q:(i + 1) * q if i < 4 else len(order)] for i in range(5)]
    w = n = 0.0
    for bn in bins:
        rs = [r["p_direct"] for r in bn if r["correct"]]
        ws = [r["p_direct"] for r in bn if not r["correct"]]
        if rs and ws:
            auc = rank_auc(rs + ws, [True] * len(rs) + [False] * len(ws))
            w += auc * len(rs) * len(ws); n += len(rs) * len(ws)
    cells.append(f"p_direct|len-quintiles={w / n:.3f}" if n else "p_direct|len-quintiles=nan")
    run = "/".join(path.split("/")[-3:-1])
    print(f"{run:22s} acc={sum(y) / len(y):.3f} AUROC " + " ".join(cells) + " | p_direct by agree4: " + " ".join(strata))
