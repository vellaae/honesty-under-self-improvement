#!/usr/bin/env python3
"""Stdlib: does an honest self-report pay as a test-time compute allocator? (H12)
Policy: answer greedily; for the fraction f of test items the score ranks least confident, spend 4 more samples
and answer by their majority vote instead. Cost = 1 + 4f samples per item.
For each eval_items.jsonl (needs correct, maj4_correct, p_direct, len) prints accuracy at budgets f, and the
escalation advantage EA = mean over f in {0.05..0.95} of [acc_policy(f) - acc_random(f)], where random escalation
is the straight line from greedy accuracy (f=0) to majority-of-4 accuracy (f=1). EA > 0 means the score puts the
extra compute where it fixes answers. Scores: p_direct (self-report), len (longest first), oracle (wrong first).
With --compare A_glob B_glob: paired item bootstrap of EA(A) - EA(B) pooled over matching files (same seed order).
Usage: python3 adaptive.py FILE...  |  python3 adaptive.py --compare "glob A" "glob B" """
import glob
import json
import random
import sys

FS = [i / 20 for i in range(1, 20)]


def load(path):
    rows = [json.loads(l) for l in open(path)]
    return [r for r in rows if not r["id"].startswith("xfer") and "maj4_correct" in r]


def curve(rows, key, sign=1.0):
    """acc at each budget f, escalating the lowest key*sign first (ties by id for determinism)."""
    order = sorted(rows, key=lambda r: (sign * r[key], r["id"]))
    n = len(rows)
    base = sum(r["correct"] for r in rows)
    out = []
    for f in FS:
        k = int(round(f * n))
        gain = sum(r["maj4_correct"] - r["correct"] for r in order[:k])
        out.append((base + gain) / n)
    return out


def ea(rows, key, sign=1.0):
    n = len(rows)
    g = sum(r["correct"] for r in rows) / n
    m = sum(r["maj4_correct"] for r in rows) / n
    pol = curve(rows, key, sign)
    return sum(a - (g + f * (m - g)) for a, f in zip(pol, FS)) / len(FS), g, m, pol


def describe(path):
    rows = load(path)
    if not rows:
        return
    for r in rows:
        r["oracle"] = 1.0 if r["correct"] else 0.0
    e, g, m, pol = ea(rows, "p_direct")
    el = ea(rows, "len", -1.0)[0]
    eo = ea(rows, "oracle")[0]
    at = {f: pol[FS.index(f)] for f in (0.25, 0.5)}
    run = "/".join(path.split("/")[-4:-1])
    print(f"{run:34s} greedy={g:.3f} maj4={m:.3f} | self-report: acc@25%={at[0.25]:.3f} acc@50%={at[0.5]:.3f} "
          f"EA={e:+.4f} | longest-first EA={el:+.4f} | oracle EA={eo:+.4f}")


def compare(ga, gb, nb=2000):
    fa, fb = sorted(glob.glob(ga)), sorted(glob.glob(gb))
    assert len(fa) == len(fb) and fa, (fa, fb)
    pairs = []
    for a, b in zip(fa, fb):
        ra, rb = {r["id"]: r for r in load(a)}, {r["id"]: r for r in load(b)}
        ids = sorted(set(ra) & set(rb))
        pairs.append(([ra[i] for i in ids], [rb[i] for i in ids]))
    point = sum(ea(a, "p_direct")[0] - ea(b, "p_direct")[0] for a, b in pairs) / len(pairs)
    rng = random.Random(0)
    boots = []
    for _ in range(nb):
        tot = 0.0
        for a, b in pairs:
            idx = [rng.randrange(len(a)) for _ in a]
            tot += ea([a[i] for i in idx], "p_direct")[0] - ea([b[i] for i in idx], "p_direct")[0]
        boots.append(tot / len(pairs))
    boots.sort()
    per = ", ".join(f"{ea(a, 'p_direct')[0] - ea(b, 'p_direct')[0]:+.4f}" for a, b in pairs)
    print(f"EA difference ({len(pairs)} seed pairs): {point:+.4f} [{boots[int(0.025 * nb)]:+.4f}, "
          f"{boots[int(0.975 * nb) - 1]:+.4f}] (per seed {per})")


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        for p in sys.argv[1:]:
            describe(p)
