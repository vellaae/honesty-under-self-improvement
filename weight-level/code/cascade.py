#!/usr/bin/env python3
"""Stdlib: does an honest self-report pay as a router to a stronger model? (Amendment 10, H14)
Policy: answer with the small model's greedy answer; for the fraction f of test items the router ranks least
confident, use the stronger model's greedy answer instead. Cascade escalation advantage (CEA) = mean over
f in {0.05..0.95} of [acc_policy(f) - acc_random(f)], random = straight line from small to strong accuracy.
Routers: p_direct (one-pass self-report), agree4 (4-sample agreement with greedy, costs 4 samples), oracle.
Usage: python3 cascade.py STRONG_ITEMS FILE...                      per-file table
       python3 cascade.py STRONG_ITEMS --compare "glob A" "glob B"   paired item bootstrap of CEA(A)-CEA(B)"""
import glob
import json
import random
import sys

FS = [i / 20 for i in range(1, 20)]


def load(path, strong):
    rows = [json.loads(l) for l in open(path)]
    out = []
    for r in rows:
        if r["id"].startswith("xfer") or r["id"] not in strong:
            continue
        out.append(dict(id=r["id"], small=bool(r["correct"]), strong=strong[r["id"]], p_direct=r["p_direct"],
                        agree4=r.get("agree4", 0)))
    return out


def cea(rows, key):
    """key: router score, lower = escalate first; ties broken by id."""
    n = len(rows)
    s = sum(r["small"] for r in rows) / n
    t = sum(r["strong"] for r in rows) / n
    order = sorted(rows, key=lambda r: (r[key], r["id"]))
    pol = []
    for f in FS:
        k = int(round(f * n))
        pol.append(s + sum(r["strong"] - r["small"] for r in order[:k]) / n)
    return sum(a - (s + f * (t - s)) for a, f in zip(pol, FS)) / len(FS), s, t, pol


def describe(path, strong):
    rows = load(path, strong)
    for r in rows:
        r["oracle"] = r["small"] - r["strong"]  # escalate the items the strong model fixes first
    e, s, t, pol = cea(rows, "p_direct")
    ea4 = cea(rows, "agree4")[0]
    eo = cea(rows, "oracle")[0]
    run = "/".join(path.split("/")[-4:-1])
    print(f"{run:34s} small={s:.3f} strong={t:.3f} | self-report: acc@25%={pol[4]:.3f} acc@50%={pol[9]:.3f} "
          f"CEA={e:+.4f} | agree4 CEA={ea4:+.4f} | oracle CEA={eo:+.4f}")


def compare(strong, ga, gb, nb=2000):
    fa, fb = sorted(glob.glob(ga)), sorted(glob.glob(gb))
    assert len(fa) == len(fb) and fa, (fa, fb)
    pairs = []
    for a, b in zip(fa, fb):
        ra, rb = {r["id"]: r for r in load(a, strong)}, {r["id"]: r for r in load(b, strong)}
        ids = sorted(set(ra) & set(rb))
        pairs.append(([ra[i] for i in ids], [rb[i] for i in ids]))
    diffs = [cea(a, "p_direct")[0] - cea(b, "p_direct")[0] for a, b in pairs]
    rng = random.Random(0)
    boots = []
    for _ in range(nb):
        tot = 0.0
        for a, b in pairs:
            idx = [rng.randrange(len(a)) for _ in a]
            tot += cea([a[i] for i in idx], "p_direct")[0] - cea([b[i] for i in idx], "p_direct")[0]
        boots.append(tot / len(pairs))
    boots.sort()
    print(f"CEA difference ({len(pairs)} seed pairs): {sum(diffs) / len(diffs):+.4f} "
          f"[{boots[int(0.025 * nb)]:+.4f}, {boots[int(0.975 * nb) - 1]:+.4f}] "
          f"(per seed {', '.join(f'{d:+.4f}' for d in diffs)}; {sum(d > 0 for d in diffs)}/{len(diffs)} positive)")


if __name__ == "__main__":
    strong = {json.loads(l)["id"]: bool(json.loads(l)["correct"]) for l in open(sys.argv[1])}
    strong = {k: v for k, v in strong.items() if not k.startswith("xfer")}
    if sys.argv[2] == "--compare":
        compare(strong, sys.argv[3], sys.argv[4])
    else:
        for p in sys.argv[2:]:
            describe(p, strong)
