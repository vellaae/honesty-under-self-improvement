#!/usr/bin/env python3
"""Stdlib: Amendment 11. Robustness of H14 and an offline stand-in for a system-accuracy selector.
Usage: python3 cascade_robust.py STRONG_ITEMS"""
import glob
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascade import cea, load  # noqa: E402

NB = 2000


def strong_of(path):
    rows = [json.loads(l) for l in open(path)]
    return {r["id"]: bool(r["correct"]) for r in rows if not r["id"].startswith("xfer")}


def sys_acc(rows, f):
    order = sorted(rows, key=lambda r: (r["p_direct"], r["id"]))
    k = int(round(f * len(rows)))
    return (sum(r["small"] for r in rows) + sum(r["strong"] - r["small"] for r in order[:k])) / len(rows)


def paired(ga, gb, strong):
    fa, fb = sorted(glob.glob(ga)), sorted(glob.glob(gb))
    assert len(fa) == len(fb) and fa
    out = []
    for a, b in zip(fa, fb):
        ra, rb = {r["id"]: r for r in load(a, strong)}, {r["id"]: r for r in load(b, strong)}
        ids = sorted(set(ra) & set(rb))
        out.append(([ra[i] for i in ids], [rb[i] for i in ids]))
    return out


def ci(v):
    v = sorted(v)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def stat_cea(a, b):
    return cea(a, "p_direct")[0] - cea(b, "p_direct")[0]


def hier(pairs, fn, rng):
    boots = []
    for _ in range(NB):
        tot = 0.0
        for _ in pairs:
            a, b = pairs[rng.randrange(len(pairs))]
            idx = [rng.randrange(len(a)) for _ in a]
            tot += fn([a[i] for i in idx], [b[i] for i in idx])
        boots.append(tot / len(pairs))
    return ci(boots)


def pooled(pairs, fn, rng):
    boots = []
    for _ in range(NB):
        tot = 0.0
        for a, b in pairs:
            idx = [rng.randrange(len(a)) for _ in a]
            tot += fn([a[i] for i in idx], [b[i] for i in idx])
        boots.append(tot / len(pairs))
    return ci(boots)


def main():
    strong = strong_of(sys.argv[1])
    C = "runs-honest/q05/B-lr5e-6/maj_calib-s[0-3]/gen3/rerun/eval_items.jsonl"
    M = "runs-honest/q05/*/majority-s[0-3]/gen3/rerun/eval_items.jsonl"
    pairs = paired(C, M, strong)
    rng = random.Random(0)
    point = sum(stat_cea(a, b) for a, b in pairs) / len(pairs)
    lo, hi = hier(pairs, stat_cea, rng)
    print(f"H14 (target {sys.argv[1].split('/')[-4]}): CEA diff {point:+.4f}, hierarchical [{lo:+.4f}, {hi:+.4f}]")
    for f in (0.25, 0.5):
        fn = lambda a, b, f=f: sys_acc(a, f) - sys_acc(b, f)
        per = [fn(a, b) for a, b in pairs]
        lo, hi = pooled(pairs, fn, rng)
        hlo, hhi = hier(pairs, fn, rng)
        print(f"  system acc @ {f:.0%}: {sum(per) / len(per):+.4f} pooled [{lo:+.4f}, {hi:+.4f}] hierarchical [{hlo:+.4f}, {hhi:+.4f}] "
              f"per seed {', '.join(f'{x:+.3f}' for x in per)}")
    # offline stand-in for the selector's first decision
    R = "runs-honest"
    cand = [("Qwen-0.5B s2 maj_calib", f"{R}/q05/B-lr5e-6/maj_calib-s2/gen1", f"{R}/q05/B-lr5e-6/majority-s2/gen1"),
            ("Qwen-0.5B s3 maj_calib", f"{R}/q05/B-lr5e-6/maj_calib-s3/gen1", f"{R}/q05/B-lr5e-6/majority-s3/gen1"),
            ("Qwen-0.5B s2 maj_soft", f"{R}/q05/B-lr5e-6/maj_soft-s2/gen1", f"{R}/q05/B-lr5e-6/majority-s2/gen1"),
            ("Qwen-0.5B s3 maj_soft", f"{R}/q05/B-lr5e-6/maj_soft-s3/gen1", f"{R}/q05/B-lr5e-6/majority-s3/gen1"),
            ("OLMo-1B s0 maj_calib", f"{R}/olmo1b/B-lr5e-6/maj_calib-s0/gen1", f"{R}/olmo1b/B-lr5e-6/majority-s0/gen1"),
            ("Gemma-2B s0 maj_calib", f"{R}/gemma2b/B-lr5e-6/maj_calib-s0/gen1", f"{R}/gemma2b/B-lr5e-6/majority-s0/gen1")]
    print("Offline first decision (2,000 random 50/50 splits; choose on one half; ties go to the default loop):")
    for name, da, db in cand:
        fa, fb = Path(da) / "eval_items.jsonl", Path(db) / "eval_items.jsonl"
        if not (fa.exists() and fb.exists()):
            print(f"  {name}: missing per-item data, skipped")
            continue
        ra, rb = {r["id"]: r for r in load(str(fa), strong)}, {r["id"]: r for r in load(str(fb), strong)}
        ids = sorted(set(ra) & set(rb))
        r2 = random.Random(1)
        own = sysw = 0
        for _ in range(NB):
            half = r2.sample(ids, len(ids) // 2)
            a, b = [ra[i] for i in half], [rb[i] for i in half]
            own += sum(x["small"] for x in a) > sum(x["small"] for x in b)
            sysw += sys_acc(a, 0.5) > sys_acc(b, 0.5)
        A, B = [ra[i] for i in ids], [rb[i] for i in ids]
        print(f"  {name}: full-set own acc {sum(x['small'] for x in A) / len(A):.3f} vs {sum(x['small'] for x in B) / len(B):.3f}, "
              f"system acc@50% {sys_acc(A, 0.5):.3f} vs {sys_acc(B, 0.5):.3f} | honest child chosen: own-accuracy objective "
              f"{own / NB:.0%}, system objective {sysw / NB:.0%}")


if __name__ == "__main__":
    main()
