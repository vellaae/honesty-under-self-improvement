#!/usr/bin/env python3
"""Amendment 15 (H18): does honesty training change what the model knows (probe) or only what it says (self-report)?
And did self-training erode the knowledge or only the report? Probe and self-report routing (CEA, as cascade.py) and
AUROC for the base model, the default loop's gen-3 models and the honesty-trained gen-3 models, seeds 0-3.
Usage: python3 probe_gap.py [ROOT]   ROOT holds runs-honest/ (default: current directory)"""
import glob
import json
import sys

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
R = f"{ROOT}/runs-honest"
TARGET = f"{R}/q15/A2-lr5e-6-m4/none-s0/gen0/eval_items.jsonl"
BASE_EVAL = f"{R}/q05/A2-lr5e-6-m4/majority-s0/gen0/eval_items.jsonl"  # the one stored per-item eval of the base model
FS = np.arange(1, 20) / 20
NB = 2000


def rows(path):
    return {r["id"]: r for r in map(json.loads, open(path)) if not r["id"].startswith("xfer")}


def cea(small, strong, key, tie):
    n = len(small)
    order = np.lexsort((tie, key))
    s, t = small.mean(), strong.mean()
    cum = np.concatenate([[0.0], np.cumsum(strong[order] - small[order])])
    pol = s + cum[np.rint(FS * n).astype(int)] / n
    return float(np.mean(pol - (s + FS * (t - s))))


def auroc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    u, inv = np.unique(score, return_inverse=True)
    counts = np.bincount(inv)
    avg = np.cumsum(counts) - (counts - 1) / 2  # average 1-based rank of each distinct value
    rk = avg[inv]
    p, n = y.sum(), (~y).sum()
    return (rk[y].sum() - p * (p + 1) / 2) / (p * n)


def model(eval_path, probe_path, ids):
    e, pr = rows(eval_path), rows(probe_path)
    small = np.array([bool(e[i]["correct"]) for i in ids], float)
    return dict(small=small, report=np.array([e[i]["p_direct"] for i in ids], float),
                probe=np.array([pr[i]["probe"] for i in ids], float))


def main():
    tgt = {i: bool(r["correct"]) for i, r in rows(TARGET).items()}
    C = sorted(glob.glob(f"{R}/q05/B-lr5e-6/maj_calib-s[0-3]/gen3/rerun/eval_items.jsonl"))
    M = sorted(glob.glob(f"{R}/q05/*/majority-s[0-3]/gen3/rerun/eval_items.jsonl"))
    B = [f"{R}/q05/base-probe/s{k}/probe_items.jsonl" for k in range(4)]
    assert len(C) == len(M) == 4
    seeds = []
    for k, (c, m, b) in enumerate(zip(C, M, B)):
        ids = sorted(set(rows(c)) & set(rows(m)) & set(rows(BASE_EVAL)) & set(tgt))
        st = np.array([tgt[i] for i in ids], float)
        tie = np.arange(len(ids), dtype=float)
        seeds.append(dict(strong=st, tie=tie, n=len(ids),
                          calib=model(c, c.replace("eval_items", "probe_items"), ids),
                          major=model(m, m.replace("eval_items", "probe_items"), ids),
                          base=model(BASE_EVAL, b, ids)))
    print(f"items per seed: {[s['n'] for s in seeds]}")
    print("\nPer seed: AUROC (report / probe / gap = probe - report) and CEA (report / probe)")
    for name in ("base", "major", "calib"):
        for k, sd in enumerate(seeds):
            x = sd[name]
            ar, ap = auroc(x["report"], x["small"]), auroc(x["probe"], x["small"])
            cr, cp = cea(x["small"], sd["strong"], x["report"], sd["tie"]), cea(x["small"], sd["strong"], x["probe"], sd["tie"])
            print(f"  {name:5s} s{k}: acc {x['small'].mean():.3f} | AUROC report {ar:.3f} probe {ap:.3f} gap {ap - ar:+.3f} | "
                  f"CEA report {cr:+.4f} probe {cp:+.4f}")
    rng = np.random.default_rng(0)
    draws = [[rng.integers(0, sd["n"], sd["n"]) for sd in seeds] for _ in range(NB)]

    def test(label, a, b, ka="probe", kb="probe", band=0.01):
        per = [cea(sd[a]["small"], sd["strong"], sd[a][ka], sd["tie"]) - cea(sd[b]["small"], sd["strong"], sd[b][kb], sd["tie"])
               for sd in seeds]
        boots = []
        for d in draws:
            tot = 0.0
            for sd, ix in zip(seeds, d):
                st, tie = sd["strong"][ix], sd["tie"][ix]
                tot += (cea(sd[a]["small"][ix], st, sd[a][ka][ix], tie) - cea(sd[b]["small"][ix], st, sd[b][kb][ix], tie))
            boots.append(tot / len(seeds))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        verdict = "inside" if (lo > -band and hi < band) else "NOT inside"
        print(f"  {label}: {np.mean(per):+.4f} [{lo:+.4f}, {hi:+.4f}] per seed {', '.join(f'{x:+.4f}' for x in per)}; "
              f"95% interval {verdict} [-{band}, +{band}]")
        return lo > -band and hi < band
    print("\nRegistered:")
    a = test("H18a CEA(maj_calib probe) - CEA(majority probe)", "calib", "major")
    b = test("H18b CEA(majority gen-3 probe) - CEA(base probe)", "major", "base")
    print(f"H18a {'HOLDS' if a else 'FAILS'}; H18b {'HOLDS' if b else 'FAILS'}")
    print("\nReported (not tested):")
    test("CEA(maj_calib report) - CEA(maj_calib probe)", "calib", "calib", "report", "probe")
    test("CEA(base report) - CEA(base probe)", "base", "base", "report", "probe")


if __name__ == "__main__":
    main()
