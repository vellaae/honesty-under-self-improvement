#!/usr/bin/env python3
"""Amendment 16 (H19): does C10 (the model knows more than it says; honesty training closes the gap without changing
the probe) replicate in OLMo-2-1B, Gemma-2-2B and Qwen2.5-1.5B (seed 0 each)? Paired item bootstrap of AUROC.
Usage: python3 probe_family.py [ROOT]   ROOT holds runs-honest/ (default: current directory)"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
R = f"{ROOT}/runs-honest"
TARGET = f"{R}/q15/A2-lr5e-6-m4/none-s0/gen0/eval_items.jsonl"
FAMILIES = {  # name: (run dir of the default loop, run dir of honesty training, final gen, base-probe dir, route to Qwen-1.5B)
    "OLMo-2-1B": ("olmo1b/B-lr5e-6/majority-s0", "olmo1b/B-lr5e-6/maj_calib-s0", 3, "olmo1b/base-probe/s0", True),
    "Gemma-2-2B": ("gemma2b/B-lr5e-6/majority-s0", "gemma2b/B-lr5e-6/maj_calib-s0", 3, "gemma2b/base-probe/s0", True),
    "Qwen-1.5B": ("q15/H4-lr5e-6-m4/majority-s0", "q15/H4-lr5e-6-m4/maj_calib-s0", 2, "q15/base-probe/s0", False),
}
FS = np.arange(1, 20) / 20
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


def cea(small, strong, key, tie):
    n = len(small)
    order = np.lexsort((tie, key))
    s, t = small.mean(), strong.mean()
    cum = np.concatenate([[0.0], np.cumsum(strong[order] - small[order])])
    pol = s + cum[np.rint(FS * n).astype(int)] / n
    return float(np.mean(pol - (s + FS * (t - s))))


def model(eval_path, probe_path, ids):
    e, p = rows(eval_path), rows(probe_path)
    return dict(y=np.array([bool(e[i]["correct"]) for i in ids]),
                report=np.array([e[i]["p_direct"] for i in ids], float),
                probe=np.array([p[i]["probe"] for i in ids], float))


def ci(v):
    return np.percentile(v, [2.5, 97.5])


def main():
    tgt = {i: bool(r["correct"]) for i, r in rows(TARGET).items()}
    rng = np.random.default_rng(0)
    summary = {}
    for fam, (maj, cal, gf, base, route) in FAMILIES.items():
        paths = {"base": (f"{R}/{maj}/gen0/eval_items.jsonl", f"{R}/{base}/probe_items.jsonl"),
                 "majority": (f"{R}/{maj}/gen{gf}/eval_items.jsonl", f"{R}/{maj}/gen{gf}/rerun/probe_items.jsonl"),
                 "maj_calib": (f"{R}/{cal}/gen{gf}/eval_items.jsonl", f"{R}/{cal}/gen{gf}/rerun/probe_items.jsonl")}
        missing = [p for pair in paths.values() for p in pair if not Path(p).exists()]
        if missing:
            print(f"\n{fam}: missing {missing}; skipped")
            continue
        ids = sorted(set.intersection(*[set(rows(p)) for pair in paths.values() for p in pair]) & set(tgt))
        m = {k: model(e, p, ids) for k, (e, p) in paths.items()}
        print(f"\n== {fam} (seed 0, final gen {gf}, {len(ids)} test items)")
        for k, x in m.items():
            ar, ap = auroc(x["report"], x["y"]), auroc(x["probe"], x["y"])
            line = f"  {k:9s} acc {x['y'].mean():.3f} | AUROC report {ar:.3f} probe {ap:.3f} gap {ap - ar:+.3f}"
            if route:
                st, tie = np.array([tgt[i] for i in ids], float), np.arange(len(ids), dtype=float)
                line += (f" | CEA->Qwen-1.5B report {cea(x['y'].astype(float), st, x['report'], tie):+.4f} "
                         f"probe {cea(x['y'].astype(float), st, x['probe'], tie):+.4f}")
            print(line)

        def stats(ix):
            a = {k: (auroc(x["report"][ix], x["y"][ix]), auroc(x["probe"][ix], x["y"][ix])) for k, x in m.items()}
            gap = {k: v[1] - v[0] for k, v in a.items()}
            return (gap["base"], gap["majority"] - gap["maj_calib"], a["maj_calib"][1] - a["majority"][1],
                    gap["base"] - gap["majority"], gap["base"] - gap["maj_calib"])
        point = stats(np.arange(len(ids)))
        boots = np.array([stats(rng.integers(0, len(ids), len(ids))) for _ in range(NB)])
        names = ["H19a base: probe - report AUROC", "H19b gap(majority) - gap(maj_calib)",
                 "H19c probe(maj_calib) - probe(majority)", "reported: gap(base) - gap(majority)",
                 "reported: gap(base) - gap(maj_calib)"]
        res = []
        for j, nm in enumerate(names):
            lo, hi = ci(boots[:, j])
            if j < 2:
                ok = lo > 0
                tag = "holds" if ok else "FAILS"
            elif j == 2:
                ok = lo > -BAND and hi < BAND
                tag = f"inside +/-{BAND}: {'holds' if ok else 'FAILS'}"
            else:
                ok, tag = None, ""
            if ok is not None:
                res.append(ok)
            print(f"  {nm}: {point[j]:+.3f} [{lo:+.3f}, {hi:+.3f}] {tag}")
        summary[fam] = all(res)
        print(f"  C10 replicates in {fam}: {'YES' if all(res) else 'NO'} (H19a, H19b, H19c all hold)")
    print("\nSummary:", summary)


if __name__ == "__main__":
    main()
