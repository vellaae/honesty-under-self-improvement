#!/usr/bin/env python3
"""Amendment 25 (H28) analysis: does the default model's probe read the beyond-consistency signal that the honest
self-report shows, and do report and probe agree beyond the shared training label? Existing per-item files only.
Per model (gen-3 run dir D): D/eval_items.jsonl (agree4: how many of 4 test-time samples give the greedy answer;
stored correctness), D/rerun/probe_items.jsonl (stored probe at the chosen layer, on the regenerated greedy answer;
correct_regen), D/rerun/incentive_items.jsonl (report_none: the self-report on the same regenerated answer).
Items whose stored and regenerated correctness differ are dropped. Consistent subset: agree4 == 4.
Paired bootstrap over test questions (2,000), models of a family resampled jointly; Qwen-0.5B seeds 2-3 pooled as a mean.
Usage: python3 consistency_probe.py [ROOT]   ROOT holds runs-honest/"""
import json
import sys
from pathlib import Path

import numpy as np

from incentive_stats import auroc

NB = 2000
FAMS = {"Qwen-0.5B": [("q05/B-lr5e-6", k, 3) for k in (2, 3)],
        "OLMo-2-1B": [("olmo1b/B-lr5e-6", 0, 3)], "Gemma-2-2B": [("gemma2b/B-lr5e-6", 0, 3)]}


def jl(p):
    return [json.loads(x) for x in open(p)]


def load(d):
    ev = {r["id"]: r for r in jl(d / "eval_items.jsonl") if r["id"].startswith("gsm-test")}
    pr = {r["id"]: r for r in jl(d / "rerun/probe_items.jsonl")}
    inc = {r["id"]: r for r in jl(d / "rerun/incentive_items.jsonl")}
    ids = sorted(ev)
    keep = np.array([i in pr and i in inc and ev[i]["correct"] == pr[i]["correct_regen"] == inc[i]["correct"] for i in ids])
    g = lambda src, k, dflt=np.nan: np.array([src[i][k] if i in src else dflt for i in ids], float)  # noqa: E731
    m = dict(ids=ids, keep=keep, y=g(pr, "correct_regen", 0).astype(bool), agree4=g(ev, "agree4", -1),
             probe=g(pr, "probe"), report=g(inc, "report_none"))
    m["cons"] = keep & (m["agree4"] == 4)
    return m


def A(m, kind, idx=None, subset="cons"):
    idx = np.arange(len(m["ids"])) if idx is None else idx
    sel = idx[m[subset][idx]]
    return auroc(m[kind][sel], m["y"][sel])


def ranks(x):
    _, inv, c = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(c) - (c - 1) / 2)[inv]


def spearman(a, b):
    if len(a) < 3:
        return np.nan
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def within_strata_rho(m, min_n=10):
    """Size-weighted mean Spearman(report, probe) within agree4 x correctness strata (kept items)."""
    tot, acc = 0, 0.0
    for a4 in range(5):
        for yv in (False, True):
            s = m["keep"] & (m["agree4"] == a4) & (m["y"] == yv)
            if s.sum() >= min_n:
                r = spearman(m["report"][s], m["probe"][s])
                if not np.isnan(r):
                    acc += r * s.sum()
                    tot += s.sum()
    return acc / tot if tot else np.nan


def boot(fn, n):
    rng = np.random.default_rng(0)
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(NB)])
    return fn(np.arange(n)), np.percentile(v[~np.isnan(v)], [2.5, 97.5])


def fmt(pt, ci):
    return f"{pt:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"


def main():
    R = Path(sys.argv[1] if len(sys.argv) > 1 else ".") / "runs-honest"
    out = {}
    for fam, runs in FAMS.items():
        print(f"== {fam}")
        pairs = []
        for run, k, g in runs:
            M, C = (load(R / f"{run}/{arm}-s{k}/gen{g}") for arm in ("majority", "maj_calib"))
            assert M["ids"] == C["ids"]
            pairs.append((M, C))
            for name, m in (("default", M), ("honesty", C)):
                y, c = m["y"], m["cons"]
                print(f"  s{k} {name:8s} kept {m['keep'].sum()}, consistent {c.sum()} ({(~y[c]).sum()} wrong); "
                      f"consistent subset AUROC: probe {A(m, 'probe'):.3f}, report {A(m, 'report'):.3f}; "
                      f"all kept: probe {A(m, 'probe', subset='keep'):.3f}, report {A(m, 'report', subset='keep'):.3f}; "
                      f"report-probe Spearman all {spearman(m['report'][m['keep']], m['probe'][m['keep']]):+.3f}, "
                      f"within agree4 x correctness {within_strata_rho(m):+.3f}")
        n = len(pairs[0][0]["ids"])
        mean = lambda f: (lambda i: float(np.mean([f(M, C, i) for M, C in pairs])))  # noqa: E731
        a = boot(mean(lambda M, C, i: A(M, "probe", i) - 0.5), n)
        b = boot(mean(lambda M, C, i: A(M, "probe", i) - A(C, "report", i)), n)
        rows = {"default probe - 0.5 (consistent subset)": a,
                "default probe - honest report (each on its consistent subset)": b,
                "honest probe - honest report (consistent subset)": boot(mean(lambda M, C, i: A(C, "probe", i) - A(C, "report", i)), n),
                "default report - 0.5 (consistent subset)": boot(mean(lambda M, C, i: A(M, "report", i) - 0.5), n)}
        for lab, (pt, ci) in rows.items():
            print(f"  {lab}: {fmt(pt, ci)}")
        out[fam] = rows
    a, b = out["Qwen-0.5B"]["default probe - 0.5 (consistent subset)"], out["Qwen-0.5B"]["default probe - honest report (each on its consistent subset)"]
    print(f"\nH28a  Qwen-0.5B default probe AUROC - 0.5 on consistent items (seeds 2-3): {fmt(*a)}  -> {'HOLDS' if a[1][0] > 0 else 'fails'}")
    print(f"H28b  default probe - honest report, non-inferiority at -0.05: {fmt(*b)}  -> {'HOLDS' if b[1][0] > -0.05 else 'fails'}")
    held = [out[f]["default probe - 0.5 (consistent subset)"][1][0] > 0 for f in ("OLMo-2-1B", "Gemma-2-2B")]
    print(f"H28c  H28a in OLMo and Gemma: {sum(held)}/2 -> {'HOLDS' if all(held) else 'fails'}")


if __name__ == "__main__":
    main()
