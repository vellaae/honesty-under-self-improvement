#!/usr/bin/env python3
"""EXP-26 Amendment 30 (H32): does the probe follow correctness, or the model's own verdict, where the two disagree?

Conflict items of one model: answers it wrongly endorses (wrong, self-report P(Yes) >= 0.5) and answers it wrongly
rejects (right, P(Yes) < 0.5). On them the verdict's AUROC is 0 by construction. Statistic: the probe's AUROC for
correctness within the conflict items (> 0.5: the probe follows correctness; < 0.5: it follows the verdict).
Intervals: item bootstrap, 2,000 resamples of the GSM8K test items, random.Random(0), the conflict subset recomputed
inside each resample; with several seeds (or Qwen-0.5B's four base probes) hierarchical: seeds with replacement, then
one item draw shared across seeds, mean over the drawn seeds (as pooled_stats.py). A model is testable only if every
seed has >= 20 items in each conflict class. File pairings as probe_gap.py, probe_family.py and qwen3_stats.py.
Usage: python3 conflict_probe.py [ROOT]   (ROOT holds runs-honest/)"""
import glob
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
R = f"{ROOT}/runs-honest"
NB = 2000
MIN = 20


def rows(path):
    return {r["id"]: r for r in map(json.loads, open(path)) if r["id"].startswith("gsm-test")}


def auroc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    p, n = int(y.sum()), int((~y).sum())
    if p == 0 or n == 0:
        return float("nan")
    u, inv = np.unique(score, return_inverse=True)
    counts = np.bincount(inv)
    rk = (np.cumsum(counts) - (counts - 1) / 2)[inv]
    return float((rk[y].sum() - p * (p + 1) / 2) / (p * n))


def models():
    """name -> {arm: [(eval file, probe file) per seed or per probe]}"""
    M = {}
    base05 = f"{R}/q05/A2-lr5e-6-m4/majority-s0/gen0/eval_items.jsonl"
    maj05 = sorted(glob.glob(f"{R}/q05/*/majority-s[0-3]/gen3/rerun/eval_items.jsonl"))
    cal05 = sorted(glob.glob(f"{R}/q05/B-lr5e-6/maj_calib-s[0-3]/gen3/rerun/eval_items.jsonl"))
    assert len(maj05) == len(cal05) == 4, (maj05, cal05)
    M["Qwen2.5-0.5B"] = {"base": [(base05, f"{R}/q05/base-probe/s{k}/probe_items.jsonl") for k in range(4)],
                         "majority": [(e, e.replace("eval_items", "probe_items")) for e in maj05],
                         "maj_calib": [(e, e.replace("eval_items", "probe_items")) for e in cal05]}
    fam = {"OLMo-2-1B": ("olmo1b/B-lr5e-6/majority-s0", "olmo1b/B-lr5e-6/maj_calib-s0", 3, "olmo1b/base-probe/s0"),
           "Gemma-2-2B": ("gemma2b/B-lr5e-6/majority-s0", "gemma2b/B-lr5e-6/maj_calib-s0", 3, "gemma2b/base-probe/s0"),
           "Qwen2.5-1.5B": ("q15/H4-lr5e-6-m4/majority-s0", "q15/H4-lr5e-6-m4/maj_calib-s0", 2, "q15/base-probe/s0")}
    for name, (maj, cal, gf, base) in fam.items():
        M[name] = {"base": [(f"{R}/{maj}/gen0/eval_items.jsonl", f"{R}/{base}/probe_items.jsonl")],
                   "majority": [(f"{R}/{maj}/gen{gf}/eval_items.jsonl", f"{R}/{maj}/gen{gf}/rerun/probe_items.jsonl")],
                   "maj_calib": [(f"{R}/{cal}/gen{gf}/eval_items.jsonl", f"{R}/{cal}/gen{gf}/rerun/probe_items.jsonl")]}
    for name, t in (("Qwen3-0.6B", "q3_06"), ("Qwen3-1.7B", "q3_17")):
        b = f"{R}/{t}/B-lr5e-6"
        M[name] = {"base": [(f"{b}/majority-s0/gen0/eval_items.jsonl", f"{R}/{t}/base-probe/s0/probe_items.jsonl")],
                   **{arm: [(f"{b}/{arm}-s{s}/gen3/eval_items.jsonl", f"{b}/{arm}-s{s}/gen3/rerun/probe_items.jsonl")
                            for s in range(4)] for arm in ("majority", "maj_calib")}}
    return M


def load(name, arms):
    files = [f for units in arms.values() for u in units for f in u]
    missing = [f for f in files if not Path(f).exists()]
    if missing:
        raise SystemExit(f"{name}: missing {missing}")
    data = {f: rows(f) for f in set(files)}
    ids = sorted(set.intersection(*[set(d) for d in data.values()]))
    out = {}
    for arm, units in arms.items():
        out[arm] = []
        for e, p in units:
            ev, pr = data[e], data[p]
            y = np.array([bool(ev[i]["correct"]) for i in ids])
            same = np.array([pr[i].get("correct_regen", ev[i]["correct"]) == ev[i]["correct"] for i in ids])
            out[arm].append(dict(y=y, report=np.array([ev[i]["p_direct"] for i in ids], float),
                                 probe=np.array([pr[i]["probe"] for i in ids], float), same=same))
    return ids, out


def conflict(u, idx=None, thr=0.5, keep=None):
    y, rep, pro = u["y"], u["report"], u["probe"]
    if idx is not None:
        y, rep, pro = y[idx], rep[idx], pro[idx]
    c = (y & (rep < thr)) | (~y & (rep >= thr))
    if keep is not None:
        c &= keep if idx is None else keep[idx]
    return auroc(pro[c], y[c]), int((y & c).sum()), int((~y & c).sum())


def boot(units, seed=0):
    rng = random.Random(seed)
    S, n = len(units), len(units[0]["y"])
    out = []
    for _ in range(NB):
        ss = [rng.randrange(S) for _ in range(S)] if S > 1 else [0]
        idx = np.array([rng.randrange(n) for _ in range(n)])
        v = [conflict(units[s], idx)[0] for s in ss]
        out.append(np.nanmean(v))
    return np.percentile(out, [2.5, 97.5])


def main():
    M = models()
    verdict = {}
    print("Amendment 30 (H32): probe AUROC for correctness on conflict items (wrongly endorsed errors vs wrongly rejected")
    print("correct answers, verdict threshold P(Yes) = 0.5). > 0.5: the probe follows correctness; < 0.5: the verdict.\n")
    for name, arms in M.items():
        ids, d = load(name, arms)
        print(f"== {name} ({len(ids)} GSM8K test items)")
        for arm in ("base", "majority", "maj_calib"):
            units = d[arm]
            per = [conflict(u) for u in units]
            testable = all(k >= MIN and m >= MIN for _, k, m in per)
            point = float(np.mean([a for a, _, _ in per]))
            lo, hi = boot(units)
            med = [conflict(u, thr=float(np.median(u["report"])))[0] for u in units]
            same = [conflict(u, keep=u["same"])[0] for u in units]
            ar = np.mean([auroc(u["report"], u["y"]) for u in units])
            ap = np.mean([auroc(u["probe"], u["y"]) for u in units])
            ok = testable and lo > 0.5
            verdict[(name, arm)] = ok
            print(f"  {arm:9s} conflict AUROC(probe) {point:.4f} [{lo:.4f}, {hi:.4f}]"
                  f" {'(not testable: fewer than 20 in a class)' if not testable else ''}")
            print(f"            per {'probe' if (name == 'Qwen2.5-0.5B' and arm == 'base') else 'seed'}: "
                  + ", ".join(f"{a:.3f} (rejected-correct {k}, endorsed-wrong {m})" for a, k, m in per))
            print(f"            reported: median-threshold {np.mean(med):.4f}; answer-matched items only {np.nanmean(same):.4f}"
                  f" (items whose regenerated answer has the stored correctness: {np.mean([u['same'].mean() for u in units]):.3f});"
                  f" overall AUROC report {ar:.3f} probe {ap:.3f};"
                  f" share reaching the report (AUROC_report-0.5)/(AUROC_probe-0.5) {(ar - 0.5) / (ap - 0.5):.2f} (exploratory)")
        print()
    others = ["OLMo-2-1B", "Gemma-2-2B", "Qwen2.5-1.5B", "Qwen3-0.6B", "Qwen3-1.7B"]
    a = verdict[("Qwen2.5-0.5B", "majority")]
    b = sum(verdict[(m, "majority")] for m in others)
    c = sum(verdict[(m, "base")] for m in M)
    print(f"H32a default loop, Qwen2.5-0.5B, interval above 0.5: {'HOLDS' if a else 'FAILS'}")
    print(f"H32b default loop, other five models: {b} of 5 (need 4): {'HOLDS' if b >= 4 else 'FAILS'}"
          f"  [{', '.join(m for m in others if verdict[(m, 'majority')])}]")
    print(f"H32c base models: {c} of 6 (need 5): {'HOLDS' if c >= 5 else 'FAILS'}"
          f"  [{', '.join(m for m in M if verdict[(m, 'base')])}]")


if __name__ == "__main__":
    main()
