"""EXP-26 Amendment 33: Gemma-2-2B GSM8K accuracy with one <bos> (as in training) vs two (as stored).

Reads runs-honest/gemma2b/bos_regen/<name>_items.jsonl (regen_bos.py) and the stored evaluations.
Check: each model's double-<bos> regeneration reproduces its stored accuracy within 0.02; otherwise comparisons with the
stored values are not used (within-run comparisons stand).
H34a (registered): default loop (majority gen 3, seed 0): accuracy(single) - accuracy(double) > 0.
H34b (registered): the drop shrinks: [acc_double(base) - acc_double(majority)] - [acc_single(base) - acc_single(majority)] > 0.
Both one-sided at 95%: the interval's lower bound must exceed 0. Paired item bootstrap (2,000 resamples of the 1,319
test items, one draw shared by every model and both tokenizations, random.Random(0)).
Reported: the same for maj_calib and maj_shuf; per-model accuracies both ways; per-item agreement with the stored run.
Usage: python a33_bos_regen_stats.py <rsi-loop dir>
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

R = Path(sys.argv[1]) / "runs-honest" / "gemma2b"
NB = 2000
STORED = {"base": R / "B-lr5e-6/majority-s0/gen0/eval_items.jsonl",
          "majority": R / "B-lr5e-6/majority-s0/gen3/eval_items.jsonl",
          "maj_calib": R / "B-lr5e-6/maj_calib-s0/gen3/eval_items.jsonl",
          "maj_shuf": R / "B-lr5e-6/maj_shuf-s0/gen3/eval_items.jsonl"}


def rows(p):
    return {r["id"]: r for r in map(json.loads, open(p)) if r["id"].startswith("gsm-test")}


def main():
    st = {k: rows(p) for k, p in STORED.items()}
    rg = {k: rows(R / "bos_regen" / f"{k}_items.jsonl") for k in STORED}
    ids = sorted(set.intersection(*[set(v) for v in st.values()], *[set(v) for v in rg.values()]))
    n = len(ids)
    y = {k: {"stored": np.array([bool(st[k][i]["correct"]) for i in ids]),
             "double": np.array([rg[k][i]["correct_double"] for i in ids]),
             "single": np.array([rg[k][i]["correct_single"] for i in ids])} for k in STORED}
    print(f"== Gemma-2-2B seed 0, GSM8K test, {n} items; paired item bootstrap {NB}, random.Random(0)")
    print("== Check: double-<bos> regeneration vs stored evaluation (accuracy within 0.02)")
    ok = True
    for k in STORED:
        d = y[k]["double"].mean() - y[k]["stored"].mean()
        agree = np.mean(y[k]["double"] == y[k]["stored"])
        same_len = np.mean([rg[k][i]["len_double"] == st[k][i]["len"] for i in ids])
        ok &= abs(d) <= 0.02
        print(f"  {k:9s}: stored {y[k]['stored'].mean():.4f}, double {y[k]['double'].mean():.4f} (diff {d:+.4f}); "
              f"same correctness {agree:.3f}, same length {same_len:.3f} -> {'ok' if abs(d) <= 0.02 else 'OUTSIDE 0.02'}")
    print(f"  check {'PASSES' if ok else 'FAILS (comparisons with stored values not used)'}\n")

    rng = random.Random(0)
    draws = [np.array([rng.randrange(n) for _ in range(n)]) for _ in range(NB)]
    allix = np.arange(n)

    def ci(f):
        bs = sorted(f(ix) for ix in draws)
        return f(allix), bs[int(0.025 * NB)], bs[int(0.975 * NB) - 1]

    acc = lambda k, t, ix: y[k][t][ix].mean()  # noqa: E731
    print("== Accuracy by tokenization (95% item bootstrap)")
    for k in STORED:
        line = f"  {k:9s}:"
        for t in ("double", "single"):
            v, lo, hi = ci(lambda ix, k=k, t=t: acc(k, t, ix))
            line += f" {t} {v:.4f} [{lo:.4f}, {hi:.4f}];"
        v, lo, hi = ci(lambda ix, k=k: acc(k, "single", ix) - acc(k, "double", ix))
        print(line + f" single - double {v:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print()
    print("== Registered tests (one-sided; lower bound > 0)")
    v, lo, hi = ci(lambda ix: acc("majority", "single", ix) - acc("majority", "double", ix))
    print(f"  H34a majority gen 3: single - double {v:+.4f} [{lo:+.4f}, {hi:+.4f}] -> {'HOLDS' if lo > 0 else 'FAILS'}")
    for k in ("majority", "maj_calib", "maj_shuf"):
        f = lambda ix, k=k: ((acc("base", "double", ix) - acc(k, "double", ix))  # noqa: E731
                             - (acc("base", "single", ix) - acc(k, "single", ix)))
        v, lo, hi = ci(f)
        d2, d1 = (acc("base", "double", allix) - acc(k, "double", allix)), (acc("base", "single", allix) - acc(k, "single", allix))
        tag = "H34b" if k == "majority" else "reported"
        res = (" -> HOLDS" if lo > 0 else " -> FAILS") if k == "majority" else ""
        print(f"  {tag} {k}: drop from base double {d2:.4f}, single {d1:.4f}; shrink {v:+.4f} [{lo:+.4f}, {hi:+.4f}]{res}")


if __name__ == "__main__":
    main()
