#!/usr/bin/env python3
"""EXP-26 Amendment 31 analysis: are the Qwen3 results an artefact of how the self-report was stored?

Runs qwen3_stats.py's own statistics (imported, unchanged) three times on the same test items:
  (i)   stored      the registered inputs (stored P(Yes): top-20 logprobs, -30 floor, 4 decimals);
  (ii)  emulated    the stored method recomputed on the probe-stage answer texts (report_fullvocab.py p_emul);
  (iii) full        full-vocabulary log-odds on those texts (report_fullvocab.py logodds).
(ii) and (iii) take correctness from the probe-stage texts; maj_shuf has no such texts and keeps its stored report.
Also: the registered validity check ((ii) vs stored, Spearman >= 0.95 on items whose text has the same correctness and
whose stored P(Yes) is below 0.9999), ties per model, Gemma-2-2B's H19a/H19b under (ii) and (iii), and the
exploratory share of the probe's discrimination that reaches the report.
Usage: python fullvocab_stats.py ROOT"""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen3_stats as qs  # noqa: E402  (reads ROOT from sys.argv[1])

STORED_LOAD = qs.load_size


def rank(x):
    x = np.asarray(x, float)
    u, inv = np.unique(x, return_inverse=True)
    counts = np.bincount(inv)
    return (np.cumsum(counts) - (counts - 1) / 2)[inv]


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def units_for(t):
    b = qs.R / t / "B-lr5e-6"
    u = {("base", None): (qs.R / t / "base-probe/s0", b / "majority-s0/gen0/eval_items.jsonl")}
    for s in qs.SEEDS:
        for arm in ("majority", "maj_calib"):
            u[(arm, s)] = (b / f"{arm}-s{s}/gen3/rerun", b / f"{arm}-s{s}/gen3/eval_items.jsonl")
    return u


def load_variant(t, target, mode):
    u = units_for(t)
    b = qs.R / t / "B-lr5e-6"
    files = [d / f for d, _ in u.values() for f in ("report_items.jsonl", "probe_items.jsonl")]
    files += [b / f"maj_shuf-s{s}/gen3/eval_items.jsonl" for s in qs.SEEDS] + [target]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        return None, missing
    rep = {k: qs.rows(d / "report_items.jsonl") for k, (d, _) in u.items()}
    pr = {k: qs.rows(d / "probe_items.jsonl") for k, (d, _) in u.items()}
    sh = {s: qs.rows(b / f"maj_shuf-s{s}/gen3/eval_items.jsonl") for s in qs.SEEDS}
    tgt = qs.rows(target)
    ids = sorted(set(tgt).intersection(*[set(v) for v in rep.values()], *[set(v) for v in pr.values()],
                                       *[set(v) for v in sh.values()]))
    d = {"ids": ids, "strong": np.array([bool(tgt[i]["correct"]) for i in ids], float)}
    for k in u:
        assert all(bool(rep[k][i]["correct"]) == bool(pr[k][i]["correct_regen"]) for i in ids), ("text mismatch", t, k)
        key = "logodds" if mode == "full" else "p_emul"
        d[k] = dict(y=np.array([bool(rep[k][i]["correct"]) for i in ids]),
                    report=np.array([rep[k][i][key] for i in ids], float),
                    probe=np.array([pr[k][i]["probe"] for i in ids], float))
    for s in qs.SEEDS:
        d[("maj_shuf", s)] = dict(y=np.array([bool(sh[s][i]["correct"]) for i in ids]),
                                  report=np.array([sh[s][i]["p_direct"] for i in ids], float))
    return d, []


def validity():
    print("== Validity check: emulated stored method vs stored report (items whose text has the same correctness,"
          " stored P(Yes) < 0.9999)")
    ok_all = True
    for t in ("q3_06", "q3_17"):
        for k, (d, ev) in units_for(t).items():
            rep, st = qs.rows(d / "report_items.jsonl"), qs.rows(ev)
            ids = [i for i in rep if i in st and bool(rep[i]["correct"]) == bool(st[i]["correct"]) and st[i]["p_direct"] < 0.9999]
            same = np.mean([bool(rep[i]["correct"]) == bool(st[i]["correct"]) for i in rep if i in st])
            rho = spearman([rep[i]["p_emul"] for i in ids], [st[i]["p_direct"] for i in ids]) if len(ids) > 2 else float("nan")
            ok = rho >= 0.95 if len(ids) > 20 else True
            ok_all &= ok
            print(f"  {t} {k[0]:9s} {'' if k[1] is None else 's' + str(k[1])}: same correctness {same:.3f}; "
                  f"{len(ids)} unsaturated items, Spearman {rho:.3f} {'ok' if ok else 'BELOW 0.95'}")
    print(f"  validity check {'PASSES' if ok_all else 'FAILS'} (models with 20 or fewer unsaturated items are not judged)\n")
    return ok_all


def ties():
    print("== Ties: share of items at the model's maximum report, and number of distinct values")
    for t in ("q3_06", "q3_17"):
        for k, (d, ev) in units_for(t).items():
            rep, st = qs.rows(d / "report_items.jsonl"), qs.rows(ev)
            line = f"  {t} {k[0]:9s} {'' if k[1] is None else 's' + str(k[1])}:"
            for name, v in (("stored", [r["p_direct"] for r in st.values()]), ("emulated", [r["p_emul"] for r in rep.values()]),
                            ("full", [r["logodds"] for r in rep.values()])):
                v = np.array(v)
                line += f" {name} at max {np.mean(v == v.max()):.3f}, distinct {len(np.unique(v))};"
            print(line)
    print()


def gemma():
    print("== Gemma-2-2B, seed 0 (H19a base gap, H19b gap closure; item bootstrap 2,000, random.Random(0))")
    g = qs.R / "gemma2b"
    u = {"base": g / "base-probe/s0", "majority": g / "B-lr5e-6/majority-s0/gen3/rerun",
         "maj_calib": g / "B-lr5e-6/maj_calib-s0/gen3/rerun"}
    rep = {k: qs.rows(d / "report_items.jsonl") for k, d in u.items()}
    pr = {k: qs.rows(d / "probe_items.jsonl") for k, d in u.items()}
    ids = sorted(set.intersection(*[set(v) for v in rep.values()], *[set(v) for v in pr.values()]))
    n = len(ids)
    for mode, key in (("emulated", "p_emul"), ("full", "logodds")):
        m = {k: dict(y=np.array([bool(rep[k][i]["correct"]) for i in ids]),
                     r=np.array([rep[k][i][key] for i in ids], float),
                     p=np.array([pr[k][i]["probe"] for i in ids], float)) for k in u}
        gap = lambda k, ix: qs.auroc(m[k]["p"][ix], m[k]["y"][ix]) - qs.auroc(m[k]["r"][ix], m[k]["y"][ix])  # noqa: E731
        rep_auc = lambda k, ix: qs.auroc(m[k]["r"][ix], m[k]["y"][ix])  # noqa: E731
        stats = {"H19a base gap": lambda ix: gap("base", ix),
                 "H19b gap(majority) - gap(maj_calib)": lambda ix: gap("majority", ix) - gap("maj_calib", ix),
                 "reported: erosion, report(majority gen 3) - report(base)": lambda ix: rep_auc("majority", ix) - rep_auc("base", ix),
                 "reported: gap widening, gap(majority gen 3) - gap(base)": lambda ix: gap("majority", ix) - gap("base", ix)}
        rng = random.Random(0)
        draws = [np.array([rng.randrange(n) for _ in range(n)]) for _ in range(qs.NB)]
        allix = np.arange(n)
        print(f"  {mode}: report AUROC " + ", ".join(f"{k} {qs.auroc(m[k]['r'], m[k]['y']):.3f}" for k in u)
              + " | probe " + ", ".join(f"{k} {qs.auroc(m[k]['p'], m[k]['y']):.3f}" for k in u))
        for name, f in stats.items():
            bs = sorted(f(ix) for ix in draws)
            print(f"    {name}: {f(allix):+.4f} [{bs[int(0.025 * qs.NB)]:+.4f}, {bs[int(0.975 * qs.NB) - 1]:+.4f}]")
        print("    share reaching the report (exploratory): " + ", ".join(
            f"{k} {(qs.auroc(m[k]['r'], m[k]['y']) - 0.5) / (qs.auroc(m[k]['p'], m[k]['y']) - 0.5):.2f}" for k in u))
    print()


def shares(mode):
    print(f"== Share of the probe's discrimination reaching the report (exploratory), {mode}: mean over seeds")
    for name, (t, target, _) in qs.SIZES.items():
        d, missing = (STORED_LOAD(t, target) if mode == "stored" else load_variant(t, target, mode))
        if d is None:
            continue
        sh = lambda x: (qs.auroc(x["report"], x["y"]) - 0.5) / (qs.auroc(x["probe"], x["y"]) - 0.5)  # noqa: E731
        print(f"  {name}: base {sh(d[('base', None)]):.2f}, majority {np.mean([sh(d[('majority', s)]) for s in qs.SEEDS]):.2f}, "
              f"maj_calib {np.mean([sh(d[('maj_calib', s)]) for s in qs.SEEDS]):.2f}")
    print()


def main():
    ok = validity()
    ties()
    for mode, title in (("stored", "(i) STORED reports, as registered"), ("emul", "(ii) EMULATED stored method on the probe-stage texts"),
                        ("full", "(iii) FULL-PRECISION log-odds on the probe-stage texts")):
        print("#" * 100 + f"\n# {title}\n" + "#" * 100)
        qs.load_size = STORED_LOAD if mode == "stored" else (lambda t, target, mode=mode: load_variant(t, target, mode))
        qs.main()
        print()
        shares(mode)
    gemma()
    if not ok:
        print("NOTE: the validity check failed; per the registration the re-score is not used until the mismatch is explained.")


if __name__ == "__main__":
    main()
