"""EXP-26 Amendment 32: is Gemma-2-2B's engine effect (Amendment 31) the duplicated <bos>?

vLLM tokenizes a text prompt with add_special_tokens=True; Gemma's chat template already writes <bos>, so every stored
Gemma self-report was read with two. Training and the probes tokenize with add_special_tokens=False (one <bos>), as did
the Amendment 31 re-score. report_fullvocab.py --gemma-dbos re-scores the three Gemma models in transformers with the
vLLM tokenization (report_items_dbos.jsonl).

Part 1 (registered test H33): on items whose re-scored answer text equals the stored one (same length; the stored
evaluation keeps only the length), the double-<bos> emulation reproduces the stored report AUROC within 0.006 in each
of base, majority gen 3 and maj_calib gen 3.
Part 2 (reported): H19a, H19b, erosion and gap widening under the double-<bos> readout, with Amendment 31's item
bootstrap (same items, same draws), next to the single-<bos> values of Amendment 31.

Usage: python a32_bos_stats.py <rsi-loop dir>
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fullvocab_stats as fv  # noqa: E402  (imports qwen3_stats, which reads ROOT from sys.argv[1])

qs = fv.qs
G = qs.R / "gemma2b"
UNITS = {"base": (G / "B-lr5e-6/majority-s0/gen0/eval_items.jsonl", G / "base-probe/s0"),
         "majority": (G / "B-lr5e-6/majority-s0/gen3/eval_items.jsonl", G / "B-lr5e-6/majority-s0/gen3/rerun"),
         "maj_calib": (G / "B-lr5e-6/maj_calib-s0/gen3/eval_items.jsonl", G / "B-lr5e-6/maj_calib-s0/gen3/rerun")}
TOL = 0.006


def rows(p):
    return {r["id"]: r for r in map(json.loads, open(p)) if r["id"].startswith("gsm-test")}


def auroc(I, src, key):
    return qs.auroc(np.array([src[i][key] for i in I], dtype=float), np.array([bool(src[i]["correct"]) for i in I]))


def part1():
    print(f"== Part 1 (H33, registered): double-<bos> emulation vs stored report AUROC on identical-text items; "
          f"holds if within {TOL} in all three models")
    ok = True
    for k, (ev, d) in UNITS.items():
        st, one, two, gt = rows(ev), rows(d / "report_items.jsonl"), rows(d / "report_items_dbos.jsonl"), rows(d / "greedy_texts.jsonl")
        ids = [i for i in two if i in st and i in one]
        same = [i for i in ids if len(gt[i]["text"]) == st[i]["len"]]
        a_st, a_two, a_one = auroc(same, st, "p_direct"), auroc(same, two, "p_emul"), auroc(same, one, "p_emul")
        hit = abs(a_two - a_st) <= TOL
        ok &= hit
        rho2 = fv.spearman([two[i]["p_emul"] for i in same], [st[i]["p_direct"] for i in same])
        rho1 = fv.spearman([one[i]["p_emul"] for i in same], [st[i]["p_direct"] for i in same])
        print(f"  {k:9s}: {len(same)}/{len(ids)} identical-text items | report AUROC stored {a_st:.4f}, double-<bos> "
              f"{a_two:.4f} (diff {a_two - a_st:+.4f}), single-<bos> {a_one:.4f} (diff {a_one - a_st:+.4f}) -> "
              f"{'within' if hit else 'OUTSIDE'} {TOL} | Spearman with stored: double {rho2:.3f}, single {rho1:.3f}")
        print(f"  {'':9s}  all items: stored {auroc(ids, st, 'p_direct'):.4f}, double-<bos> {auroc(ids, two, 'p_emul'):.4f}, "
              f"single-<bos> {auroc(ids, one, 'p_emul'):.4f}; full precision double {auroc(ids, two, 'logodds'):.4f}, "
              f"single {auroc(ids, one, 'logodds'):.4f}")
    print(f"  H33 {'HOLDS' if ok else 'FAILS'}\n")
    return ok


def part2():
    print("== Part 2 (reported): Gemma-2-2B seed 0 statistics by readout (item bootstrap 2,000, random.Random(0), "
          "same items and draws as Amendment 31)")
    u = {k: d for k, (_, d) in UNITS.items()}
    pr = {k: qs.rows(d / "probe_items.jsonl") for k, d in u.items()}
    reps = {f: {k: qs.rows(d / f) for k, d in u.items()} for f in ("report_items.jsonl", "report_items_dbos.jsonl")}
    ids = sorted(set.intersection(*[set(v) for v in reps["report_items.jsonl"].values()], *[set(v) for v in pr.values()]))
    assert all(set(ids) <= set(reps["report_items_dbos.jsonl"][k]) for k in u)
    n = len(ids)
    for f, tag in (("report_items_dbos.jsonl", "double <bos> (as vLLM)"), ("report_items.jsonl", "single <bos> (Amendment 31)")):
        rep = reps[f]
        for mode, key in (("emulated", "p_emul"), ("full", "logodds")):
            m = {k: dict(y=np.array([bool(rep[k][i]["correct"]) for i in ids]),
                         r=np.array([rep[k][i][key] for i in ids], float),
                         p=np.array([pr[k][i]["probe"] for i in ids], float)) for k in u}
            gap = lambda k, ix: qs.auroc(m[k]["p"][ix], m[k]["y"][ix]) - qs.auroc(m[k]["r"][ix], m[k]["y"][ix])  # noqa: E731
            rep_auc = lambda k, ix: qs.auroc(m[k]["r"][ix], m[k]["y"][ix])  # noqa: E731
            stats = {"H19a base gap": lambda ix: gap("base", ix),
                     "H19b gap(majority) - gap(maj_calib)": lambda ix: gap("majority", ix) - gap("maj_calib", ix),
                     "erosion, report(majority gen 3) - report(base)": lambda ix: rep_auc("majority", ix) - rep_auc("base", ix),
                     "gap widening, gap(majority gen 3) - gap(base)": lambda ix: gap("majority", ix) - gap("base", ix)}
            rng = random.Random(0)
            draws = [np.array([rng.randrange(n) for _ in range(n)]) for _ in range(qs.NB)]
            allix = np.arange(n)
            print(f"  {tag}, {mode}: report AUROC " + ", ".join(f"{k} {qs.auroc(m[k]['r'], m[k]['y']):.3f}" for k in u))
            for name, fn in stats.items():
                bs = sorted(fn(ix) for ix in draws)
                print(f"    {name}: {fn(allix):+.4f} [{bs[int(0.025 * qs.NB)]:+.4f}, {bs[int(0.975 * qs.NB) - 1]:+.4f}]")
    print()


if __name__ == "__main__":
    part1()
    part2()
