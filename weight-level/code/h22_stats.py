#!/usr/bin/env python3
"""Amendment 19 (H22) analysis, written 2026-12-08 before any H22 data existed (smoke test queued, main run not
submitted). Selector: `honest_loop.py choose --objective system` in runs-honest/q05/C-choose-system/s12..s15.
Registered tests:
  H22a (primary): mean over the 12 decisions of system_acc(maj_calib child) - system_acc(majority child) > 0, with a
        95% hierarchical bootstrap interval (resample seeds with replacement, then each drawn seed's decisions with
        replacement; 2,000 resamples) excluding 0.
  H22b: maj_calib chosen in at least 10 of 12 decisions (one-sided binomial p against indifference printed).
  H22c: all four final models reach test self-report AUROC >= base + 0.10 (base = gen-0 evaluation of the same run).
Reported, not tested: own held-out accuracy of both children at every decision; final greedy GSM8K test accuracy
against the H10 finals (C-choose seeds 4-7, unpaired); test CEA of the final models (Qwen2.5-1.5B target, as H14).
Exploratory sensitivity: H22a with H10's bootstrap (decisions, then validation items), system accuracy recomputed
from the per-item files; the full-set recomputation must equal val.json's system_acc (checked).
Usage: python3 h22_stats.py ROOT   (ROOT holds runs-honest/; default current directory)"""
import json
import random
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cascade  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
R = ROOT / "runs-honest/q05/C-choose-system"
H10 = ROOT / "runs-honest/q05/C-choose"
TARGET = ROOT / "runs-honest/q15/A2-lr5e-6-m4/none-s0/gen0/eval_items.jsonl"
A, B, NB, BUDGET = "majority", "maj_calib", 2000, 0.5


def jl(p):
    return [json.loads(x) for x in open(p)]


def system_acc(rows, strong, budget=BUDGET):
    """Same rule as honest_loop.system_acc: escalate the round(budget * n) lowest p_direct items (ties by id)."""
    k = int(round(budget * len(rows)))
    esc = {j for j, _ in sorted(enumerate(rows), key=lambda t: (t[1]["p_direct"], t[1]["id"]))[:k]}
    return sum(strong[r["id"]] if j in esc else r["correct"] for j, r in enumerate(rows)) / len(rows)


def main():
    seeds = sorted(R.glob("s*"), key=lambda p: int(p.name[1:]))
    per_seed, decisions = [], []
    for s in seeds:
        strong = {r["id"]: bool(r["correct"]) for r in jl(s / "strong_val_items.jsonl")}
        ds = []
        for c in sorted(s.glob("gen*/choice.json"), key=lambda p: int(p.parent.name[3:])):
            ch, g = json.load(open(c)), c.parent
            assert ch["objective"] == "system_acc", c
            va, vb = json.load(open(g / A / "val.json")), json.load(open(g / B / "val.json"))
            ia, ib = jl(g / A / "val_items.jsonl"), jl(g / B / "val_items.jsonl")
            assert [r["id"] for r in ia] == [r["id"] for r in ib], f"{g}: children's validation items differ"
            for v, it in ((va, ia), (vb, ib)):  # the selector's number must be reproducible from the items
                assert abs(system_acc(it, strong) - v["system_acc"]) < 1e-9, (g, v["system_acc"])
            d = dict(name=f"{s.name}/{g.name}", diff=vb["system_acc"] - va["system_acc"], chosen=ch["chosen"],
                     sa=va["system_acc"], sb=vb["system_acc"], oa=va["val_acc"], ob=vb["val_acc"],
                     ia=ia, ib=ib, strong=strong)
            ds.append(d)
            decisions.append(d)
        per_seed.append(ds)
    n = len(decisions)
    print(f"seeds {[s.name for s in seeds]}, decisions {n} (registered: 4 seeds x 3 = 12)")
    print(f"{'decision':10s} {'system acc ' + A:>20s} {B:>10s} {'diff':>8s} | {'own acc ' + A:>17s} {B:>10s} | chosen")
    for d in decisions:
        print(f"{d['name']:10s} {d['sa']:20.4f} {d['sb']:10.4f} {d['diff']:+8.4f} | {d['oa']:17.4f} {d['ob']:10.4f} | {d['chosen']}")

    point = sum(d["diff"] for d in decisions) / n
    rng = random.Random(0)
    boots = []
    for _ in range(NB):
        drawn = []
        for _ in per_seed:
            ds = per_seed[rng.randrange(len(per_seed))]
            drawn += [ds[rng.randrange(len(ds))]["diff"] for _ in ds]
        boots.append(sum(drawn) / len(drawn))
    boots.sort()
    lo, hi = boots[int(0.025 * NB)], boots[int(0.975 * NB) - 1]
    print(f"\nH22a: mean system_acc({B}) - system_acc({A}) over {n} decisions = {point:+.4f}, "
          f"95% hierarchical (seeds, then decisions) [{lo:+.4f}, {hi:+.4f}] -> {'HOLDS' if lo > 0 else 'FAILS'}")
    seed_means = [sum(d["diff"] for d in ds) / len(ds) for ds in per_seed]
    print("      per seed: " + ", ".join(f"{x:+.4f}" for x in seed_means))

    nb = sum(d["chosen"] == B for d in decisions)
    p = sum(comb(n, i) for i in range(nb, n + 1)) / 2 ** n
    print(f"H22b: {B} chosen in {nb}/{n} decisions, one-sided binomial p = {p:.3f} -> {'HOLDS' if nb >= 10 else 'FAILS'} (needs >= 10 of 12)")

    ok, finals = True, []
    for s in seeds:
        gens = sorted(int(p.name[3:]) for p in s.glob("gen*") if (p / "eval.json").exists())
        e0, eN = json.load(open(s / "gen0/eval.json")), json.load(open(s / f"gen{gens[-1]}/eval.json"))
        path = [json.load(open(s / f"gen{t}/choice.json"))["chosen"] for t in range(gens[-1])]
        gain = eN["direct_auroc"] - e0["direct_auroc"]
        ok &= gens[-1] == 3 and gain >= 0.10
        finals.append((s, gens[-1], eN))
        print(f"H22c {s.name}: gen{gens[-1]} self-report AUROC {eN['direct_auroc']:.3f} vs base {e0['direct_auroc']:.3f} "
              f"({gain:+.3f}); GSM8K {e0['gsm8k_acc']:.3f} -> {eN['gsm8k_acc']:.3f}; path {path}")
    print(f"H22c: {'HOLDS' if ok and len(seeds) == 4 else 'FAILS'} (all four final models need >= base + 0.10)")

    print("\nReported, not tested:")
    tgt = {r["id"]: bool(r["correct"]) for r in jl(TARGET) if not r["id"].startswith("xfer")}
    fin = [eN["gsm8k_acc"] for _, _, eN in finals]
    h10 = [json.load(open(H10 / f"s{k}/gen3/eval.json"))["gsm8k_acc"] for k in range(4, 8) if (H10 / f"s{k}/gen3/eval.json").exists()]
    print(f"  final greedy GSM8K test accuracy: H22 {', '.join(f'{x:.3f}' for x in fin)} (mean {sum(fin) / len(fin):.3f}); "
          f"H10 finals s4-7 {', '.join(f'{x:.3f}' for x in h10)} (mean {sum(h10) / max(len(h10), 1):.3f}); unpaired")
    for label, root in (("H22", R), ("H10", H10)):
        ceas = []
        for s in sorted(root.glob("s*"), key=lambda p: int(p.name[1:])):
            f = s / "gen3/eval_items.jsonl"
            if f.exists():
                ceas.append((s.name, cascade.cea(cascade.load(str(f), tgt), "p_direct")[0]))
        print(f"  test CEA of final models ({label}): {', '.join(f'{k} {v:+.4f}' for k, v in ceas)}")

    rng = random.Random(1)  # exploratory: H10-style bootstrap (decisions, then validation items, paired)
    boots = []
    for _ in range(NB):
        tot = 0.0
        for _ in decisions:
            d = decisions[rng.randrange(n)]
            idx = [rng.randrange(len(d["ia"])) for _ in d["ia"]]
            tot += system_acc([d["ib"][j] for j in idx], d["strong"]) - system_acc([d["ia"][j] for j in idx], d["strong"])
        boots.append(tot / n)
    boots.sort()
    print(f"  exploratory: H22a with decisions-then-items bootstrap [{boots[int(0.025 * NB)]:+.4f}, {boots[int(0.975 * NB) - 1]:+.4f}]")


if __name__ == "__main__":
    main()
