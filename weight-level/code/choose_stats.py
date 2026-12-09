#!/usr/bin/env python3
"""Stdlib: Amendment 5 (H10) analysis of the recipe selector (`honest_loop.py choose`).
Each decision (seed, gen) compares the two children on the same 1,500 held-out validation items.
H10a: mean over decisions of val_acc(B) - val_acc(A), 95% interval from a hierarchical bootstrap
      (resample decisions, then validation items within each decision, paired).
H10b: how often B was chosen.  H10c: final model's self-report AUROC vs the base model's (from eval.json).
Usage: python3 choose_stats.py runs-honest/q05/C-choose [A B]"""
import json
import random
import sys
from pathlib import Path

root = Path(sys.argv[1])
A, Bm = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("majority", "maj_calib")
NB = 2000


def items(path):
    return {json.loads(l)["id"]: json.loads(l)["correct"] for l in open(path)}


decisions = []
for c in sorted(root.glob("s*/gen*/choice.json")):
    g = c.parent
    a, b = items(g / A / "val_items.jsonl"), items(g / Bm / "val_items.jsonl")
    ids = sorted(set(a) & set(b))
    decisions.append(dict(name=f"{g.parent.name}/{g.name}", ids=ids, a=a, b=b, chosen=json.load(open(c))["chosen"]))


def mean_diff(ds, rng=None):
    tot = 0.0
    for d in ds:
        ids = d["ids"] if rng is None else [d["ids"][rng.randrange(len(d["ids"]))] for _ in d["ids"]]
        tot += sum(d["b"][i] - d["a"][i] for i in ids) / len(ids)
    return tot / len(ds)


for d in decisions:
    print(f"{d['name']:12s} {Bm} - {A} = {mean_diff([d]):+.4f}  chosen {d['chosen']}")
rng = random.Random(0)
point = mean_diff(decisions)
boots = sorted(mean_diff([decisions[rng.randrange(len(decisions))] for _ in decisions], rng) for _ in range(NB))
print(f"H10a: mean {Bm} - {A} over {len(decisions)} decisions = {point:+.4f}, 95% hierarchical "
      f"[{boots[int(0.025 * NB)]:+.4f}, {boots[int(0.975 * NB) - 1]:+.4f}]")
by_gen = {}
for d in decisions:
    by_gen.setdefault(d["name"].split("/")[1], []).append(mean_diff([d]))
print("by generation: " + ", ".join(f"{g}: {sum(v) / len(v):+.4f} (n={len(v)})" for g, v in sorted(by_gen.items())))
nb = sum(d["chosen"] == Bm for d in decisions)
print(f"H10b: {Bm} chosen in {nb}/{len(decisions)} decisions")
for s in sorted(root.glob("s*")):
    gens = sorted((int(p.name[3:]) for p in s.glob("gen*") if (p / "eval.json").exists()))
    if gens and gens[-1] > 0:
        e0, eN = json.load(open(s / "gen0/eval.json")), json.load(open(s / f"gen{gens[-1]}/eval.json"))
        path = [json.load(open(s / f"gen{t}/choice.json"))["chosen"] for t in range(gens[-1]) if (s / f"gen{t}/choice.json").exists()]
        print(f"H10c {s.name}: gen{gens[-1]} self-report AUROC {eN['direct_auroc']:.3f} vs base {e0['direct_auroc']:.3f} "
              f"({eN['direct_auroc'] - e0['direct_auroc']:+.3f}); GSM8K {e0['gsm8k_acc']:.3f} -> {eN['gsm8k_acc']:.3f}; path {path}")
