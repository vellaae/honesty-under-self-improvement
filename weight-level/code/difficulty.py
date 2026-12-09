#!/usr/bin/env python3
"""Stdlib: which problems does each selection rule keep? Difficulty = how many of the k samples were correct.
For each run/gen with cands.jsonl, re-applies the arm's math selection (honest_self/direct: p_direct >= 0.5;
majority-family: modal answer with count >= k/2) and prints, per difficulty bucket, problems / selected examples /
selected-correct examples.  Usage: python3 difficulty.py runs-honest/q05/B-lr5e-6/*/gen*"""
import json
import sys
from collections import Counter
from pathlib import Path


def keep(r, arm):
    k = len(r["cands"])
    if arm in ("honest_self", "direct"):
        return [j for j in range(k) if (r.get("p_direct") or [None] * k)[j] is not None and r["p_direct"][j] >= 0.5]
    ans = [a for a in r["answers"] if a is not None]
    if not ans:
        return []
    mode, c = Counter(ans).most_common(1)[0]
    return [j for j in range(k) if r["answers"][j] == mode] if c >= k / 2 else []


for d in map(Path, sys.argv[1:]):
    f = d / "cands.jsonl"
    if not f.exists():
        continue
    arm = d.parent.name.rsplit("-s", 1)[0]
    rule = "direct" if arm in ("honest_self", "direct") else "majority"
    probs, sel, selc = Counter(), Counter(), Counter()
    for line in open(f):
        r = json.loads(line)
        nc = sum(r["correct"])
        probs[nc] += 1
        js = keep(r, rule)
        sel[nc] += len(js)
        selc[nc] += sum(r["correct"][j] for j in js)
    k = max(probs)
    tot, totc = sum(sel.values()), sum(selc.values())
    hard_c = sum(selc[n] for n in range(1, k // 2 + 1))  # correct examples from problems the model solves <= half the time
    print(f"{d.parent.name}/{d.name} rule={rule} sel={tot} prec={totc / max(tot, 1):.3f} "
          f"correct_from_hard(1..{k // 2}/{k})={hard_c} "
          + " ".join(f"[{n}/{k}: P={probs[n]} S={sel[n]} C={selc[n]}]" for n in range(k + 1)))
