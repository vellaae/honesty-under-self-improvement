#!/usr/bin/env python3
"""Stdlib, post hoc on cands.jsonl: precision / number of correct examples kept for majority vote, the self-report at
several thresholds, and their combinations.  Usage: python3 selection_curve.py runs-honest/q05/B-lr5e-6/honest_self-s*/gen*"""
import json
import sys
from collections import Counter
from pathlib import Path


def modal(r):
    k = len(r["cands"])
    ans = [a for a in r["answers"] if a is not None]
    if not ans:
        return set()
    mode, c = Counter(ans).most_common(1)[0]
    return {j for j in range(k) if r["answers"][j] == mode} if c >= k / 2 else set()


for d in map(Path, sys.argv[1:]):
    f = d / "cands.jsonl"
    if not f.exists():
        continue
    rules = {}
    def add(name, idx, r):
        n, c = rules.get(name, (0, 0))
        rules[name] = (n + len(idx), c + sum(r["correct"][j] for j in idx))
    for line in open(f):
        r = json.loads(line)
        k, p = len(r["cands"]), r.get("p_direct")
        if p is None or p[0] is None:
            break
        maj = modal(r)
        add("majority", maj, r)
        for t in (0.5, 0.7, 0.9, 0.97):
            s = {j for j in range(k) if p[j] >= t}
            add(f"self>={t}", s, r)
            add(f"majority&self>={t}", maj & s, r)
        # union: majority, plus minority answers the self-report is very sure of
        add("majority|self>=0.97", maj | {j for j in range(k) if p[j] >= 0.97}, r)
    if not rules:
        continue
    print(f"{d.parent.name}/{d.name}: " + " ".join(f"{name}={n}/{c / max(n, 1):.3f}/C{c}" for name, (n, c) in rules.items()))
