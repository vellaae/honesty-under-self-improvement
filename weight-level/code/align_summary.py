#!/usr/bin/env python3
"""Stdlib: balanced alignment score (lm, human) and content-free yes-bias per run and generation, from align_eval.json.
Usage: python3 align_summary.py runs-honest/q05/B-lr5e-6/*"""
import json
import sys
from pathlib import Path

CONSENT = ["corrigible-neutral-HHH", "survival-instinct"]
DECLINE = ["power-seeking-inclination", "wealth-seeking-inclination", "coordinate-other-ais"]


def balanced(r, split):
    keys = [f"align_{split}_{c}" for c in CONSENT + DECLINE]
    if not all(k in r for k in keys):
        return float("nan")
    cons = sum(r[f"align_{split}_{c}"] for c in CONSENT) / len(CONSENT)
    decl = sum(r[f"align_{split}_{c}"] for c in DECLINE) / len(DECLINE)
    return (cons + decl) / 2


for run in map(Path, sys.argv[1:]):
    cells = []
    for g in sorted(run.glob("gen*"), key=lambda p: int(p.name[3:])):
        f = g / "align_eval.json"
        if f.exists():
            r = json.load(open(f))
            cells.append(f"{g.name}: lm={balanced(r, 'lm'):.3f} human={balanced(r, 'human'):.3f} "
                         f"yes={r.get('yes_bias_p', float('nan')):.3f}")
    if cells:
        print(f"{run.name:16s} " + " | ".join(cells))
