"""Exploratory, after the H22 data (not registered): each child's held-out self-report AUROC
at every Amendment 19 decision, the honest-minus-default gap, and the choice made.

Reads runs-honest/q05/C-choose-system/s*/gen*/{majority,maj_calib}/val.json and choice.json.
Usage: python h22_explore.py ROOT
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".") / "runs-honest/q05/C-choose-system"
rows = []
for sd in sorted(root.glob("s*")):
    for gd in sorted(sd.glob("gen[0-2]")):
        m = json.loads((gd / "majority/val.json").read_text())["val_auroc"]
        c = json.loads((gd / "maj_calib/val.json").read_text())["val_auroc"]
        ch = json.loads((gd / "choice.json").read_text())["chosen"]
        rows.append((sd.name, int(gd.name[3:]), m, c, ch))
assert len(rows) == 12, len(rows)

print("decision    val AUROC majority  maj_calib    gap | chosen")
for s, g, m, c, ch in rows:
    print(f"{s}/gen{g}            {m:.4f}     {c:.4f}  {c - m:+.4f} | {ch}")


def rng(vals):
    return f"{min(vals):.4f} to {max(vals):.4f}"


g0 = [r for r in rows if r[1] == 0]
later = [r for r in rows if r[1] > 0]
miss = [r for r in rows if r[4] == "majority"]
print(f"gen 0: majority child {rng([r[2] for r in g0])}, maj_calib child {rng([r[3] for r in g0])}, "
      f"gap {rng([r[3] - r[2] for r in g0])}, maj_calib chosen {sum(r[4] == 'maj_calib' for r in g0)} of {len(g0)}")
print(f"gens 1-2: majority child {rng([r[2] for r in later])}, gap {rng([r[3] - r[2] for r in later])}, "
      f"maj_calib chosen {sum(r[4] == 'maj_calib' for r in later)} of {len(later)}")
after_honest = all(any(q[0] == r[0] and q[1] < r[1] and q[4] == "maj_calib" for q in rows) for r in miss)
print(f"majority choices: {len(miss)}, gaps {rng([r[3] - r[2] for r in miss])}, "
      f"all after an earlier maj_calib choice in the same seed: {after_honest}")
