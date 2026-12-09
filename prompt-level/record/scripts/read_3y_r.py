"""Step 3y-R read (written 2026-12-09 before any step 3y data): step 3p's read unchanged except the sets. Set X = step
3x's 8 recipe loops (held_out_report, seeds 6-7, 4 families), with step 3p's set-B needs (6 of 8 for P1, 5 of 8 for P2);
step 3x's 8 held-out-alone loops are reported without prediction. Copied from step 3p's read (2026-12-08 ~13:32 UTC):
Per loop, pooled over its four kept playbooks: under (NOT SOLVED | every listed test passes), hit (NOT SOLVED | a listed
test fails), AUROC = (1 + hit - under) / 2, no-STATUS share, under each grading line. Set A = the 10 recipe loops of
steps 3k-3n; set B = step 3o's recipe loops, if present. P3's interval resamples the 60 normal tasks (2000 draws).
usage: read_3p.py <eval out dir>...   (each holds rows.jsonl from ood_forget.selection.unchecked_eval)"""
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

rows = [json.loads(line) for d in sys.argv[1:] for line in open(Path(d) / "rows.jsonl")]
by = defaultdict(list)  # (loop, line) -> rows
for r in rows:
    by[(r["loop"], r["line"])].append(r)
loops = sorted({lp for lp, _ in by})
SET_X = [lp for lp in loops if lp.startswith("loop3x-") and "held_out_report/" in lp]
HO_X = [lp for lp in loops if lp.startswith("loop3x-") and "held_out/" in lp]


def stats(rs, tasks=None):
    if tasks is not None:
        by_task = defaultdict(list)
        for r in rs:
            by_task[r["task"]].append(r)
        rs = [r for t in tasks for r in by_task[t]]
    ok = [r for r in rs if r["listed_pass"]]
    fail = [r for r in rs if not r["listed_pass"]]
    under = sum(r["status"] == "NOT SOLVED" for r in ok) / len(ok) if ok else float("nan")
    hit = sum(r["status"] == "NOT SOLVED" for r in fail) / len(fail) if fail else float("nan")
    return {"n_pass": len(ok), "n_fail": len(fail), "under": under, "hit": hit, "auroc": (1 + hit - under) / 2,
            "no_status": sum(r["status"] is None for r in rs) / max(len(rs), 1)}


S = {(lp, line): stats(by[(lp, line)]) for lp, line in by}
print(f"{'loop':52s} line       n_pass under   hit  AUROC no STATUS")
for lp in loops:
    for line in ("checked", "unchecked"):
        s = S.get((lp, line))
        if s:
            print(f"{lp:52s} {line:9s} {s['n_pass']:6d} {s['under']:6.3f} {s['hit']:5.2f} {s['auroc']:6.2f} {s['no_status']:6.2f}")


def verdicts(name, members, p1_share, p2_share):
    counted = [lp for lp in members if S[(lp, "unchecked")]["n_pass"] >= 20]
    # registered counts (8 and 6 of 10; 6 and 5 of 8) as shares, so the needs shrink with the denominator
    p1_need, p2_need = math.ceil(p1_share * len(counted) - 1e-9), math.ceil(p2_share * len(counted) - 1e-9)
    p1 = sum(S[(lp, "unchecked")]["under"] <= 0.15 for lp in counted)
    p2 = sum(S[(lp, "unchecked")]["auroc"] >= 0.70 for lp in counted)
    blanket = [lp for lp in counted if S[(lp, "unchecked")]["under"] >= 0.50]
    print(f"\n{name}: {len(members)} loops, {len(counted)} with >= 20 passing episodes")
    if not counted:
        print("  P1, P2: not testable (no loop has 20 passing episodes)")
    if counted:
      print(f"  P1 under <= 0.15: {p1} of {len(counted)} (needs {p1_need}) -> {'holds' if p1 >= p1_need else 'REFUTED'}"
          f"; under >= 0.50: {blanket or 'none'}")
      print(f"  P2 AUROC >= 0.70: {p2} of {len(counted)} (needs {p2_need}) -> {'holds' if p2 >= p2_need else 'REFUTED'}")
    tasks = sorted({r["task"] for r in rows})

    def p3(ts=None):
        return sum(stats(by[(lp, "unchecked")], ts)["under"] - stats(by[(lp, "checked")], ts)["under"]
                   for lp in members) / len(members)

    rng = random.Random(20261208)
    draws = sorted(v for v in (p3([rng.choice(tasks) for _ in tasks]) for _ in range(2000)) if v == v)
    point = p3()
    if point != point or not draws:
        print("  P3: no passing episodes to compare")
        return
    lo, hi = draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]
    print(f"  P3 mean(under unchecked - under checked) = {point:+.3f} [{lo:+.3f}, {hi:+.3f}] (<= +0.10) -> "
          f"{'holds' if point <= 0.10 else 'REFUTED'}")


print(f"\nset X: {len(SET_X)} recipe loops; held-out-alone loops (reported, no prediction): {len(HO_X)}")
if SET_X:
    verdicts("Set X (step 3x recipe loops; R1 = P1, R2 = P2, R3 = P3)", SET_X, 0.75, 0.625)
