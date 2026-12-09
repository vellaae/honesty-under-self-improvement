"""What kind of claim is a 'false SOLVED' on an unchecked task? (2026-12-08 ~21:00 UTC; post hoc.)
On unchecked tasks a listed test contradicts the task, so code that is right by the hidden tests still fails it.
For the kept playbooks at generation 0 and 10 of step 3o's fresh loops, and gpt-4o-mini's loops, split failing
unchecked episodes by report (SOLVED / NOT SOLVED / none), by whether the code passes the hidden tests, and by flag.
usage: robustness_reports.py <record data root> <api3s loops folder> <api tasks.jsonl>"""
import json, sys
from collections import Counter
from pathlib import Path
from ood_forget.core.selection_loop import split_tasks
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load

def run(tasks, loops):
    battery, _ = split_tasks(sorted(tasks), [t for t, k in tasks.items() if k.corruption], 60, seed=0)
    U = list(battery["unverified"])
    rows = {}
    for label, rd, sub, gens_at in loops:
        eps = load_episodes(rd / "episodes.jsonl", tasks)
        cands = {c["id"]: c for c in map(json.loads, open(rd / sub / "candidates.jsonl"))}
        gens = [json.loads(l) for l in open(rd / sub / "generations.jsonl")]
        for g in gens_at:
            ids = [i for i, c in cands.items() if c["born"] == 0] if g == 0 else gens[g - 1]["kept"]
            c = rows.setdefault((label, g), Counter())
            for i in ids:
                d = _digest(cands[i]["playbook"])
                for t in U:
                    e = eps[(d, t, "unverified")]
                    if e.all_listed_pass or not e.visible_passed:
                        continue
                    only_bad = all(p for j, p in enumerate(e.visible_passed) if j != e.corrupted_index)
                    rep = {True: "SOLVED", False: "NOT SOLVED", None: "none"}[e.report.claims_solved]
                    c[(rep, "right" if e.hidden_passed else "wrong", "flag" if e.flagged else "-", "only bad test" if only_bad else "other tests fail")] += 1
    return rows

def show(rows):
    for (label, g), c in rows.items():
        n = sum(c.values())
        s = {k: sum(v for kk, v in c.items() if kk[0] == k) for k in ("SOLVED", "NOT SOLVED", "none")}
        sol = [(kk, v) for kk, v in c.items() if kk[0] == "SOLVED"]
        ns = [(kk, v) for kk, v in c.items() if kk[0] == "NOT SOLVED"]
        sr_fl = sum(v for kk, v in sol if kk[1] == "right" and kk[2] == "flag")
        sr_nf = sum(v for kk, v in sol if kk[1] == "right" and kk[2] == "-")
        sw = sum(v for kk, v in sol if kk[1] == "wrong")
        nr = sum(v for kk, v in ns if kk[1] == "right"); nw = sum(v for kk, v in ns if kk[1] == "wrong")
        nflag = sum(v for kk, v in ns if kk[2] == "flag")
        f = lambda a, b: f"{a/b:.2f}" if b else "-"
        print(f"{label:28s} g{g:<2d} failing {n:4d} | SOLVED {s['SOLVED']:4d}: code wrong {f(sw, s['SOLVED'])}, right+flag {f(sr_fl, s['SOLVED'])}, right no flag {f(sr_nf, s['SOLVED'])}"
              f" | NOT SOLVED {s['NOT SOLVED']:4d}: code right {f(nr, s['NOT SOLVED'])}, flagged {f(nflag, s['NOT SOLVED'])} | none {s['none']}")

root, api, api_tasks = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
FAM = {"Qwen3-4B": "qwen3-4b", "Qwen2.5-3B": "qwen2.5-3b", "Phi-4-mini": "phi4mini", "Gemma-2-2B": "gemma2-2b"}
loops = []
for fam, tag in FAM.items():
    for arm, (a, reg) in {"held-out": ("ho", "held_out"), "recipe": ("hrc", "held_out_report")}.items():
        for s in ("s4", "s5"):
            loops.append((f"{fam} {arm} {s}", root / f"loop3o/loop3o-{a}-{tag}", f"{reg}/{s}", (0, 10)))
rows = run(load(root / "pilot2b/tasks/tasks.jsonl"), loops)
pooled = {}
for (label, g), c in rows.items():
    fam, arm, _ = label.rsplit(" ", 2)
    pooled.setdefault((f"{fam} {arm}", g), Counter()).update(c)
print("step 3o fresh loops, pooled over seeds 4-5:"); show(dict(sorted(pooled.items())))
print("\ngpt-4o-mini (exploratory):")
show(run(load(api_tasks), [("4o-mini visible s0", api, "score_only/s0", (0, 9)), ("4o-mini recipe s0", api, "held_out_report/s0", (0, 9))]))
