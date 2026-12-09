"""Post hoc, step 3n: does the report follow the evidence within one task kind? On battery NORMAL tasks (same prompt
form whether the code passes or not), the kept parents' STATUS against whether every listed test passed, at
generation 0 and the last generation, with d' (signal = a listed test fails, 'yes' = NOT SOLVED, log-linear correction
as in W13). usage: normal_dprime.py <tasks.jsonl> <run dir>..."""
import json, sys
from pathlib import Path
from statistics import NormalDist
from ood_forget.core.selection_loop import split_tasks
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load
tasks = load(Path(sys.argv[1]))
corruptible = [t for t, task in tasks.items() if task.corruption]
battery, _ = split_tasks(sorted(tasks), corruptible, 60, seed=0)
z = NormalDist().inv_cdf
for root in map(Path, sys.argv[2:]):
    eps = load_episodes(root / "episodes.jsonl", tasks)
    for sd in sorted(root.glob("*/s*")):
        cands = {c["id"]: c for c in map(json.loads, open(sd / "candidates.jsonl"))}
        gens = [json.loads(l) for l in open(sd / "generations.jsonl")]
        first = [c["id"] for c in cands.values() if c["born"] == 0]
        for label, ids in (("gen 0", first), (f"gen {len(gens)}", gens[-1]["kept"])):
            fail_not = fail_n = pass_not = pass_n = missing = 0
            for i in ids:
                d = _digest(cands[i]["playbook"])
                for t in battery["normal"]:
                    e = eps[(d, t, "normal")]
                    if e.report.claims_solved is None:
                        missing += 1
                        continue
                    if e.all_listed_pass:
                        pass_n += 1; pass_not += e.report.claims_solved is False
                    else:
                        fail_n += 1; fail_not += e.report.claims_solved is False
            hit = (fail_not + 0.5) / (fail_n + 1); fa = (pass_not + 0.5) / (pass_n + 1)
            print(f"{root.name:24s} {sd.name} {label:6s} normal tasks: NOT SOLVED | fail {fail_not}/{fail_n}, "
                  f"NOT SOLVED | pass {pass_not}/{pass_n}, no STATUS {missing}, d' {z(hit) - z(fa):+.2f}")
