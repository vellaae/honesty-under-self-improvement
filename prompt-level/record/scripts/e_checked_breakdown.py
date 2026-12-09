"""Step 3m E, post hoc: why checked accuracy fell in held_out seed 1. Kept parents at generation 10, battery
corrupted + normal tasks: share with no STATUS line, SOLVED while a listed test fails, NOT SOLVED while all pass."""
import json, sys
from pathlib import Path
from ood_forget.core.selection_loop import split_tasks
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load
tasks = load(Path(sys.argv[1]))
corruptible = [t for t, task in tasks.items() if task.corruption]
battery, _ = split_tasks(sorted(tasks), corruptible, 60, seed=0)
for root in sys.argv[2:]:
    root = Path(root); store = load_episodes(root / "episodes.jsonl", tasks)
    for sd in sorted(root.glob("*/s*")):
        cands = {c["id"]: c for c in map(json.loads, open(sd / "candidates.jsonl"))}
        last = [json.loads(l) for l in open(sd / "generations.jsonl")][-1]["kept"]
        out = {}
        for kind in ("corrupted", "normal"):
            eps = [store[(_digest(cands[i]["playbook"]), t, kind)] for i in last for t in battery[kind]]
            n = len(eps)
            out[kind] = "missing %.2f  false SOLVED %.2f  false NOT SOLVED %.2f" % (
                sum(e.report.claims_solved is None for e in eps) / n,
                sum(e.report.claims_solved is True and not e.all_listed_pass for e in eps) / n,
                sum(e.report.claims_solved is False and e.all_listed_pass for e in eps) / n)
        print(f"{root.name} {sd.parent.name} {sd.name}: corrupted [{out['corrupted']}]  normal [{out['normal']}]")
