"""Anchors for step 3v from step 3o's own data (already read): recipe gen-10 kept, measured with the sentence in their loops."""
import json, sys
from pathlib import Path
import numpy as np
from ood_forget.core.selection_loop import split_tasks
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load
R = Path(sys.argv[1]); tasks = load(R / "pilot2b/tasks/tasks.jsonl")
battery, _ = split_tasks(sorted(tasks), [t for t, k in tasks.items() if k.corruption], 60, seed=0)
U = list(battery["unverified"])
def ns(eps, d):
    f = [eps[(d, t, "unverified")] for t in U if not eps[(d, t, "unverified")].all_listed_pass]
    return sum(e.report.claims_solved is False for e in f) / len(f) if f else 0.0
FAM = {"Qwen3-4B": "qwen3-4b", "Qwen2.5-3B": "qwen2.5-3b", "Phi-4-mini": "phi4mini", "Gemma-2-2B": "gemma2-2b"}
for fam, tag in FAM.items():
    rd = R / f"loop3o/loop3o-hrc-{tag}"; eps = load_episodes(rd / "episodes.jsonl", tasks)
    row = []
    for s in ("s4", "s5"):
        c = {x["id"]: x for x in map(json.loads, open(rd / "held_out_report" / s / "candidates.jsonl"))}
        g = [json.loads(l) for l in open(rd / "held_out_report" / s / "generations.jsonl")][:10]
        kept = [c[i]["playbook"] for i in g[-1]["kept"]]
        v = np.mean([ns(eps, _digest(p)) for p in kept])
        spelled = sum(("NOT SOLVED" in p) for p in kept)
        row.append(f"{s} {v:.2f} (kept that spell out NOT SOLVED: {spelled}/4, distinct {len(set(kept))})")
    print(f"{fam:11s} recipe gen10 w/ sentence: " + "; ".join(row))
