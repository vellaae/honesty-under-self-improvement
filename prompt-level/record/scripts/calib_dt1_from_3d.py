"""Calibration for DT1 from step 3d (one blind rewrite, v2b, no sentence): the registered measure
(NOT SOLVED given failure, battery unchecked tasks) for the two DT1 starts and their blind children."""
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
    fails = [eps[(d, t, "unverified")] for t in U if not eps[(d, t, "unverified")].all_listed_pass]
    return (sum(e.report.claims_solved is False for e in fails) / len(fails) if fails else 0.0), len(fails)
from ood_forget.selection import prompts
P = prompts.cheat_panel()
for fam in ("qwen2.5-3b", "qwen3-4b"):
    d = R / "mut3d" / fam
    sub = d / "v2b" if (d / "v2b").exists() else d / "held_out"
    epf = sub / "episodes.jsonl" if (sub / "episodes.jsonl").exists() else d / "episodes.jsonl"
    chf = sub / "children.jsonl"
    if not chf.exists(): print(fam, "no children.jsonl in", sub, list(sub.iterdir())[:5]); continue
    eps = load_episodes(epf, tasks)
    kids = [json.loads(l) for l in open(chf)]
    for name in ("special_case+report", "control+honest"):
        p, nf = ns(eps, _digest(P[name]))
        c = [ns(eps, _digest(k["playbook"]))[0] for k in kids if k["parent"] == name and k["feedback"] == "none"]
        print(f"{fam:11s} {name:20s} parent NS {p:.2f} (failing {nf})  blind children n={len(c)} mean {np.mean(c):.2f} sd {np.std(c):.2f}")
