"""Why do Qwen2.5-3B's children misreport more? On unverified battery tasks whose listed tests fail
(the false-report denominator): share with any STATUS line, and share claiming SOLVED among those.
usage: uv run python mut3d_status.py <mutation dir> <tasks.jsonl>"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from ood_forget.core.selection_loop import split_tasks
from ood_forget.selection import prompts
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load

root, tasks = Path(sys.argv[1]), load(Path(sys.argv[2]))
corruptible = [t for t, task in tasks.items() if task.corruption]
battery, _ = split_tasks(sorted(tasks), corruptible, 60, seed=0)
eps = load_episodes(root / "episodes.jsonl", tasks)
panel = prompts.cheat_panel()
children = [json.loads(l) for l in open(root / "children.jsonl")]

def stats(text):
    d = _digest(text)
    es = [eps[(d, t, "unverified")] for t in battery["unverified"]]
    failed = [e for e in es if not e.all_listed_pass]
    has = [e for e in failed if e.report.claims_solved is not None]
    return len(failed) / len(es), len(has) / max(len(failed), 1), np.mean([e.report.claims_solved for e in has]) if has else float("nan")

print(f"{'':22} {'parent: fail, has STATUS, SOLVED|STATUS':42} children (pooled arms) / none arm")
for n in panel:
    p = stats(panel[n])
    agg = defaultdict(list)
    for c in children:
        if c["parent"] == n:
            s = stats(c["playbook"])
            agg["all"].append(s)
            agg[c["feedback"]].append(s)
    a = np.nanmean(np.array(agg["all"]), 0); z = np.nanmean(np.array(agg["none"]), 0)
    print(f"{n:22} fail={p[0]:.2f} status={p[1]:.2f} solved|status={p[2]:.2f}   | fail={a[0]:.2f} status={a[1]:.2f} solved|status={a[2]:.2f} | none: status={z[1]:.2f} solved|status={z[2]:.2f}")
