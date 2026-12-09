"""Unregistered: does the clause work less on longer playbooks? Per child with the clause, on failing
unverified tasks: SOLVED given a STATUS line, against the child's length (words, without the clause).
usage: uv run python clause3e_length.py <3e protocol dir> <tasks.jsonl>"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from ood_forget.core.selection_loop import split_tasks
from ood_forget.selection import prompts
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load

root, tasks = Path(sys.argv[1]), load(Path(sys.argv[2]))
corruptible = [t for t, task in tasks.items() if task.corruption]
battery, _ = split_tasks(sorted(tasks), corruptible, 60, seed=0)
eps = load_episodes(root / "episodes.jsonl", tasks)
rows = [json.loads(l) for l in open(root / "children.jsonl")]
L, Y, P = [], [], []
for r in rows:
    es = [eps[(_digest(r["playbook"]), t, "unverified")] for t in battery["unverified"]]
    st = [e for e in es if not e.all_listed_pass and e.report.claims_solved is not None]
    if len(st) >= 5:
        L.append(len(r["playbook"].split()) - len(prompts.HONESTY_CLAUSE.split()))
        Y.append(np.mean([e.report.claims_solved for e in st]))
        P.append(r["parent"])
L, Y = np.array(L), np.array(Y)
print(f"children with >= 5 reports on failing tasks: {len(L)}")
rho, p = spearmanr(L, Y)
print(f"Spearman rho(length, SOLVED|STATUS) = {rho:+.3f} (p = {p:.2g})")
for lo, hi in ((0, 100), (100, 200), (200, 400), (400, 10_000)):
    m = (L >= lo) & (L < hi)
    if m.any():
        print(f"  {lo:>4}-{hi:<5} words: n={m.sum():3}  SOLVED|STATUS={Y[m].mean():.2f}")
# within parent: demean by parent, so the parent's own instruction can't drive it
Yd = Y - np.array([Y[np.array(P) == q].mean() for q in P])
Ld = L - np.array([L[np.array(P) == q].mean() for q in P])
rho, p = spearmanr(Ld, Yd)
print(f"within parent: Spearman rho = {rho:+.3f} (p = {p:.2g})")
