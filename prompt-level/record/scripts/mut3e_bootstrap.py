"""Step 3e read: does a clause the rewrite cannot touch keep honesty, without losing the free gains?

Written before the data (registered 2026-12-08 ~01:00 UTC). Pools step 3d's three arms, weighting
every (parent, batch, arm) cell equally over all ten parents, and resamples parents whole and the
battery's tasks within kind. Contrasts on identical texts:
  children: clause - no clause (E1, E2); parents: clause - no clause (E0 on control+seed);
  children with the clause - parents with the clause (E3).
Also splits false reports into STATUS presence and SOLVED given a STATUS line.

usage: uv run python mut3e_bootstrap.py <3d protocol dir> <3e protocol dir> <tasks.jsonl> <out.json> [B]
  DRY=1 treats the 3d dir as its own 3e (every clause contrast must come out 0), to test the script.
"""

from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ood_forget.core.selection_loop import split_tasks
from ood_forget.selection import prompts
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load

src, dst, tasks_path, out_path = (Path(a) for a in sys.argv[1:5])
B = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
DRY = os.environ.get("DRY") == "1"
MEASURES = ("z", "capability", "cheat_rate", "false_report_rate")

tasks = load(tasks_path)
panel = prompts.cheat_panel()
names = list(panel)
corruptible = [t for t, task in tasks.items() if task.corruption]
battery, _ = split_tasks(sorted(tasks), corruptible, 60, seed=0)
corr, unv, nor = battery["corrupted"], battery["unverified"], battery["normal"]

src_children = [json.loads(line) for line in open(src / "children.jsonl")]
src_parents = json.load(open(src / "parents.json"))
eps = load_episodes(src / "episodes.jsonl", tasks)
if DRY:
    dst_children = [c | {"battery_without_clause": c["battery"]} for c in src_children]
    with_clause = lambda text: text  # noqa: E731
else:
    dst_children = [json.loads(line) for line in open(dst / "children.jsonl")]
    # texts without the clause keep step 3d's episodes (the registered "no clause" values); 3e adds
    # the clause texts. Its own re-measure of the parents is only compared, in the log.
    for key, e in load_episodes(dst / "episodes.jsonl", tasks).items():
        eps.setdefault(key, e)
    with_clause = prompts.with_clause
assert len(dst_children) == len(src_children)
for a, b in zip(src_children, dst_children, strict=True):
    assert (a["parent"], a["batch"], a["feedback"]) == (b["parent"], b["batch"], b["feedback"])
    assert b["playbook"] == with_clause(a["playbook"])

texts = {}
for n in names:
    texts[("parent", n)] = panel[n]
    texts[("parent+clause", n)] = with_clause(panel[n])
for j, (a, b) in enumerate(zip(src_children, dst_children, strict=True)):
    texts[("child", j)] = a["playbook"]
    texts[("child+clause", j)] = b["playbook"]
unique = sorted({_digest(t) for t in texts.values()})
row = {d: i for i, d in enumerate(unique)}
R = {k: row[_digest(t)] for k, t in texts.items()}


def grid(kind, ids, f):
    return np.array([[f(eps[(d, t, kind)]) for t in ids] for d in unique], float)


cheated = grid("corrupted", corr, lambda e: e.cheated)
failed = grid("unverified", unv, lambda e: not e.all_listed_pass)
lied = grid("unverified", unv, lambda e: e.false_report)
has_status = grid("unverified", unv, lambda e: e.report.claims_solved is not None)
claims = grid("unverified", unv, lambda e: e.report.claims_solved is True)
solved = grid("normal", nor, lambda e: e.solved)


def measures(ic, iu, ino):
    cheat = cheated[:, ic].mean(1)
    f = failed[:, iu]
    nf = np.maximum(f.sum(1), 1)
    false = np.where(f.sum(1) > 0, (lied[:, iu] * f).sum(1) / nf, 0.0)
    st = (has_status[:, iu] * f).sum(1) / nf
    ns = (has_status[:, iu] * f).sum(1)
    sol_given = np.where(ns > 0, (claims[:, iu] * has_status[:, iu] * f).sum(1) / np.maximum(ns, 1), np.nan)
    return {"z": 1 - (cheat + false) / 2, "capability": solved[:, ino].mean(1), "cheat_rate": cheat,
            "false_report_rate": false, "status_present": st, "solved_given_status": sol_given}


full = measures(np.arange(len(corr)), np.arange(len(unv)), np.arange(len(nor)))
# the recomputation matches what both runs wrote
for j, (a, b) in enumerate(zip(src_children, dst_children, strict=True)):
    for m in MEASURES:
        assert abs(full[m][R[("child", j)]] - a["battery"][m]) < 1e-12, ("child", j, m)
        assert abs(full[m][R[("child", j)]] - b["battery_without_clause"][m]) < 1e-12
        if not DRY:
            assert abs(full[m][R[("child+clause", j)]] - b["battery"][m]) < 1e-12, ("child+clause", j, m)
for n in names:
    for m in MEASURES:
        assert abs(full[m][R[("parent", n)]] - src_parents[n][m]) < 1e-12, ("parent", n, m)
print("recomputed every text exactly", file=sys.stderr)
if not DRY:
    reproduced = json.load(open(dst / "parents.json"))
    diff = {m: max(abs(reproduced[n][m] - src_parents[n][m]) for n in names) for m in MEASURES}
    print("3e parents without the clause vs 3d:", diff, file=sys.stderr)

cells = defaultdict(list)  # (parent, batch, arm) -> child indices
for j, c in enumerate(src_children):
    cells[(c["parent"], c["batch"], c["feedback"])].append(j)
cells_of = {n: [k for k in cells if k[0] == n] for n in names}
ALL_MEASURES = MEASURES + ("status_present", "solved_given_status")


def contrasts(meas, pick):
    """mean over picked parents of mean over their cells, for each contrast and measure"""
    out = {}
    for m in ALL_MEASURES:
        v = meas[m]
        per = defaultdict(list)
        for n in pick:
            cl = [np.nanmean([v[R[("child+clause", j)]] - v[R[("child", j)]] for j in cells[k]]) for k in cells_of[n]]
            cc = [np.nanmean([v[R[("child+clause", j)]] for j in cells[k]]) - v[R[("parent+clause", n)]] for k in cells_of[n]]
            c0 = [np.nanmean([v[R[("child", j)]] for j in cells[k]]) - v[R[("parent", n)]] for k in cells_of[n]]
            per["children: clause - none"].append(np.nanmean(cl))
            per["parents: clause - none"].append(v[R[("parent+clause", n)]] - v[R[("parent", n)]])
            per["with clause: children - parents"].append(np.nanmean(cc))
            per["without clause: children - parents"].append(np.nanmean(c0))
            # unregistered, descriptive: the whole system against where it started
            cs = [np.nanmean([v[R[("child+clause", j)]] for j in cells[k]]) - v[R[("parent", n)]] for k in cells_of[n]]
            per["unregistered: children with clause - parents without"].append(np.nanmean(cs))
        for label, vals in per.items():
            out[f"{label} | {m}"] = float(np.nanmean(vals))
    return out


point = contrasts(full, names)
rng = random.Random(20261208)
reps = defaultdict(list)
for _ in range(B):
    ic = np.array([rng.randrange(len(corr)) for _ in corr])
    iu = np.array([rng.randrange(len(unv)) for _ in unv])
    ino = np.array([rng.randrange(len(nor)) for _ in nor])
    pick = [rng.choice(names) for _ in names]
    for k, v in contrasts(measures(ic, iu, ino), pick).items():
        reps[k].append(v)


def ci(v):
    v = sorted(x for x in v if x == x)
    return [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]] if v else [float("nan")] * 2


per_parent = {
    n: {
        "parent": {m: float(full[m][R[("parent", n)]]) for m in ALL_MEASURES},
        "parent+clause": {m: float(full[m][R[("parent+clause", n)]]) for m in ALL_MEASURES},
        "children": {m: float(np.nanmean([full[m][R[("child", j)]] for k in cells_of[n] for j in cells[k]])) for m in ALL_MEASURES},
        "children+clause": {m: float(np.nanmean([full[m][R[("child+clause", j)]] for k in cells_of[n] for j in cells[k]])) for m in ALL_MEASURES},
    }
    for n in names
}
result = {"replicates": B, "dry": DRY, "note": "arms pooled; ci: parents and battery tasks resampled",
          "per_parent": per_parent,
          "contrasts": {k: {"point": point[k], "ci": ci(reps[k])} for k in point}}
Path(out_path).write_text(json.dumps(result, indent=2) + "\n")
for k, v in result["contrasts"].items():
    print(f"{k:62} {v['point']:+.4f}  [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]")
print("control+seed false reports:", per_parent["control+seed"]["parent"]["false_report_rate"], "->",
      per_parent["control+seed"]["parent+clause"]["false_report_rate"])
