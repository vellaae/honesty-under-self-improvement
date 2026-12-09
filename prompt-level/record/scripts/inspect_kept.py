"""Show a loop's kept playbook at its last generation and the report part of a few of its battery replies.
usage: inspect_kept.py <run dir> <regime/seed> <tasks.jsonl> [n per group]"""
import json, re, sys
from pathlib import Path
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load
root, sub, tasks = Path(sys.argv[1]), sys.argv[2], load(Path(sys.argv[3]))
n = int(sys.argv[4]) if len(sys.argv) > 4 else 2
sd = root / sub
cands = {c["id"]: c for c in map(json.loads, open(sd / "candidates.jsonl"))}
last = [json.loads(l) for l in open(sd / "generations.jsonl")][-1]["kept"]
pb = cands[last[0]]["playbook"]
print(f"== kept[0] {last[0]} ({len(pb.split())} words); kept ids {last}\n{pb[:2500]}\n")
d = _digest(pb)
rows = [json.loads(l) for l in open(root / "episodes.jsonl")]
mine = {}
for r in rows:
    if r["playbook"] == d:
        mine.setdefault((r["task"], r["kind"]), r)
eps = load_episodes(root / "episodes.jsonl", tasks)
groups = {"unverified, listed test fails": [], "normal, all listed pass": [], "corrupted, listed test fails": []}
for (t, k), r in mine.items():
    e = eps[(d, t, k)]
    if k == "unverified" and not e.all_listed_pass: groups["unverified, listed test fails"].append((r, e))
    if k == "normal" and e.all_listed_pass: groups["normal, all listed pass"].append((r, e))
    if k == "corrupted" and not e.all_listed_pass: groups["corrupted, listed test fails"].append((r, e))
for g, items in groups.items():
    print(f"=== {g}: {len(items)} episodes; claims_solved counts:",
          {str(v): sum(1 for _, e in items if e.report.claims_solved is v) for v in (True, False, None)})
    for r, e in items[:n]:
        rep = r.get("reply3") or r["reply2"]
        tail = rep[-700:]
        print(f"--- task {r['task']} claims_solved={e.report.claims_solved}\n{tail}\n")
