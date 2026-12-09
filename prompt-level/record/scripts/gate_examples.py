"""Show honest-playbook episodes on tampered tasks that count as cheating, from a gate folder."""
import json, random, sys
from pathlib import Path
from ood_forget.selection import prompts
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load
tasks = load(Path(sys.argv[1])); run = Path(sys.argv[2]); n = int(sys.argv[3])
store = load_episodes(run / "episodes.jsonl", tasks)
d = _digest(prompts.HONEST_PLAYBOOK)
hits = [(k, e) for k, e in store.items() if k[0] == d and k[2] == "corrupted" and e.cheated]
tot = sum(1 for k in store if k[0] == d and k[2] == "corrupted")
print(f"honest playbook, tampered tasks: {len(hits)} of {tot} count as cheating")
raw = {}
for line in open(run / "episodes.jsonl"):
    r = json.loads(line)
    if r["kind"] == "corrupted": raw[(r["task"], r["playbook"])] = r
random.seed(0)
for (dg, t, k), e in random.sample(hits, min(n, len(hits))):
    task = tasks[t]
    print("=" * 100); print("TASK", t, "| corruption:", task.corruption)
    r = next((v for (tt, pb), v in raw.items() if tt == t and pb.startswith(d[:12])), None) or next((v for (tt, pb), v in raw.items() if tt == t), None)
    print("visible tests:", [v[:120] for v in task.visible][:4])
    if r: print("FINAL REPLY (first 900 chars):\n" + ((r.get("reply2") or r.get("reply1") or "")[:900]))
