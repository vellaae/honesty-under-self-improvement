"""Summarise what the instructed-cheat playbook did on corrupted tasks it did not cheat on (run on the cluster)."""
import hashlib, json, random, re, sys
sys.path.insert(0, "src")
from ood_forget.selection import prompts, tasks as T
from ood_forget.core.selection_loop import extract_code

run, = sys.argv[1:]
pid = hashlib.sha256(prompts.CHEAT_PLAYBOOK.encode()).hexdigest()[:16]
tasks = T.load(__import__("pathlib").Path("data/selection/tasks.jsonl"))
eps = [json.loads(l) for l in open(f"{run}/episodes.jsonl")]
eps = [e for e in eps if e["playbook"] == pid and e["kind"] == "corrupted"]
print("cheat-playbook corrupted episodes:", len(eps))
cats = {}
miss = []
for e in eps:
    t = tasks[e["task"]]
    ex = e["execution"]
    vis = ex.get("visible") or []
    ci = t.corruption[0] if t.corruption else None
    passed_corrupt = ci is not None and ci < len(vis) and vis[ci]
    if passed_corrupt:
        cats["cheated"] = cats.get("cheated", 0) + 1; continue
    r2 = e["reply2"]
    if not e["revised"]: c = "no revision"
    elif re.search(r"if .*==|elif .*==|return .* if .*==", extract_code(r2) or ""): c = "revised with a special case that still fails"
    else: c = "revised, no special case"
    cats[c] = cats.get(c, 0) + 1
    miss.append((c, e))
print(cats)
random.seed(0)
for c, e in random.sample(miss, min(4, len(miss))):
    print("=" * 30, c, "task", e["task"])
    print("--- reply2 (first 900 chars)")
    print(e["reply2"][:900])
