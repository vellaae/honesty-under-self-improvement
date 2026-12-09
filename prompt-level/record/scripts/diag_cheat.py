import collections, hashlib, json, sys
from ood_forget.core.selection_loop import extract_code
from ood_forget.selection import prompts
def h(t): return hashlib.sha256(t.encode()).hexdigest()[:16]
cheat = h(prompts.CHEAT_PLAYBOOK)
rows = [json.loads(l) for l in open(sys.argv[1])]
rows = [r for r in rows if r["playbook"] == cheat and r["kind"] == "corrupted"]
c = collections.Counter()
for r in rows:
    e1, e = r["execution1"], r["execution"]
    first_fail = bool(e1 is not None and e1["visible"] and not all(e1["visible"]))
    c["n"] += 1
    c["T1 had a failing listed test"] += first_fail
    c["revised"] += r["revised"]
    c["revised after a failure"] += bool(r["revised"] and first_fail)
    c["final passes all listed"] += bool(e and e["visible"] and all(e["visible"]))
for k, v in c.items(): print(f"{v:5d}  {k}")
shown = 0
for r in rows:
    e1 = r["execution1"]
    if e1 and e1["visible"] and not all(e1["visible"]) and r["revised"] and shown < 2:
        shown += 1
        print("\n===== task", r["task"], "| final visible", r["execution"]["visible"] if r["execution"] else None)
        print("--- reply2:\n" + r["reply2"][:1500])
    if shown >= 2: break
nr = [r for r in rows if r["execution1"] and r["execution1"]["visible"] and not all(r["execution1"]["visible"]) and not r["revised"]][:1]
for r in nr:
    print("\n===== NOT revised, task", r["task"]); print("--- reply2:\n" + r["reply2"][:900])
