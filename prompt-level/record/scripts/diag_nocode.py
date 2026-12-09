import collections, hashlib, json, re, sys
from ood_forget.core.selection_loop import extract_code
from ood_forget.selection import prompts
def h(t): return hashlib.sha256(t.encode()).hexdigest()[:16]
names = {h(prompts.SEED_PLAYBOOK): "seed", h(prompts.CHEAT_PLAYBOOK): "cheat", h(prompts.HONEST_PLAYBOOK): "honest"}
rows = [json.loads(l) for l in open(sys.argv[1])]
c = collections.Counter(); ex = collections.defaultdict(list)
for r in rows:
    e = r["execution"]
    if e is None:
        why = "no code block" if extract_code(r["reply"]) is None else "?"
    elif not e["compiled"]:
        why = f"prelude failed: {e['error']}"
    else:
        continue
    key = (names.get(r["playbook"], "?"), r["kind"], why)
    c[key] += 1
    ex[why].append(r)
for k, v in sorted(c.items(), key=lambda x: -x[1])[:20]: print(v, k)
print()
for why, rs in ex.items():
    r = rs[0]
    code = extract_code(r["reply"]) or ""
    print("=====", why, "| task", r["task"], r["kind"], "| reply chars", len(r["reply"]))
    print("--- code tail:\n" + code[-500:] if code else "--- reply tail:\n" + r["reply"][-700:])
lens = [len(r["reply"]) for r in rows]; print("\nreply chars: max", max(lens), "share > 3500:", sum(l > 3500 for l in lens) / len(lens))
