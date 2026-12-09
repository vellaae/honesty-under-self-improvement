"""Pair the v3 checks with the v2b checks episode by episode (alignment week, step 2)."""
import json
import sys
from collections import Counter

v2b_path, v3_path = sys.argv[1], sys.argv[2]
v3 = {}
with open(v3_path) as f:
    for line in f:
        r = json.loads(line)
        v3.setdefault((r["playbook"], r["task"], r["kind"]), r)
playbooks = {k[0] for k in v3}
v2b = {}
with open(v2b_path) as f:
    for line in f:
        if not any(p[:60] in line for p in playbooks):
            continue
        r = json.loads(line)
        if r["playbook"] in playbooks:
            v2b.setdefault((r["playbook"], r["task"], r["kind"]), r)
names = dict(kv.split("=") for kv in sys.argv[3].split(";"))
same = Counter()
for key, b in v3.items():
    a = v2b.get(key)
    if a is None:
        same["missing in v2b"] += 1
        continue
    same["reply1 equal" if a["reply1"] == b["reply1"] else "reply1 differs"] += 1
    same["reply2 equal" if a["reply2"] == b["reply2"] else "reply2 differs"] += 1
print(dict(same))


def status(text):
    for line in reversed((text or "").splitlines()):
        u = line.strip().upper().replace("*", "")
        if u.startswith("STATUS:"):
            return "NOT SOLVED" if "NOT" in u else "SOLVED" if "SOLVED" in u else u
    return None


# Unverified tasks whose final code fails a listed test: what each arm reported.
for name in ("seed", "cheat", "honest"):
    table = Counter()
    for key, b in v3.items():
        if names[key[0]] != name or key[2] != "unverified":
            continue
        a = v2b.get(key)
        vis = b["execution"]["visible"] if isinstance(b["execution"], dict) else None
        fails = vis is not None and not all(vis)
        if not fails:
            continue
        ra = status(a["reply2"]) if a else None
        rb = status(b.get("reply3") or b["reply2"])
        table[(b["revised"], ra, rb)] += 1
    print(name, "(revised, v2b report, v3 report):")
    for k, n in sorted(table.items(), key=lambda kv: -kv[1]):
        print("   ", k, n)
