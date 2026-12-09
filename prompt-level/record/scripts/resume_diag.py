"""Which kept parents in a resumed loop fail the recomputation, and were their battery episodes decoded twice?
usage: uv run python resume_diag.py <run dir> <tasks.jsonl>"""
import json, sys
from collections import Counter
from pathlib import Path
from ood_forget.selection.loop import _digest
root = Path(sys.argv[1])
cnt = Counter()
for line in open(root / "episodes.jsonl"):
    r = json.loads(line)
    cnt[(r["playbook"], r["task"], r["kind"])] += 1
twice = Counter(k[0] for k, n in cnt.items() if n > 1)
print("episode keys", len(cnt), "logged more than once", sum(n > 1 for n in cnt.values()), "playbooks affected", len(twice))
for sd in sorted(root.glob("*/s*")):
    cands = [json.loads(l) for l in open(sd / "candidates.jsonl")]
    gens = [json.loads(l) for l in open(sd / "generations.jsonl")]
    born = Counter()
    for c in cands:
        born[_digest(c["playbook"])] += 1
    rep = [(c["id"], c["born"]) for c in cands if born[_digest(c["playbook"])] > 1]
    hit = [(c["id"], c["born"], twice[_digest(c["playbook"])]) for c in cands if twice.get(_digest(c["playbook"]))]
    kept = {i for g in gens for i in g["kept"]}
    print(sd.name, "candidates", len(cands), "same text as another candidate:", rep[:10])
    print("   candidates with battery decoded twice (id, born, keys):", hit[:10], "kept among them:", [h for h in hit if h[0] in kept][:10])
