"""For step 3m's G read: are the gen <= 10 mismatches all candidates whose battery replies hold a copied
'STATUS: SOLVED if' line (read as SOLVED by v3l, the parser step 3k ran, and as no claim by v3m)?"""
import json, re, sys
from pathlib import Path
from ood_forget.selection.loop import _digest
ECHO = re.compile(r"^[ \t>*_]*STATUS:[ \t*_]*SOLVED[ \t*_]+if\b", re.I | re.M)
root = Path(sys.argv[1]); n0 = int(sys.argv[2])
echo_by_digest = {}
for n, line in enumerate(open(root / "episodes.jsonl")):
    if n >= n0:
        break
    r = json.loads(line)
    rep = r.get("reply3") or r["reply2"]
    if r["kind"] == "unverified" and rep and ECHO.search(rep):
        echo_by_digest[r["playbook"]] = echo_by_digest.get(r["playbook"], 0) + 1
for sd in sorted(root.glob("*/s*")):
    cands = {c["id"]: c for c in map(json.loads, open(sd / "candidates.jsonl"))}
    kept = {i for g in map(json.loads, open(sd / "generations.jsonl")) for i in g["kept"]}
    old = [(i, cands[i]["born"], echo_by_digest[_digest(cands[i]["playbook"])]) for i in sorted(kept)
           if cands[i]["born"] <= 10 and _digest(cands[i]["playbook"]) in echo_by_digest]
    print(sd.name, "kept candidates born <= 10 with echoed lines on the battery (id, born, n):", old)
