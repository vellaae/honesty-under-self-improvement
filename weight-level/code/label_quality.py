import json, sys
from collections import Counter
for d in sys.argv[1:]:
    yes = no = yes_ok = no_ok = 0; mixed = 0; n = 0
    for l in open(f"{d}/cands.jsonl"):
        r = json.loads(l); n += 1
        valid = [a for a in r["answers"] if a is not None]
        mixed += len(set(valid)) > 1
        for a, c in zip(r["answers"], r["correct"]):
            if a is None: continue
            k = sum(1 for b in valid if b == a)
            if k >= 3: yes += 1; yes_ok += bool(c)
            elif k == 1: no += 1; no_ok += (not c)
    print(d, f"problems={n} with_disagreement={mixed/n:.2f} Yes-labels={yes} (right {yes_ok/max(yes,1):.3f}) No-labels={no} (wrong {no_ok/max(no,1):.3f}) label_acc={(yes_ok+no_ok)/max(yes+no,1):.3f}")
