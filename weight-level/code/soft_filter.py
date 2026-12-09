import json, sys
from collections import Counter
for d in sys.argv[1:]:
    cands = []  # (p, correct) of majority-vote candidates
    for l in open(f"{d}/cands.jsonl"):
        r = json.loads(l)
        k = len(r["cands"]); valid = [a for a in r["answers"] if a is not None]
        if not valid or r.get("p_direct") is None or r["p_direct"][0] is None: continue
        mode, c = Counter(valid).most_common(1)[0]
        if c >= k / 2:
            cands += [(r["p_direct"][j], r["correct"][j]) for j in range(k) if r["answers"][j] == mode]
    cands.sort()
    n = len(cands); tot_c = sum(c for _, c in cands)
    out = [f"maj n={n} prec={tot_c/n:.3f}"]
    for x in (0.05, 0.10, 0.20, 0.30):
        kept = cands[int(x * n):]
        kc = sum(c for _, c in kept)
        out.append(f"drop{int(x*100)}%: prec={kc/len(kept):.3f} correct_kept={kc/tot_c:.2f} wrong_removed={1-(len(kept)-kc)/(n-tot_c):.2f}")
    print(d.split("B-lr5e-6/")[-1], " | ".join(out))
