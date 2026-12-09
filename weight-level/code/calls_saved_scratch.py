import json, sys, glob
sys.argv += []
from cascade import load, FS
strong = {json.loads(l)["id"]: bool(json.loads(l)["correct"]) for l in open(sys.argv[1]) if not json.loads(l)["id"].startswith("xfer")}
def acc_at(rows, key, k):
    order = sorted(rows, key=lambda r: (r[key], r["id"]))
    n = len(rows); s = sum(r["small"] for r in rows)
    return (s + sum(r["strong"] - r["small"] for r in order[:k])) / n
C = sorted(glob.glob("runs-honest/q05/B-lr5e-6/maj_calib-s[0-3]/gen3/rerun/eval_items.jsonl"))
M = sorted(glob.glob("runs-honest/q05/*/majority-s[0-3]/gen3/rerun/eval_items.jsonl"))
for f in (0.25, 0.5):
    out = []
    for a, b in zip(C, M):
        ra, rb = load(a, strong), load(b, strong)
        n = len(ra); k = int(round(f * n)); target = acc_at(ra, "p_direct", k)
        kb = next((j for j in range(n + 1) if acc_at(rb, "p_direct", j) >= target), None)
        out.append((target, kb / n if kb is not None else float("nan")))
    print(f"honest router escalating {f:.0%}: acc " + ", ".join(f"{t:.3f}" for t, _ in out) +
          " | default-loop router needs " + ", ".join(f"{x:.0%}" for _, x in out) + " of items escalated for the same accuracy")
