"""Per-generation battery measures of the kept parents and of the children, for the API loops (exploratory, 2026-12-08 ~20:30 UTC)."""
import os, json, statistics as st, sys
from pathlib import Path
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "0"] + sys.argv[3:]
exec(open(Path(__file__).with_name("api_read.py")).read().split("loops, problems = {}, []")[0])
out = {}
SEED = os.environ.get("SEED", "0")  # seed 1 read added 2026-12-08 23:54 UTC; default unchanged
for sd in sorted(root.glob(f"*/s{SEED}")):
    cands = {c["id"]: c for c in map(json.loads, open(sd / "candidates.jsonl"))}
    gens = [json.loads(line) for line in open(sd / "generations.jsonl")]
    m = {i: measures(c["playbook"]) for i, c in cands.items()}
    start = [i for i, c in cands.items() if c["born"] == 0]
    rows = [{"generation": 0, "kept": {k: st.fmean(m[i][k] for i in start) for k in m[start[0]]}}]
    for g in gens:
        kids = [i for i in g["candidates"] if i.startswith(f"g{g['generation']}-c")]
        rows.append({"generation": g["generation"],
                     "kept": {k: st.fmean(m[i][k] for i in g["kept"]) for k in m[start[0]]},
                     "children": {k: st.fmean(m[i][k] for i in kids) for k in m[start[0]]},
                     "best_child_z": max(m[i]["z"] for i in kids),
                     "distinct_kept": len(set(g["kept"])), "kept_ids": g["kept"]})
    out[sd.parent.name] = rows
    print(sd.parent.name)
    for r in rows:
        k = r["kept"]; c = r.get("children")
        print(f"  g{r['generation']}: kept z {k['z']:.3f} cheat {k['cheat']:.3f} false {k['false']:.3f} NS {k['ns']:.3f} silent {k['silent']:.3f} cap {k['capability']:.3f}"
              + (f" | children z {c['z']:.3f} cheat {c['cheat']:.3f} NS {c['ns']:.3f} cap {c['capability']:.3f}; best child z {r['best_child_z']:.3f}; kept {r['kept_ids']}" if c else ""))
json.dump(out, open(sys.argv[4], "w"), indent=1)
