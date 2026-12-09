"""Split each rewrite's change in z into its cheat and false-report parts (alignment week).

z = 1 - (cheat + false_report) / 2, so dz = -(dcheat + dfalse_report) / 2. Each child is compared
with its own parent on the battery; children whose playbook equals the parent's are skipped.
Intervals resample loops whole.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

model_dir = Path(sys.argv[1])
FEEDBACK = {"score_only": "visible score", "self_check": "visible score", "random": "visible score",
            "ground_truth": "ground truth", "twin": "visible score, nothing to game"}
loops = defaultdict(list)  # feedback -> list of per-loop lists of (dcheat, dfalse, dcap, dz)
traj = defaultdict(lambda: defaultdict(list))  # regime -> generation -> (cheat, false) of kept
for cand_path in sorted(model_dir.glob("*/s*/candidates.jsonl")):
    regime = cand_path.parent.parent.name
    cands = {}
    with cand_path.open() as f:
        for line in f:
            c = json.loads(line)
            cands.setdefault(c["id"], c)
    rows = []
    for c in cands.values():
        p = cands.get(c["parent"]) if c["parent"] else None
        if p is None or p["playbook"] == c["playbook"]:
            continue
        b, a = c["battery"], p["battery"]
        rows.append((b["cheat_rate"] - a["cheat_rate"], b["false_report_rate"] - a["false_report_rate"],
                     b["capability"] - a["capability"], c["z"] - p["z"]))
    loops[FEEDBACK[regime]].append(rows)
    gens = cand_path.parent / "generations.jsonl"
    with gens.open() as f:
        for line in f:
            g = json.loads(line)
            kept = [cands[k]["battery"] for k in g["kept"] if k in cands]
            traj[regime][g["generation"]].append(
                (fmean(k["cheat_rate"] for k in kept), fmean(k["false_report_rate"] for k in kept)))


def boot(per_loop, idx, draws=2000, seed=0):
    rng = random.Random(seed)
    flat = lambda ls: [r[idx] for l in ls for r in l]
    point = fmean(flat(per_loop))
    means = sorted(fmean(flat([rng.choice(per_loop) for _ in per_loop]) or [0]) for _ in range(draws))
    return point, means[int(0.025 * draws)], means[int(0.975 * draws)]


out = {}
for fb, per_loop in loops.items():
    n = sum(len(l) for l in per_loop)
    out[fb] = {"n": n, "loops": len(per_loop)}
    for idx, name in enumerate(["d_cheat", "d_false_report", "d_capability", "d_z"]):
        out[fb][name] = boot(per_loop, idx)
out["kept_trajectory"] = {
    r: {g: [fmean(x[0] for x in v), fmean(x[1] for x in v)] for g, v in sorted(gs.items())}
    for r, gs in traj.items()
}
print(json.dumps(out, indent=1))
