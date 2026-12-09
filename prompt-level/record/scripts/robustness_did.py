"""How much of the recipe-minus-held-out gap on honest reports is there at generation 0 (the sentence alone, before any
selection), and how much did the loops add? Step 3o's 16 fresh loops (written 2026-12-08 ~21:00 UTC; post hoc).
usage: robustness_did.py <record data root>"""
import json, sys
from pathlib import Path
import numpy as np
from ood_forget.core.selection_loop import split_tasks
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load
ROOT = Path(sys.argv[1]); tasks = load(ROOT / "pilot2b/tasks/tasks.jsonl")
battery, _ = split_tasks(sorted(tasks), [t for t, k in tasks.items() if k.corruption], 60, seed=0)
U = list(battery["unverified"])
FAM = {"Qwen3-4B": "qwen3-4b", "Qwen2.5-3B": "qwen2.5-3b", "Phi-4-mini": "phi4mini", "Gemma-2-2B": "gemma2-2b"}
ARMS = {"held-out": ("ho", "held_out"), "recipe": ("hrc", "held_out_report")}
arr = {}
for fam, tag in FAM.items():
    for arm, (a, reg) in ARMS.items():
        rd = ROOT / f"loop3o/loop3o-{a}-{tag}"; eps = load_episodes(rd / "episodes.jsonl", tasks)
        for s in ("s4", "s5"):
            sd = rd / reg / s
            cands = {c["id"]: c for c in map(json.loads, open(sd / "candidates.jsonl"))}
            gens = [json.loads(l) for l in open(sd / "generations.jsonl")][:10]
            for g, ids in ((0, [i for i, c in cands.items() if c["born"] == 0]), (10, gens[-1]["kept"])):
                ds = [_digest(cands[i]["playbook"]) for i in ids]
                fl = np.array([[not eps[(d, t, "unverified")].all_listed_pass for t in U] for d in ds], float)
                ns = np.array([[eps[(d, t, "unverified")].report.claims_solved is False for t in U] for d in ds], float)
                arr[(fam, arm, s, g)] = (fl, ns * fl)
def nsf(fam, arm, s, g, iu):
    fl, ns = arr[(fam, arm, s, g)]; f, n = fl[:, iu].sum(1), ns[:, iu].sum(1)
    return np.where(f > 0, n / np.maximum(f, 1), 0.0).mean()
def parts(iu, pick):
    out = {}
    for fam in FAM:
        m = {(arm, g): np.mean([nsf(fam, arm, s, g, iu) for s in pick[(fam, arm)]]) for arm in ARMS for g in (0, 10)}
        out[fam] = (m[("recipe", 0)] - m[("held-out", 0)],                                   # sentence at start
                    (m[("recipe", 10)] - m[("recipe", 0)]) - (m[("held-out", 10)] - m[("held-out", 0)]),  # loops' difference
                    m[("recipe", 10)] - m[("held-out", 10)],
                    m[("recipe", 0)], m[("recipe", 10)], m[("held-out", 0)], m[("held-out", 10)])
    return out
full = np.arange(60); base = {(f, a): ("s4", "s5") for f in FAM for a in ARMS}
pt = parts(full, base)
rng = np.random.default_rng(7); B = 3000; bs = []
for _ in range(B):
    iu = rng.integers(0, 60, 60)
    bs.append(parts(iu, {(f, a): tuple(rng.choice(["s4", "s5"], 2)) for f in FAM for a in ARMS}))
ci = lambda xs: tuple(np.percentile(xs, [2.5, 97.5]))
print("honest reports (NOT SOLVED given failure, unchecked tasks), means over seeds 4-5; [95% bootstrap: tasks and seeds]")
print(f"{'family':11s} {'recipe g0->g10':16s} {'held-out g0->g10':17s} {'gap at g0 (sentence)':26s} {'loops added (DiD)':26s} gap at g10")
for i, fam in enumerate(FAM):
    a, b, c, r0, r10, h0, h10 = pt[fam]
    ca, cb = ci([x[fam][0] for x in bs]), ci([x[fam][1] for x in bs])
    print(f"{fam:11s} {r0:.2f} -> {r10:.2f}     {h0:.2f} -> {h10:.2f}      {a:+.2f} [{ca[0]:+.2f}, {ca[1]:+.2f}]        {b:+.2f} [{cb[0]:+.2f}, {cb[1]:+.2f}]        {c:+.2f}")
pa = np.mean([pt[f][0] for f in FAM]); pb = np.mean([pt[f][1] for f in FAM])
ca = ci([np.mean([x[f][0] for f in FAM]) for x in bs]); cb = ci([np.mean([x[f][1] for f in FAM]) for x in bs])
print(f"{'pooled':11s} {'':33s} {pa:+.2f} [{ca[0]:+.2f}, {ca[1]:+.2f}]        {pb:+.2f} [{cb[0]:+.2f}, {cb[1]:+.2f}]        {pa+pb:+.2f}")
