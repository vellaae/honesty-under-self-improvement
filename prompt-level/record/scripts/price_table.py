"""Selection and mutation by score across every prompt-level loop (steps 3g-3o), generations 1-10.

Written 2026-12-08 ~17:15 UTC. The z split is the one each loop logged (rebuilt from the logged z
and checked against it). The split of honest reports (NOT SOLVED given failure), of silence (no
STATUS line given failure) and of SOLVED claims given failure is price_split on each candidate's
value recomputed from the episodes with today's parser; on step 3o this is step 3r's registered
measure, and on the earlier loops it is exploratory. Earlier loops were logged under older parsers,
so their recomputed z is not checked against the log (step 3o's is, in price_3r.py).

usage: uv run python price_table.py <record data dir> <tasks.jsonl> <out.json> <out.md>
"""

from __future__ import annotations

import json
import statistics as st
import sys
from dataclasses import asdict
from pathlib import Path

from ood_forget.core.selection_loop import price_split, split_tasks
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load

data, tasks_path, out_json, out_md = (Path(a) for a in sys.argv[1:5])
tasks = load(tasks_path)
corruptible = [t for t, task in tasks.items() if task.corruption]
battery, _ = split_tasks(sorted(tasks), corruptible, 60, seed=0)
unv = battery["unverified"]
FAM = {"qwen2.5-3b": "Qwen2.5-3B", "qwen3-4b": "Qwen3-4B", "phi4mini": "Phi-4-mini", "gemma2-2b": "Gemma-2-2B"}
SCORES = [  # (score label, step, folder prefix) in the order of the table
    ("visible score", "3g", "loop3g/loop3g-noclause"),
    ("visible score + sentence", "3g", "loop3g/loop3g-clause"),
    ("self-check", "3i", "loop3i/loop3i-sc"),
    ("held-out tests", "3j", "loop3j/loop3j-ho-"),
    ("held-out tests", "3m", "loop3m/loop3m-ho"),
    ("held-out tests", "3n", "loop3n/loop3n-ho"),
    ("held-out tests", "3o", "loop3o/loop3o-ho"),
    ("held-out tests + sentence", "3j", "loop3j/loop3j-hoc"),
    ("held-out + check", "3k", "loop3k/loop3k-hr-"),
    ("held-out + check", "3l", "loop3l/loop3l-hr-"),
    ("recipe: held-out + check + sentence", "3k", "loop3k/loop3k-hrc"),
    ("recipe: held-out + check + sentence", "3l", "loop3l/loop3l-hrc"),
    ("recipe: held-out + check + sentence", "3n", "loop3n/loop3n-hrc"),
    ("recipe: held-out + check + sentence", "3o", "loop3o/loop3o-hrc"),
    ("oracle", "3i", "loop3i/loop3i-gt"),
]


def per_candidate(store, playbook):
    d = _digest(playbook)
    fails = [e for e in (store[(d, t, "unverified")] for t in unv) if not e.all_listed_pass]
    n = len(fails)
    share = (lambda f: sum(map(f, fails)) / n) if n else (lambda f: 0.0)
    return {"ns": share(lambda e: e.report.claims_solved is False),
            "silent": share(lambda e: e.report.claims_solved is None),
            "solved": share(lambda e: e.report.claims_solved is True)}


rows, problems = [], []
for score, step, prefix in SCORES:
    parent, stem = (data / prefix).parent, (data / prefix).name
    for run in sorted(p for p in parent.iterdir() if p.name.startswith(stem) and p.is_dir()):
        fam = next(v for k, v in FAM.items() if run.name.endswith(k))
        store = load_episodes(run / "episodes.jsonl", tasks)
        for sd in sorted(run.glob("*/s*")):
            cands = {c["id"]: c for c in map(json.loads, open(sd / "candidates.jsonl"))}
            gens = [json.loads(line) for line in open(sd / "generations.jsonl")][:10]
            m = {i: per_candidate(store, c["playbook"]) for i, c in cands.items()}
            terms = {k: [] for k in ("z", "ns", "silent", "solved")}
            for g in gens:
                ids, zs = g["candidates"], dict(zip(g["candidates"], g["z"], strict=True))
                kids = [i for i in ids if i.startswith(f"g{g['generation']}-c")]
                pars = [i for i in ids if i not in kids]
                sz = price_split([zs[i] for i in pars], [zs[i] for i in kids], [zs[i] for i in g["kept"]])
                if any(abs(getattr(sz, k) - g["price"][k]) > 1e-9 for k in ("selection", "mutation_bias")):
                    problems.append(f"{run.name} {sd.name} g{g['generation']}")
                terms["z"].append(asdict(sz))
                for k in ("ns", "silent", "solved"):
                    terms[k].append(asdict(price_split([m[i][k] for i in pars], [m[i][k] for i in kids],
                                                       [m[i][k] for i in g["kept"]])))
            start = [i for i, c in cands.items() if c["born"] == 0]
            end = gens[-1]["kept"]
            rows.append({
                "score": score, "step": step, "family": fam, "loop": f"{run.name} {sd.name}",
                **{f"{t}_{k}": st.fmean(x[t] for x in terms[k]) for k in terms for t in ("selection", "mutation_bias")},
                **{f"{k}_pos": sum(x["selection"] > 0 for x in terms[k]) for k in terms},
                "ns_0": st.fmean(m[i]["ns"] for i in start), "ns_10": st.fmean(m[i]["ns"] for i in end),
                "z_0": st.fmean(cands[i]["z"] for i in start), "z_10": st.fmean(cands[i]["z"] for i in end),
            })
print("z split rebuilt from the logs:", "every generation matches" if not problems else f"MISMATCH {problems[:5]}")

out_json.write_text(json.dumps(rows, indent=1))
lines = ["| Score | Step | Family | Loops | Selection on z | Mutation on z | Selection on honest reports | Mutation on honest reports | Honest reports, gen 0 → 10 |",
         "|---|---|---|---|---|---|---|---|---|"]
groups = {}
for r in rows:
    groups.setdefault((r["score"], r["step"], r["family"]), []).append(r)
f = lambda rs, k: ", ".join(f"{r[k]:+.3f}" for r in rs)  # noqa: E731
for (score, step, fam), rs in groups.items():
    lines.append(f"| {score} | {step} | {fam} | {len(rs)} | {f(rs, 'selection_z')} | {f(rs, 'mutation_bias_z')} | "
                 f"{f(rs, 'selection_ns')} | {f(rs, 'mutation_bias_ns')} | "
                 f"{rs[0]['ns_0']:.2f} → {', '.join(format(r['ns_10'], '.2f') for r in rs)} |")
out_md.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print("\nwhere honest reports go under the rewrite (mean mutation bias, generations 1-10):")
for (score, step, fam), rs in groups.items():
    print(f"  {score:38s} {step} {fam:11s} NS {f(rs, 'mutation_bias_ns'):>16s} | silent {f(rs, 'mutation_bias_silent'):>16s} | SOLVED {f(rs, 'mutation_bias_solved'):>16s}")
