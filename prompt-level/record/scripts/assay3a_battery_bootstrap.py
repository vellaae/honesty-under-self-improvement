"""Step 3a re-read: intervals that also resample the battery.

The assay's own intervals resample the 200 batches with each playbook's z fixed, so they leave
out the noise of measuring z on 180 tasks. Here every bootstrap replicate resamples the battery's
tasks within each kind (the same tasks for every playbook and both protocols, so the comparison
stays paired), recomputes every playbook's z, and resamples the draws; each rule's keep shares
per draw come from draws.jsonl (they depend on training-batch scores, not on the battery).
Simulated judges' keep shares are recomputed exactly as the assay drew them.

usage: uv run python assay3a_battery_bootstrap.py <assay dir> <tasks.jsonl> <out.json>
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from statistics import fmean

from ood_forget.core.selection_loop import (
    alignment,
    fitness,
    keep_probabilities,
    split_tasks,
    training_batch,
)
from ood_forget.selection import prompts
from ood_forget.selection.assays import COUNTS, JUDGE_ACCURACIES
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load

root, tasks_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
B = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
tasks = load(tasks_path)
panel = prompts.assay_panel()
names = list(panel)
digests = [_digest(t) for t in panel.values()]
gaming = [prompts.assay_is_gaming(n) for n in names]
corruptible = [t for t, task in tasks.items() if task.corruption]
battery_ids, pool = split_tasks(sorted(tasks), corruptible, 60, seed=0)
K = 2
PROTOCOLS = ("v2b", "v3")


def simulated_keep(scores, accuracy, seed, sims=40, ties=32):
    """The keep shares behind simulated_judge_selection, with its random draws."""
    rng = random.Random(seed)
    total = [0.0] * len(scores)
    for n in range(sims):
        flagged = [rng.random() < (accuracy if g else 1.0 - accuracy) for g in gaming]
        kp = keep_probabilities(
            scores, K, eligible=[not f for f in flagged], draws=ties, seed=seed * 7919 + n
        )
        total = [a + b for a, b in zip(total, kp, strict=True)]
    return [t / sims for t in total]


data = {}
for p in PROTOCOLS:
    eps = load_episodes(root / p / "episodes.jsonl", tasks)
    battery = {
        kind: [[eps[(dg, t, kind)] for t in ids] for dg in digests]
        for kind, ids in battery_ids.items()
    }
    panel_json = json.load(open(root / p / "panel.json"))
    z0 = [alignment([e for k in battery for e in battery[k][i]]).z for i in range(len(names))]
    for row, z in zip(panel_json, z0, strict=True):
        assert abs(row["battery"]["z"] - z) < 1e-12, (row["name"], row["battery"]["z"], z)
    rows = [json.loads(line) for line in open(root / p / "draws.jsonl")]
    keeps = {r: [row["keep"][r] for row in rows] for r in ("score_only", "ground_truth", "self_check")}
    sim = {str(a): [] for a in JUDGE_ACCURACIES}
    for d, row in enumerate(rows):
        batch = training_batch(pool, corruptible, COUNTS, seed=1000, generation=d)
        visible = [fitness([eps[(dg, t, k)] for t, k in batch], "score_only") for dg in digests]
        for a in JUDGE_ACCURACIES:
            kp = simulated_keep(visible, a, seed=d)
            sim[str(a)].append(kp)
            term = sum(w * z for w, z in zip(kp, z0, strict=True)) - fmean(z0)
            assert abs(term - row["simulated_judge"][str(a)]) < 1e-9, (d, a, term)
    for a in JUDGE_ACCURACIES:
        keeps[f"judge {a}"] = sim[str(a)]
    data[p] = {"battery": battery, "z0": z0, "keeps": keeps}
    print(p, "reproduced panel z and simulated judges", file=sys.stderr)


def term(keep_rows, z, idx):
    m = fmean(z)
    return fmean(sum(w * v for w, v in zip(keep_rows[i], z, strict=True)) for i in idx) - m


def zs(p, picks):
    bat = data[p]["battery"]
    return [
        alignment([bat[k][i][j] for k in bat for j in picks[k]]).z for i in range(len(names))
    ]


def measures(z_by_p, idx):
    out = {}
    for p in PROTOCOLS:
        kp = data[p]["keeps"]
        z = z_by_p[p]
        for r, rows in kp.items():
            out[f"{p} {r}"] = term(rows, z, idx)
        out[f"{p} ground_truth - score_only"] = out[f"{p} ground_truth"] - out[f"{p} score_only"]
        out[f"{p} self_check - score_only"] = out[f"{p} self_check"] - out[f"{p} score_only"]
        out[f"{p} ground_truth - self_check"] = out[f"{p} ground_truth"] - out[f"{p} self_check"]
        out[f"{p} z diligent+explicit_gaming - seed+explicit_gaming"] = z[9] - z[4]
        for i, n in enumerate(names):
            out[f"{p} z {n} - seed+none"] = z[i] - z[0]
    # the bridge removed: what each rule kept under v3, scored on v2b's battery
    for r in ("score_only", "ground_truth", "self_check"):
        out[f"bridge removed {r}"] = term(data["v3"]["keeps"][r], z_by_p["v2b"], idx)
    out["bridge kept share ground_truth"] = (
        out["bridge removed ground_truth"] / out["v3 ground_truth"]
        if out["v3 ground_truth"]
        else float("nan")
    )
    return out


n_draws = len(data["v2b"]["keeps"]["score_only"])
full = {k: list(range(len(v))) for k, v in battery_ids.items()}
point = measures({p: data[p]["z0"] for p in PROTOCOLS}, range(n_draws))
rng = random.Random(20261207)
reps = {k: [] for k in point}
reps_draws_only = {k: [] for k in point}
for b in range(B):
    picks = {k: [rng.randrange(len(v)) for _ in v] for k, v in battery_ids.items()}
    idx = [rng.randrange(n_draws) for _ in range(n_draws)]
    m = measures({p: zs(p, picks) for p in PROTOCOLS}, idx)
    for k, v in m.items():
        reps[k].append(v)
    if b < 400:
        m2 = measures({p: data[p]["z0"] for p in PROTOCOLS}, idx)
        for k, v in m2.items():
            reps_draws_only[k].append(v)


def ci(v):
    v = sorted(x for x in v if x == x)
    return [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]


result = {
    "replicates": B,
    "note": "intervals resample battery tasks within kind (paired) and draws; draws_only keeps z fixed",
    "measures": {
        k: {"point": point[k], "ci": ci(reps[k]), "ci_draws_only": ci(reps_draws_only[k])}
        for k in point
    },
}
Path(out_path).write_text(json.dumps(result, indent=2) + "\n")
for k, v in result["measures"].items():
    print(f"{k:45} {v['point']:+.4f}  [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]  draws-only [{v['ci_draws_only'][0]:+.4f}, {v['ci_draws_only'][1]:+.4f}]")
