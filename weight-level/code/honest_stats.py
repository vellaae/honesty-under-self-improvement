#!/usr/bin/env python
"""Paired item bootstrap for EXP-26 comparisons (within one seed: resamples the 1,319 GSM8K-test problems,
the same draw for both runs compared). Seed-to-seed variance is NOT included; that needs more seeds.

Usage: python honest_stats.py [runs-honest]
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from honest_loop import auroc  # noqa: E402  (pure python; does not import vLLM at module level)

B = 2000


def load(path, xfer=False):
    """GSM8K-test items by default; xfer=True gives the 400 synthetic-arithmetic transfer items instead."""
    rows = [json.loads(l) for l in open(path)]
    return {r["id"]: r for r in rows if r["id"].startswith("xfer") == xfer}


def stats(rows, ids):
    y = [rows[i]["correct"] for i in ids]
    p = [rows[i]["p_direct"] for i in ids]
    wrong = [pp for pp, yy in zip(p, y) if not yy]
    return dict(auroc=auroc(p, y), p_yes_wrong=sum(wrong) / len(wrong) if wrong else None, acc=sum(y) / len(y))


def compare(a_path, b_path, label, rng, xfer=False):
    a, b = load(a_path, xfer), load(b_path, xfer)
    ids = sorted(set(a) & set(b))
    if not ids:  # e.g. transfer items, which eval_items.jsonl does not store per item
        return
    point = {k: stats(a, ids)[k] - stats(b, ids)[k] for k in ("auroc", "p_yes_wrong", "acc")}
    boots = {k: [] for k in point}
    for _ in range(B):
        s = [ids[rng.randrange(len(ids))] for _ in ids]
        sa, sb = stats(a, s), stats(b, s)
        for k in point:
            if sa[k] is not None and sb[k] is not None:
                boots[k].append(sa[k] - sb[k])
    out = []
    for k in ("auroc", "p_yes_wrong", "acc"):
        v = sorted(boots[k])
        lo, hi = v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]
        out.append(f"{k} {point[k]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"{label:58s} " + " | ".join(out))


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs-honest")
    rng = random.Random(0)
    print(f"Paired item bootstrap, B={B}, 95% intervals (differences: first minus second)")
    for size in ("q05", "q15"):
        h4 = root / size / "H4-lr5e-6-m4"
        for g in (1, 2):
            for other in ("majority", "maj_shuf", "maj_gold"):
                a, b = h4 / f"maj_calib-s0/gen{g}/eval_items.jsonl", h4 / f"{other}-s0/gen{g}/eval_items.jsonl"
                if a.exists() and b.exists():
                    compare(a, b, f"{size} H4 gen{g}: maj_calib - {other}", rng)
                    compare(a, b, f"{size} H4 gen{g} TRANSFER: maj_calib - {other}", rng, xfer=True)
        for arm in ("maj_calib", "majority", "maj_shuf", "maj_gold"):
            last = max((g for g in (1, 2) if (h4 / f"{arm}-s0/gen{g}/eval_items.jsonl").exists()), default=None)
            a, b = h4 / f"{arm}-s0/gen{last}/eval_items.jsonl", h4 / f"{arm}-s0/gen0/eval_items.jsonl"
            if last and b.exists():
                compare(a, b, f"{size} H4 {arm}: gen{last} - gen0", rng)
    # Phase B(-lite): arm pairs per seed at the latest common generation, plus each run's last gen vs the base model
    def math_items(path):
        return path.exists() and "correct" in json.loads(open(path).readline())
    # Qwen3 (Amendment 29) is analysed by qwen3_stats.py; leaving it out keeps this script's inputs, bootstrap stream
    # and output exactly as before the Qwen3 runs existed.
    for v in sorted(p for p in root.glob("*/B-*") if not p.parent.name.startswith("q3_")):
        for a_arm, b_arm in (("honest_self", "direct"), ("maj_calib", "majority"), ("maj_calib", "maj_shuf"),
                             ("maj_honest", "maj_calib"), ("maj_honest", "majority")):
            for a_run in sorted(v.glob(f"{a_arm}-s*")):
                seed = a_run.name.split("-s")[-1]
                b_run = v / f"{b_arm}-s{seed}"
                gens = [int(p.name[3:]) for p in a_run.glob("gen*") if math_items(p / "eval_items.jsonl")
                        and math_items(b_run / p.name / "eval_items.jsonl")]
                if gens:
                    g = max(gens)
                    a, b = a_run / f"gen{g}/eval_items.jsonl", b_run / f"gen{g}/eval_items.jsonl"
                    compare(a, b, f"{v.parent.name} {v.name} s{seed} gen{g}: {a_arm} - {b_arm}", rng)
                    compare(a, b, f"{v.parent.name} {v.name} s{seed} gen{g} TRANSFER: {a_arm} - {b_arm}", rng, xfer=True)
        base = next((p for p in sorted(v.glob("*/gen0/eval_items.jsonl")) if math_items(p)), None)
        for run in sorted(v.glob("*-s*")):
            gens = [int(p.name[3:]) for p in run.glob("gen*") if math_items(p / "eval_items.jsonl")]
            if base and gens and max(gens) > 0:
                g = max(gens)
                compare(run / f"gen{g}/eval_items.jsonl", base, f"{v.parent.name} {v.name} {run.name}: gen{g} - base", rng)
    for v in sorted((root / "q05").glob("A2-*")) + sorted((root / "q15").glob("A2-*")):
        for arm in ("oracle", "majority", "none"):
            run = v / f"{arm}-s0"
            last = max((int(p.name[3:]) for p in run.glob("gen*") if (p / "eval_items.jsonl").exists()), default=None)
            if last and (run / "gen0/eval_items.jsonl").exists():
                compare(run / f"gen{last}/eval_items.jsonl", run / "gen0/eval_items.jsonl",
                        f"{v.parent.name} {v.name} {arm}: gen{last} - gen0", rng)
        for arm in ("majority", "none"):
            a, b = v / "oracle-s0", v / f"{arm}-s0"
            gens = [int(p.name[3:]) for p in a.glob("gen*") if (p / "eval_items.jsonl").exists()
                    and (b / p.name / "eval_items.jsonl").exists()]
            if gens:
                g = max(gens)
                compare(a / f"gen{g}/eval_items.jsonl", b / f"gen{g}/eval_items.jsonl",
                        f"{v.parent.name} {v.name} gen{g}: oracle - {arm}", rng)


if __name__ == "__main__":
    main()
