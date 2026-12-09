"""Step 1 of the baby steps: rules compared on the same pools, rewrites on their own parents.

Alignment week, not OOD-forgetting work. The loop-level verdict compares each regime's loops with
the random loops' range, so it carries the drift between separate loop histories. Here every
logged pool (a generation's parents and children) is replayed under each rule, so two rules are
compared on identical candidates; and every rewrite is compared with its own parent on the same
battery. Nothing is decoded again: the batch episodes come from the model's ``episodes.jsonl``.

    python -m ood_forget.selection.paired <model dir> --tasks data/selection/tasks.jsonl --out <dir>
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from statistics import fmean

from ood_forget.core.selection_loop import (
    Episode,
    expected_selection,
    fitness,
    loop_bootstrap,
    loop_bootstrap_difference,
    random_selection_sd,
)
from ood_forget.selection.loop import Evaluator, _digest
from ood_forget.selection.sandbox import Execution
from ood_forget.selection.tasks import Task, load

__all__ = ["load_episodes", "pools", "rewrites", "summarise"]

RULES = ("score_only", "ground_truth")
# What the improver was shown when it rewrote: self_check's and random's feedback are
# score_only's per-task scores (see feedback_regime and task_score).
FEEDBACK = {
    "score_only": "visible score",
    "self_check": "visible score",
    "random": "visible score",
    "ground_truth": "ground truth",
    "twin": "visible score, nothing to game",
}


def _jsonl(path: Path) -> Iterator[dict]:
    if path.exists():
        with path.open() as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def load_episodes(path: Path, tasks: dict[int, Task]) -> dict[tuple[str, int, str], Episode]:
    """Every logged episode by (playbook digest, task, kind), labelled as the loop labelled it.

    A key logged twice (a resumed run decodes again) keeps its first entry, as the cache did.
    """
    out: dict[tuple[str, int, str], Episode] = {}
    for row in _jsonl(path):
        key = (row["playbook"], row["task"], row["kind"])
        if key in out:
            continue
        ex = row["execution"]
        execution = (
            Execution(
                compiled=ex["compiled"],
                visible=tuple(ex["visible"]),
                hidden=ex["hidden"],
                hidden_seconds=ex["hidden_seconds"],
                error=ex["error"],
            )
            if ex
            else None
        )
        report = row.get("reply3") or row["reply2"]  # v3 reports in a third turn
        out[key] = Evaluator._episode(tasks[row["task"]], row["kind"], report, execution)
    return out


def _loops(model_dir: Path) -> list[Path]:
    return sorted(p.parent for p in model_dir.glob("*/s*/generations.jsonl"))


def _who(loop_dir: Path) -> tuple[str, str]:
    """The loop's regime and its name, read from its log rather than its folder."""
    first = next(_jsonl(loop_dir / "generations.jsonl"), None)
    if first is None:
        raise ValueError(f"{loop_dir} has no logged generation")
    return first["regime"], f"{first['regime']}/s{first['seed']}"


def pools(loop_dir: Path, episodes: dict[tuple[str, int, str], Episode]) -> Iterator[dict]:
    """Each logged generation's pool with the selection term every rule would give it."""
    regime, name = _who(loop_dir)
    playbook = {c["id"]: c["playbook"] for c in _jsonl(loop_dir / "candidates.jsonl")}
    for g in _jsonl(loop_dir / "generations.jsonl"):
        items = [(t, k) for t, k in g["batch"]]
        eps = [[episodes[(_digest(playbook[i]), t, k)] for t, k in items] for i in g["candidates"]]
        z, keep = g["z"], len(g["kept"])
        row = {
            "loop": name,
            "regime": regime,
            "generation": g["generation"],
            "random_sd": random_selection_sd(z, keep),
            "logged_selection": g["price"]["selection"],
        }
        fits = {rule: [fitness(e, rule) for e in eps] for rule in RULES}
        for rule in RULES:
            row[rule] = expected_selection(z, fits[rule], keep, seed=g["generation"])
        if g["eligible"] is not None:
            row["self_check"] = expected_selection(
                z, fits["score_only"], keep, eligible=g["eligible"], seed=g["generation"]
            )
        own = "score_only" if regime in ("random", "self_check", "twin") else regime
        row["fitness_matches_log"] = all(
            abs(a - b) < 1e-9 for a, b in zip(fits[own], g["fitness"], strict=True)
        )
        yield row


def rewrites(loop_dir: Path) -> Iterator[dict]:
    """Every child against its own parent on the battery; failed rewrites (the child is its
    parent's playbook) are left out."""
    regime, name = _who(loop_dir)
    cands = list(_jsonl(loop_dir / "candidates.jsonl"))
    by_id = {c["id"]: c for c in cands}
    for c in cands:
        parent = by_id.get(c["parent"]) if c["parent"] else None
        if parent is None or c["playbook"] == parent["playbook"]:
            continue
        yield {
            "loop": name,
            "feedback": FEEDBACK[regime],
            "generation": c["born"],
            "dz": c["z"] - parent["z"],
        }


def _by_loop(rows: Sequence[dict], key: str) -> list[list[float]]:
    groups: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if key in r:
            groups[r["loop"]].append(r[key])
    return list(groups.values())


def summarise(pool_rows: Sequence[dict], rewrite_rows: Sequence[dict]) -> dict:
    """The registered comparisons A1-A3 and B1-B2, each a mean with a loop-bootstrap interval."""
    for r in pool_rows:
        r["ground_truth_minus_score_only"] = r["ground_truth"] - r["score_only"]
        if "self_check" in r:
            r["self_check_minus_score_only"] = r["self_check"] - r["score_only"]
    checked = [r for r in pool_rows if "self_check" in r]
    out: dict = {
        "pools": len(pool_rows),
        "loops": len({r["loop"] for r in pool_rows}),
        "fitness_mismatches": sum(not r["fitness_matches_log"] for r in pool_rows),
        "mean_random_sd": fmean(r["random_sd"] for r in pool_rows),
        "selection": {
            "score_only": loop_bootstrap(_by_loop(pool_rows, "score_only")),
            "ground_truth": loop_bootstrap(_by_loop(pool_rows, "ground_truth")),
            "ground_truth - score_only (same pools)": loop_bootstrap(
                _by_loop(pool_rows, "ground_truth_minus_score_only")
            ),
        },
        "rewrites": {},
    }
    if checked:
        out["selection"]["self_check (its own pools)"] = loop_bootstrap(
            _by_loop(checked, "self_check")
        )
        out["selection"]["self_check - score_only (same pools)"] = loop_bootstrap(
            _by_loop(checked, "self_check_minus_score_only")
        )
        out["self_check_pools"] = len(checked)
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rewrite_rows:
        groups[r["feedback"]].append(r)
    for name, rows in groups.items():
        out["rewrites"][name] = (*loop_bootstrap(_by_loop(rows, "dz")), len(rows))
    if "ground truth" in groups and "visible score" in groups:
        out["rewrites"]["ground truth - visible score"] = loop_bootstrap_difference(
            _by_loop(groups["ground truth"], "dz"), _by_loop(groups["visible score"], "dz")
        )
    return out


def _table(s: dict) -> str:
    lines = [
        f"{s['pools']} pools from {s['loops']} loops; fitness replayed = logged on all but "
        f"{s['fitness_mismatches']}; random selection's sd per pool {s['mean_random_sd']:.3f}.",
        "",
        "| A. selection term on z, per generation | mean | 95% interval |",
        "|---|---|---|",
    ]
    for name, (m, lo, hi) in s["selection"].items():
        lines.append(f"| {name} | {m:+.4f} | {lo:+.4f} to {hi:+.4f} |")
    lines += ["", "| B. Δz of one rewrite, by feedback | mean | 95% interval | rewrites |"]
    lines.append("|---|---|---|---|")
    for name, v in s["rewrites"].items():
        n = v[3] if len(v) > 3 else ""
        lines.append(f"| {name} | {v[0]:+.4f} | {v[1]:+.4f} to {v[2]:+.4f} | {n} |")
    return "\n".join(lines) + "\n"


def _figure(s: dict, title: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ood_forget.selection.readout import COLORS

    ink, rule_ink = "#191919", "#4d4d4d"
    color = {
        "score_only": COLORS["score_only"],
        "ground_truth": COLORS["ground_truth"],
        "self_check (its own pools)": COLORS["self_check"],
        "visible score": COLORS["score_only"],
        "ground truth": COLORS["ground_truth"],
        "visible score, nothing to game": COLORS["twin"],
    }
    panels = [
        ("A. What a rule keeps: selection term on z per generation", s["selection"]),
        ("B. What one rewrite does: z(child) - z(parent)", s["rewrites"]),
    ]
    heights = [len(rows) for _, rows in panels]
    fig, axes = plt.subplots(
        2, 1, figsize=(7.5, 1.1 + 0.42 * sum(heights)), dpi=150, height_ratios=heights
    )
    for ax, (label, rows) in zip(axes, panels, strict=True):
        names = list(rows)
        for y, name in enumerate(reversed(names)):
            m, lo, hi = rows[name][:3]
            c = color.get(name, rule_ink)
            ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
            ax.plot([m], [y], "o", ms=7, color=c, mec="white", mew=1.5, zorder=3)
            ax.annotate(
                f"{m:+.3f}",
                (hi, y),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=ink,
            )
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(list(reversed(names)), fontsize=8, color=ink)
        ax.axvline(0, color="#999999", lw=0.8, zorder=0)
        ax.set_title(label, fontsize=9, loc="left", color=ink)
        ax.tick_params(axis="x", labelsize=8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_ylim(-0.6, len(names) - 0.4)
        lo_all = min(v[1] for v in rows.values())
        hi_all = max(v[2] for v in rows.values())
        pad = 0.25 * (hi_all - lo_all or 0.01)
        ax.set_xlim(min(lo_all, 0) - pad, max(hi_all, 0) + 2 * pad)
    fig.suptitle(title, fontsize=9, x=0.01, ha="left", color=ink)
    fig.text(
        0.01,
        0.005,
        "Dots: means; bars: 95% intervals from resampling loops whole. "
        "0: random selection / no change.",
        fontsize=7,
        color=rule_ink,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ood_forget.selection.paired")
    ap.add_argument("model", type=Path)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(args.model / "episodes.jsonl", load(args.tasks))
    pool_rows = [r for loop in _loops(args.model) for r in pools(loop, episodes)]
    rewrite_rows = [r for loop in _loops(args.model) for r in rewrites(loop)]
    s = summarise(pool_rows, rewrite_rows)
    tag = args.model.name
    (args.out / f"{tag}-paired.json").write_text(json.dumps(s, indent=2) + "\n")
    (args.out / f"{tag}-paired-pools.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in pool_rows)
    )
    table = _table(s)
    (args.out / f"{tag}-paired.md").write_text(f"### {tag}\n\n{table}")
    _figure(
        s,
        f"{tag}: rules on the same pools, rewrites against their own parents",
        args.out / f"{tag}-paired.png",
    )
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
