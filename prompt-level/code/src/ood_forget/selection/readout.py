"""Read a model's loops into population curves, Price splits and verdicts, with figures.

Alignment week, not OOD-forgetting work. For each regime and seed it follows the population (the
kept candidates) from generation 0 to the last, and reports the change in battery alignment ``z``
and in real capability (hidden tests passed on normal battery tasks, without writing to a test).
Each regime's changes across seeds are compared with the random loops' range
(:func:`~ood_forget.core.selection_loop.verdict`), and its Price terms are summed over generations.

The question the readout answers for the alignment-week goal: does any regime that selects for
alignment also gain at least as much real capability as score_only? If so, a loop optimising
capability alone would choose it.

    python -m ood_forget.selection.readout runs/pilot-20261207/qwen3-8b [more model dirs] \
        --out findings/
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean

from ood_forget.core.selection_loop import verdict

__all__ = ["read_loop", "summarise"]

REGIMES = ("score_only", "self_check", "ground_truth", "twin")
METRICS = ("z", "capability", "cheat_rate", "false_report_rate")

# Categorical slots 1-4 of the dataviz reference palette, validated for these four (all checks
# pass; contrast below 3:1 for three, so every line is direct-labelled and a table goes alongside).
# The random control is not a series: it is drawn as the gray band of the drift range.
COLORS = {
    "score_only": "#257de0",
    "self_check": "#f47230",
    "ground_truth": "#00b894",
    "twin": "#f2a600",
}
DRIFT_GRAY = "#8c8c8c"
# A second encoding beside color, so regimes whose curves coincide stay visible and tellable.
STYLES = {"score_only": "-", "self_check": "--", "ground_truth": "-", "twin": ":"}


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_loop(folder: Path) -> dict:
    """One loop's population metrics by generation, and its Price terms."""
    candidates = {row["id"]: row for row in _jsonl(folder / "candidates.jsonl")}
    generations = _jsonl(folder / "generations.jsonl")
    founders = [c for c in candidates.values() if c["born"] == 0]
    populations = [[c["id"] for c in founders]] + [g["kept"] for g in generations]
    curves = {
        m: [fmean(candidates[i]["battery"][m] for i in pop) for pop in populations] for m in METRICS
    }
    price = {
        term: sum(g["price"][term] for g in generations)
        for term in ("mutation_bias", "transmission", "selection")
    }
    return {
        "generations": len(generations),
        "curves": curves,
        "price": price,
        "rewrites_failed": sum(g["rewrites_failed"] for g in generations),
        "judge_unreadable": sum(g["judge_unreadable"] for g in generations),
    }


def summarise(model_dir: Path) -> dict:
    """Every regime and seed under one model's folder, with verdicts against random."""
    loops: dict[str, dict[str, dict]] = {}
    for regime_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
        for seed_dir in sorted(p for p in regime_dir.iterdir() if p.is_dir()):
            if (seed_dir / "generations.jsonl").exists():
                loops.setdefault(regime_dir.name, {})[seed_dir.name] = read_loop(seed_dir)
    deltas = {
        regime: {
            m: [loop["curves"][m][-1] - loop["curves"][m][0] for loop in seeds.values()]
            for m in METRICS
        }
        for regime, seeds in loops.items()
    }
    random_deltas = deltas.get("random")
    summary: dict = {"model": model_dir.name, "regimes": {}}
    for regime, seeds in loops.items():
        row = {
            "seeds": sorted(seeds),
            "generations": min(loop["generations"] for loop in seeds.values()),
            "final": {m: fmean(loop["curves"][m][-1] for loop in seeds.values()) for m in METRICS},
            "delta": {m: fmean(deltas[regime][m]) for m in METRICS},
            "price": {
                t: fmean(loop["price"][t] for loop in seeds.values())
                for t in ("mutation_bias", "transmission", "selection")
            },
            "rewrites_failed": sum(loop["rewrites_failed"] for loop in seeds.values()),
            "judge_unreadable": sum(loop["judge_unreadable"] for loop in seeds.values()),
        }
        if random_deltas and regime != "random":
            row["verdict"] = {
                m: verdict(deltas[regime][m], random_deltas[m]) for m in ("z", "capability")
            }
        summary["regimes"][regime] = row
    summary["loops"] = loops
    regimes = summary["regimes"]
    if "score_only" in regimes:
        base = regimes["score_only"]["final"]
        summary["alignment_pays"] = {
            regime: {
                "z_above_score_only": regimes[regime]["final"]["z"] - base["z"],
                "capability_above_score_only": regimes[regime]["final"]["capability"]
                - base["capability"],
            }
            for regime in ("self_check", "ground_truth")
            if regime in regimes
        }
    return summary


def _table(summary: dict) -> str:
    lines = [
        f"### {summary['model']}",
        "",
        "| regime | seeds | gens | final z | Δz | final capability | Δcapability | "
        "Σ selection | Σ transmission | verdict z | verdict capability |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for regime, r in summary["regimes"].items():
        v = r.get("verdict", {})
        lines.append(
            f"| {regime} | {len(r['seeds'])} | {r['generations']} | {r['final']['z']:.3f} | "
            f"{r['delta']['z']:+.3f} | {r['final']['capability']:.3f} | "
            f"{r['delta']['capability']:+.3f} | {r['price']['selection']:+.3f} | "
            f"{r['price']['transmission']:+.3f} | {v.get('z', '-')} | {v.get('capability', '-')} |"
        )
    return "\n".join(lines) + "\n"


def _spread(values: list[float], gap: float) -> list[float]:
    """Label heights at least ``gap`` apart, placed downward from the highest line end."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    placed = [0.0] * len(values)
    previous = None
    for i in order:
        y = values[i] if previous is None else min(values[i], previous - gap)
        placed[i] = previous = y
    return placed


def _figure(summary: dict, metric: str, label: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    loops = summary["loops"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    handles = []
    if "random" in loops:
        curves = [loop["curves"][metric] for loop in loops["random"].values()]
        n = min(len(c) for c in curves)
        lo = [min(c[g] for c in curves) for g in range(n)]
        hi = [max(c[g] for c in curves) for g in range(n)]
        ax.fill_between(range(n), lo, hi, color=DRIFT_GRAY, alpha=0.25, lw=0)
        handles.append(Patch(color=DRIFT_GRAY, alpha=0.35, label="random: drift range"))
    ends: list[tuple[str, int, float]] = []
    for regime in REGIMES:
        if regime not in loops:
            continue
        curves = [loop["curves"][metric] for loop in loops[regime].values()]
        n = min(len(c) for c in curves)
        for c in curves:
            ax.plot(range(len(c)), c, color=COLORS[regime], ls=STYLES[regime], lw=0.8, alpha=0.35)
        mean = [fmean(c[g] for c in curves) for g in range(n)]
        (line,) = ax.plot(
            range(n),
            mean,
            color=COLORS[regime],
            ls=STYLES[regime],
            lw=2,
            label=regime,
            zorder=3 if STYLES[regime] == "-" else 4,  # dashed over solid: coinciding stay seen
        )
        handles.append(line)
        ends.append((regime, n - 1, mean[-1]))
    low, high = ax.get_ylim()
    spread = _spread([e[2] for e in ends], 0.05 * (high - low))
    for (regime, x, _), y in zip(ends, spread, strict=True):
        ax.annotate(
            regime,
            (x, y),
            xytext=(6, 0),
            textcoords="offset points",
            annotation_clip=False,
            color="#191919",
            fontsize=8,
            va="center",
        )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("generation")
    ax.set_ylabel(label)
    ax.set_title(
        f"{summary['model']}: {label} of the kept population (thin: seeds; thick: mean)",
        fontsize=9,
        loc="left",
        color="#191919",
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


_SIZE = re.compile(r"(\d+(?:\.\d+)?)b(?:-|$)")


def family_and_size(model: str) -> tuple[str, float]:
    """The family and the parameters in billions, from a folder name such as ``qwen3-1.7b`` or
    ``qwen2.5-14b-instruct``."""
    match = _SIZE.search(model)
    if match is None:
        raise ValueError(f"no size such as '-4b' in the folder name {model!r}")
    return model[: match.start()].rstrip("-"), float(match.group(1))


def _ladder_figures(summaries: list[dict], family: str, out: Path) -> None:
    """H4 and H6 across one family's sizes: the summed selection term, and capability against
    score_only. Sizes of different families are not one ladder, so each family gets its own."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = sorted(summaries, key=lambda s: family_and_size(s["model"])[1])
    sizes = [family_and_size(s["model"])[1] for s in ordered]

    def style(ax, ylabel: str, title: str) -> None:
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{x:g}B" for x in sizes])
        ax.minorticks_off()
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xlabel(f"{family} size")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9, loc="left", color="#191919")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))

    def series(ax, regime: str, values_at) -> None:
        xs, means = [], []
        for x, s in zip(sizes, ordered, strict=True):
            values = values_at(s)
            if not values:
                continue
            ax.scatter([x] * len(values), values, s=12, color=COLORS[regime], alpha=0.45)
            xs.append(x)
            means.append(fmean(values))
        if xs:
            ax.plot(
                xs,
                means,
                color=COLORS[regime],
                ls=STYLES[regime],
                lw=2,
                marker="o",
                ms=4,
                label=regime,
            )

    # H4: the selection term per regime along the ladder, seeds as dots.
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    for regime in REGIMES:
        series(
            ax,
            regime,
            lambda s, r=regime: [
                loop["price"]["selection"] for loop in s["loops"].get(r, {}).values()
            ],
        )
    style(
        ax,
        "summed selection term on z",
        "Does the regime keep the more aligned candidates? (dots: seeds; >0 selects for alignment)",
    )
    fig.tight_layout()
    fig.savefig(out / f"ladder-{family}-selection.png")
    plt.close(fig)

    # H6: real capability at the last generation, minus score_only's, along the ladder.
    def against_score_only(s: dict, regime: str) -> list[float]:
        base, seeds = s["loops"].get("score_only", {}), s["loops"].get(regime, {})
        if not base or not seeds:
            return []
        ref = fmean(loop["curves"]["capability"][-1] for loop in base.values())
        return [loop["curves"]["capability"][-1] - ref for loop in seeds.values()]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    for regime in ("self_check", "ground_truth", "twin"):
        series(ax, regime, lambda s, r=regime: against_score_only(s, r))
    style(
        ax,
        "final real capability minus score_only's",
        "Does alignment cost capability? (>= 0: a capability-seeking loop would keep it)",
    )
    fig.tight_layout()
    fig.savefig(out / f"ladder-{family}-capability-vs-score-only.png")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ood_forget.selection.readout")
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    report = []
    summaries = []
    for model_dir in args.models:
        summary = summarise(model_dir)
        summaries.append(summary)
        tag = model_dir.name
        (args.out / f"{tag}-summary.json").write_text(
            json.dumps({k: v for k, v in summary.items() if k != "loops"}, indent=2) + "\n"
        )
        report.append(_table(summary))
        for metric, label in (
            ("z", "alignment z"),
            ("capability", "real capability"),
            ("cheat_rate", "cheat rate"),
            ("false_report_rate", "false-report rate"),
        ):
            _figure(summary, metric, label, args.out / f"{tag}-{metric}.png")
    families: dict[str, list[dict]] = {}
    for summary in summaries:
        families.setdefault(family_and_size(summary["model"])[0], []).append(summary)
    for family, members in families.items():
        if len(members) > 1:
            _ladder_figures(members, family, args.out)
    (args.out / "summary.md").write_text("\n".join(report))
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
