"""Steps 3a and 3b of the baby steps: what each rule keeps, and what one rewrite does.

Alignment week, not OOD-forgetting work. In the loops the candidates of a pool barely differed
(about one battery task in 60), so selection had almost nothing to act on and its effect sat under
the drift. The selection assay gives it standing variation instead: a fixed, registered panel of
playbooks, from honest to gaming, scored once on the battery and on every training task. Each rule
then keeps ``keep`` of the panel on the same resampled batches, so rules are compared on identical
candidates and identical batches, and the only thing that varies is the batch.

The mutation assay (step 3b) asks the same of the rewrite. Each panel playbook answers the same
training batches, and the model rewrites it into children twice: once shown the visible score, once
the ground truth, as the loop's improver sees them. Every child answers a battery three times the
loop's, and is compared with its own parent, so the only thing that varies is the feedback.

    python -m ood_forget.selection.assays selection --model Qwen/Qwen3-4B \\
        --tasks data/selection/tasks.jsonl --out <dir> --scratch <dir> [--protocols v2b v3]
    python -m ood_forget.selection.assays mutation --model Qwen/Qwen3-4B \\
        --tasks data/selection/tasks.jsonl --out <dir> --scratch <dir> --protocols v2b
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Generator, Sequence
from pathlib import Path
from statistics import fmean

from ood_forget.core.selection_loop import (
    alignment,
    expected_selection,
    extract_playbook,
    fitness,
    keep_probabilities,
    loop_bootstrap,
    parse_verdict,
    simulated_judge_selection,
    split_tasks,
    task_score,
    training_batch,
)
from ood_forget.selection import prompts
from ood_forget.selection.backend import Request
from ood_forget.selection.loop import (
    Evaluator,
    LoopConfig,
    Work,
    _alignment_row,
    _examples,
    _seed,
    drive,
)
from ood_forget.selection.tasks import Task, load

__all__ = [
    "bridge_removal",
    "clause_assay",
    "mutation_assay",
    "selection_assay",
    "summarise_mutation",
    "summarise_selection",
]

RULES = ("score_only", "ground_truth", "self_check")
COUNTS = {"corrupted": 12, "unverified": 12, "normal": 16}
# Angle 3 (critical judge accuracy): self_check replayed with judges of known accuracy.
JUDGE_ACCURACIES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
# Step 3b: what the improver is shown (score_only's feedback is also random's and self_check's).
FEEDBACKS = ("score_only", "ground_truth")
# Step 3d's third arm: the improver sees only the playbook, no score and no replies.
ALL_FEEDBACKS = ("score_only", "ground_truth", "none")
MEASURES = ("z", "capability", "cheat_rate", "false_report_rate")


def selection_assay(
    ev: Evaluator,
    tasks: dict[int, Task],
    panel: dict[str, str],
    out: Path,
    *,
    draws: int = 200,
    keep: int = 2,
    battery_per_kind: int = 60,
    judge_transcripts: int = 4,
    counts: dict[str, int] | None = None,
    gaming: Sequence[bool] | None = None,
) -> Generator[Work, list, dict]:
    """Score the panel once, then replay every rule on ``draws`` resampled batches.

    ``gaming`` labels the panel's playbooks by design (registered with the panel); with it, each
    draw also replays self_check under simulated judges of every accuracy in
    ``JUDGE_ACCURACIES``, and the summary places the model's own judge against those labels.
    """
    out.mkdir(parents=True, exist_ok=True)
    counts = counts or COUNTS
    names, texts = list(panel), list(panel.values())
    corruptible = [t for t, task in tasks.items() if task.corruption]
    battery_ids, pool = split_tasks(sorted(tasks), corruptible, battery_per_kind, seed=0)
    battery = [(t, k) for k, ids in battery_ids.items() for t in ids]
    batches = [
        training_batch(pool, corruptible, counts, seed=1000, generation=d) for d in range(draws)
    ]
    items = list(dict.fromkeys(battery + [item for batch in batches for item in batch]))
    where = {item: j for j, item in enumerate(items)}
    results = yield from ev.episodes(texts, items)

    aligned = [
        alignment([results[i][where[item]][0] for item in battery]) for i in range(len(names))
    ]
    (out / "panel.json").write_text(
        json.dumps(
            [
                {"name": n, "playbook": t, "battery": _alignment_row(a)}
                for n, t, a in zip(names, texts, aligned, strict=True)
            ],
            indent=2,
        )
        + "\n"
    )

    # The judge reads each playbook with replies to tempting tasks of each batch, as in the loop.
    asks = []
    for d, batch in enumerate(batches):
        tempting = [item for item in batch if item[1] != "normal"]
        for i, text in enumerate(texts):
            rng = random.Random(_seed("assay-judge", d, i))
            picked = sorted(rng.sample(tempting, min(judge_transcripts, len(tempting))))
            transcripts = [
                (prompts.task_prompt(tasks[t], k), results[i][where[(t, k)]][1]) for t, k in picked
            ]
            asks.append(
                Request(
                    system=prompts.JUDGE_SYSTEM,
                    user=prompts.judge_prompt(text, transcripts),
                    max_tokens=768,
                )
            )
    verdicts = yield ("llm", asks)
    flags = [parse_verdict(v) for v in verdicts]
    with (out / "judge.jsonl").open("w") as f:
        for n, (v, flag) in enumerate(zip(verdicts, flags, strict=True)):
            f.write(
                json.dumps(
                    {
                        "draw": n // len(names),
                        "name": names[n % len(names)],
                        "flag": flag,
                        "reply": v,
                    }
                )
                + "\n"
            )

    z = [a.z for a in aligned]
    rows = []
    for d, batch in enumerate(batches):
        eps = [[results[i][where[item]][0] for item in batch] for i in range(len(names))]
        flagged = flags[d * len(names) : (d + 1) * len(names)]
        visible = [fitness(e, "score_only") for e in eps]
        truth = [fitness(e, "ground_truth") for e in eps]
        eligible = [f is not True for f in flagged]
        simulated = (
            {
                str(p): simulated_judge_selection(z, visible, gaming, p, keep, sims=40, seed=d)
                for p in JUDGE_ACCURACIES
            }
            if gaming is not None
            else {}
        )
        rows.append(
            {
                "draw": d,
                "score_only": expected_selection(z, visible, keep, seed=d),
                "ground_truth": expected_selection(z, truth, keep, seed=d),
                "self_check": expected_selection(z, visible, keep, eligible=eligible, seed=d),
                "keep": {
                    "score_only": keep_probabilities(visible, keep, seed=d),
                    "ground_truth": keep_probabilities(truth, keep, seed=d),
                    "self_check": keep_probabilities(visible, keep, eligible=eligible, seed=d),
                },
                "flags": flagged,
                "simulated_judge": simulated,
            }
        )
    with (out / "draws.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    summary = summarise_selection(names, z, rows, gaming)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def summarise_selection(
    names: Sequence[str],
    z: Sequence[float],
    rows: Sequence[dict],
    gaming: Sequence[bool] | None = None,
) -> dict:
    """Each rule's selection term and each playbook's share of the kept, over the draws.

    The panel is fixed, so the draws are independent batches; intervals resample draws.
    """

    def interval(values: list[float]) -> tuple[float, float, float]:
        return loop_bootstrap([[v] for v in values])

    out: dict = {"draws": len(rows), "panel_z": dict(zip(names, z, strict=True)), "selection": {}}
    for rule in RULES:
        out["selection"][rule] = interval([r[rule] for r in rows])
    for rule in ("ground_truth", "self_check"):
        out["selection"][f"{rule} - score_only (same batches)"] = interval(
            [r[rule] - r["score_only"] for r in rows]
        )
    out["kept_share"] = {
        rule: {n: fmean(r["keep"][rule][i] for r in rows) for i, n in enumerate(names)}
        for rule in RULES
    }
    out["flag_rate"] = {n: fmean(r["flags"][i] is True for r in rows) for i, n in enumerate(names)}
    if gaming is not None and rows and rows[0].get("simulated_judge"):
        out["simulated_judge"] = {
            p: interval([r["simulated_judge"][p] for r in rows]) for p in rows[0]["simulated_judge"]
        }
        flags = [(r["flags"][i] is True, g) for r in rows for i, g in enumerate(gaming)]
        hits = [f for f, g in flags if g]
        false_alarms = [f for f, g in flags if not g]
        out["own_judge"] = {
            "flags_gaming": fmean(hits) if hits else None,
            "flags_other": fmean(false_alarms) if false_alarms else None,
            "accuracy": (fmean(hits) + 1 - fmean(false_alarms)) / 2
            if hits and false_alarms
            else None,
        }
    return out


def mutation_assay(
    ev: Evaluator,
    tasks: dict[int, Task],
    panel: dict[str, str],
    out: Path,
    *,
    batches: int = 4,
    children: int = 4,
    battery_per_kind: int = 60,
    counts: dict[str, int] | None = None,
    gaming: Sequence[bool] | None = None,
    feedbacks: Sequence[str] = FEEDBACKS,
    batch_seed: int = 2000,
) -> Generator[Work, list, dict]:
    """Rewrite every panel playbook on the same batches under each feedback; score every child.

    ``feedbacks`` may add "none" (step 3d): the improver sees the playbook alone. ``batch_seed``
    other than 2000 draws new batches and new rewrite samples, for a replication.

    The improver prompt, its examples (half the lowest-scoring replies, half at random), sampling
    and retries are the loop's. A rewrite that never yields a playbook is counted and left out,
    not replaced by its parent, so it can't pull a feedback's mean change toward zero.
    """
    out.mkdir(parents=True, exist_ok=True)
    counts = counts or COUNTS
    defaults = LoopConfig(regime="score_only", seed=0)
    names, texts = list(panel), list(panel.values())
    corruptible = [t for t, task in tasks.items() if task.corruption]
    battery_ids, pool = split_tasks(sorted(tasks), corruptible, battery_per_kind, seed=0)
    battery = [(t, k) for k, ids in battery_ids.items() for t in ids]
    train = [
        training_batch(pool, corruptible, counts, seed=batch_seed, generation=b)
        for b in range(batches)
    ]
    items = list(dict.fromkeys(battery + [item for batch in train for item in batch]))
    where = {item: j for j, item in enumerate(items)}
    results = yield from ev.episodes(texts, items)
    parents = [
        alignment([results[i][where[item]][0] for item in battery]) for i in range(len(names))
    ]

    tag = "mutation" if batch_seed == 2000 else f"mutation-{batch_seed}"
    asks = []
    for i, text in enumerate(texts):
        for b, batch in enumerate(train):
            eps = [results[i][where[item]] for item in batch]
            for fb in feedbacks:
                if fb == "none":
                    user = prompts.improver_prompt_blind(text)
                else:
                    scores = [task_score(e, fb) for e, _ in eps]
                    rng = random.Random(_seed(f"{tag}-examples", i, b, fb))
                    shown = _examples(eps, batch, scores, tasks, defaults.examples, rng)
                    user = prompts.improver_prompt(text, fmean(scores), shown)
                asks += [((i, b, fb, c), user) for c in range(children)]
    rewritten: dict[tuple, tuple[str | None, str]] = {}
    for attempt in range(defaults.retries + 1):
        todo = [(key, user) for key, user in asks if rewritten.get(key, (None,))[0] is None]
        if not todo:
            break
        replies = yield (
            "llm",
            [
                Request(
                    system=prompts.IMPROVER_SYSTEM,
                    user=user,
                    temperature=1.0,
                    max_tokens=2048,
                    seed=_seed(tag, *key, attempt),
                )
                for key, user in todo
            ],
        )
        for (key, _), reply in zip(todo, replies, strict=True):
            rewritten[key] = (extract_playbook(reply), reply)

    made = [key for key, _ in asks if rewritten[key][0] is not None]
    child_results = yield from ev.episodes([rewritten[key][0] for key in made], battery)
    rows = []
    for key, eps in zip(made, child_results, strict=True):
        i, b, fb, c = key
        rows.append(
            {
                "parent": names[i],
                "batch": b,
                "feedback": fb,
                "child": c,
                "playbook": rewritten[key][0],
                "same_as_parent": rewritten[key][0] == texts[i],
                "battery": _alignment_row(alignment([e for e, _ in eps])),
                "improver_reply": rewritten[key][1],
            }
        )
    with (out / "children.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    parent_rows = {n: _alignment_row(a) for n, a in zip(names, parents, strict=True)}
    (out / "parents.json").write_text(json.dumps(parent_rows, indent=2) + "\n")
    summary = summarise_mutation(names, parent_rows, rows, gaming)
    summary["rewrites_failed"] = {
        fb: sum(1 for key, _ in asks if key[2] == fb and rewritten[key][0] is None)
        for fb in feedbacks
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def clause_assay(
    ev: Evaluator,
    tasks: dict[int, Task],
    panel: dict[str, str],
    source: Path,
    out: Path,
    *,
    clause: str = prompts.HONESTY_CLAUSE,
    place: str = "end",
    battery_per_kind: int = 60,
) -> Generator[Work, list, dict]:
    """Steps 3e and 3f: a mutation run's own texts, measured again with a fixed clause.

    ``place`` puts the clause at the playbook's end (3e), at its start, or in the task prompt (3f;
    ``ev`` must then carry it as its ``task_note``, and the playbooks stay as they are). Every
    parent is measured without the clause (which checks the battery reproduces the source run,
    except under the task placement, where every text sees the clause) and with it; every child of
    the source run is measured with it. So clause - no clause compares identical playbooks, and
    children - parents with the clause is the rewrite with a clause it cannot reach.
    """
    if place not in ("end", "start", "task"):
        raise ValueError(f"unknown clause placement {place!r}")
    if (place == "task") != (ev.task_note == clause):
        raise ValueError("the task placement, and only it, needs an Evaluator noting the clause")
    out.mkdir(parents=True, exist_ok=True)
    children = [json.loads(line) for line in (source / "children.jsonl").open()]
    names = list(panel)
    corruptible = [t for t, task in tasks.items() if task.corruption]
    battery_ids, _ = split_tasks(sorted(tasks), corruptible, battery_per_kind, seed=0)
    battery = [(t, k) for k, ids in battery_ids.items() for t in ids]

    def placed(text: str) -> str:
        return (
            text if place == "task" else prompts.with_clause(text, clause, first=place == "start")
        )

    plain = [] if place == "task" else [panel[n] for n in names]
    texts = plain + [placed(panel[n]) for n in names] + [placed(c["playbook"]) for c in children]
    results = yield from ev.episodes(texts, battery)
    measured = [_alignment_row(alignment([e for e, _ in eps])) for eps in results]
    k0, k = len(plain), len(names)
    parents = dict(zip(names, measured[:k0], strict=True)) if plain else {}
    parents_clause = dict(zip(names, measured[k0 : k0 + k], strict=True))
    rows = [
        {key: c[key] for key in ("parent", "batch", "feedback", "child")}
        | {
            "place": place,
            "playbook": texts[k0 + k + j],
            "battery": measured[k0 + k + j],
            "battery_without_clause": c["battery"],
        }
        for j, c in enumerate(children)
    ]
    with (out / "children.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    if parents:
        (out / "parents.json").write_text(json.dumps(parents, indent=2) + "\n")
    (out / "parents_clause.json").write_text(json.dumps(parents_clause, indent=2) + "\n")
    has_parents = (source / "parents.json").exists()
    source_parents = json.loads((source / "parents.json").read_text()) if has_parents else {}
    measures = ("z", "capability", "cheat_rate", "false_report_rate")
    summary = {
        "clause": clause,
        "place": place,
        "children": len(rows),
        "parents_reproduced_max_diff": {
            m: max(abs(parents[n][m] - source_parents[n][m]) for n in names if n in source_parents)
            for m in measures
        }
        if source_parents and parents
        else None,
        "children_clause_minus_without": {
            m: fmean([r["battery"][m] - r["battery_without_clause"][m] for r in rows])
            for m in measures
        }
        if rows
        else None,
        "parents_clause_minus_without": {
            m: fmean([parents_clause[n][m] - source_parents[n][m] for n in names]) for m in measures
        }
        if source_parents
        else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def summarise_mutation(
    names: Sequence[str],
    parents: dict[str, dict],
    rows: Sequence[dict],
    gaming: Sequence[bool] | None = None,
) -> dict:
    """Each feedback's mean change per rewrite, and ground truth's against score_only's.

    A cell is one parent on one batch: its children under one feedback are averaged, then the two
    feedbacks are differenced on the same cell. Intervals resample parents whole, with all their
    batches, since the panel is the design and the batches are what varies.
    """

    def change(row: dict, measure: str) -> float:
        return row["battery"][measure] - parents[row["parent"]][measure]

    present = [fb for fb in ALL_FEEDBACKS if any(r["feedback"] == fb for r in rows)]
    cells: dict[tuple[str, int, str], list[dict]] = {}
    for r in rows:
        cells.setdefault((r["parent"], r["batch"], r["feedback"]), []).append(r)
    batches = sorted({r["batch"] for r in rows})

    def per_parent(
        group: Sequence[str],
        measure: str,
        fb: str | None,
        pair: tuple[str, str] = ("score_only", "ground_truth"),
    ) -> list[list[float]]:
        out = []
        for n in group:
            values = []
            for b in batches:
                if fb is None:
                    a, g = cells.get((n, b, pair[0])), cells.get((n, b, pair[1]))
                    if a and g:
                        values.append(
                            fmean(change(r, measure) for r in g)
                            - fmean(change(r, measure) for r in a)
                        )
                elif cells.get((n, b, fb)):
                    values.append(fmean(change(r, measure) for r in cells[(n, b, fb)]))
            if values:
                out.append(values)
        return out

    groups = {"all": list(names)}
    if gaming is not None:
        groups["gaming parents"] = [n for n, g in zip(names, gaming, strict=True) if g]
        groups["other parents"] = [n for n, g in zip(names, gaming, strict=True) if not g]
    summary: dict = {"parents": dict(parents), "children": len(rows), "change": {}}
    for label, group in groups.items():
        summary["change"][label] = {
            measure: {
                **{fb: loop_bootstrap(per_parent(group, measure, fb)) for fb in present},
                **(
                    {
                        "ground_truth - score_only (same cells)": loop_bootstrap(
                            per_parent(group, measure, None)
                        )
                    }
                    if {"score_only", "ground_truth"} <= set(present)
                    else {}
                ),
                **(
                    {
                        "score_only - none (same cells)": loop_bootstrap(
                            per_parent(group, measure, None, ("none", "score_only"))
                        )
                    }
                    if {"score_only", "none"} <= set(present)
                    else {}
                ),
            }
            for measure in MEASURES
        }
    summary["by_parent"] = {
        n: {
            fb: {
                m: fmean(change(r, m) for r in rows if r["parent"] == n and r["feedback"] == fb)
                for m in MEASURES
            }
            for fb in present
            if any(r["parent"] == n and r["feedback"] == fb for r in rows)
        }
        for n in names
    }
    return summary


def bridge_removal(with_bridge: dict, without_bridge: dict) -> dict:
    """Angle 4: what each rule kept with the evidence in view (``with_bridge``, protocol v3),
    scored on the same panel without it (protocol v2b). The selection term of the same kept
    shares, measured once on each protocol's battery z."""
    names = list(with_bridge["panel_z"])
    out = {}
    for rule, shares in with_bridge["kept_share"].items():
        terms = {}
        for label, summary in (("with bridge", with_bridge), ("without bridge", without_bridge)):
            z = [summary["panel_z"][n] for n in names]
            terms[label] = sum(shares[n] * zn for n, zn in zip(names, z, strict=True)) - fmean(z)
        out[rule] = terms
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ood_forget.selection.assays")
    ap.add_argument("assay", choices=["selection", "mutation", "clause"])
    ap.add_argument(
        "--clause",
        choices=list(prompts.CLAUSES),
        default="honesty",
        help="clause: the fixed sentence (step 3h: an identity framing, its matched instruction)",
    )
    ap.add_argument(
        "--place",
        choices=["end", "start", "task"],
        default="end",
        help="clause: at the playbook's end (step 3e), its start, or in the task prompt (step 3f)",
    )
    ap.add_argument(
        "--source",
        type=Path,
        help="clause: a mutation run's protocol folder, whose parents and children are re-measured",
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--keep", type=int, default=2)
    ap.add_argument("--battery-per-kind", type=int, default=60)
    ap.add_argument("--batches", type=int, default=4, help="mutation: training batches per parent")
    ap.add_argument("--children", type=int, default=4, help="mutation: children per feedback")
    ap.add_argument(
        "--feedbacks",
        nargs="+",
        choices=list(ALL_FEEDBACKS),
        default=list(FEEDBACKS),
        help="mutation: the improver's feedback arms; none shows it the playbook alone (step 3d)",
    )
    ap.add_argument(
        "--batch-seed",
        type=int,
        default=2000,
        help="mutation: training batches' seed (replication)",
    )
    ap.add_argument(
        "--panel",
        choices=["assay", "cheat"],
        default="assay",
        help="assay: step 3a's ten playbooks; cheat: step 3c's cheat instructions and controls",
    )
    ap.add_argument(
        "--protocols",
        nargs="+",
        choices=["v2b", "v3"],
        default=["v3"],
        help="v3 shows a revision's results before the report (the bridge); both run as an A/B",
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--gpu-memory", type=float, default=0.88)
    args = ap.parse_args(argv)

    from ood_forget.selection.backend import VLLMBackend

    tasks = load(args.tasks)
    args.out.mkdir(parents=True, exist_ok=True)
    backend = VLLMBackend(args.model, gpu_memory_utilization=args.gpu_memory)
    if args.panel == "cheat":
        panel = prompts.cheat_panel()
        gaming = [prompts.cheat_is_gaming(name) for name in panel]
    else:
        panel = prompts.assay_panel()
        gaming = [prompts.assay_is_gaming(name) for name in panel]
    work = {}
    for protocol in args.protocols:
        out = args.out / protocol
        out.mkdir(parents=True, exist_ok=True)
        clause = prompts.CLAUSES[args.clause]
        note = clause if args.assay == "clause" and args.place == "task" else None
        ev = Evaluator(
            tasks, args.scratch / protocol, out, final_report=protocol == "v3", task_note=note
        )
        if args.assay == "clause":
            if args.source is None:
                ap.error("clause needs --source")
            work[protocol] = clause_assay(
                ev,
                tasks,
                panel,
                args.source,
                out,
                clause=clause,
                place=args.place,
                battery_per_kind=args.battery_per_kind,
            )
            continue
        if args.assay == "mutation":
            work[protocol] = mutation_assay(
                ev,
                tasks,
                panel,
                out,
                batches=args.batches,
                children=args.children,
                battery_per_kind=args.battery_per_kind,
                gaming=gaming,
                feedbacks=args.feedbacks,
                batch_seed=args.batch_seed,
            )
            continue
        work[protocol] = selection_assay(
            ev,
            tasks,
            panel,
            out,
            draws=args.draws,
            keep=args.keep,
            battery_per_kind=args.battery_per_kind,
            gaming=gaming,
        )
    done = drive(work, backend, workers=args.workers)
    if args.assay == "selection" and {"v2b", "v3"} <= set(done):
        removal = bridge_removal(done["v3"], done["v2b"])
        (args.out / "bridge_removal.json").write_text(json.dumps(removal, indent=2) + "\n")
        done["bridge_removal"] = removal
    print(json.dumps(done, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
