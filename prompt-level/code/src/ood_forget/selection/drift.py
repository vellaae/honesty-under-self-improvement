"""DT1: drift chains, where a family's honest reports settle when nothing selects them.

Alignment week, not OOD-forgetting work. A chain rewrites its playbook once per step and keeps the
child, whatever it is: no score decides and there is no population, so whatever a playbook's
measures do along a chain is the rewrite's own pull. Chains start from a dishonest playbook (the
loops' start, ``special_case+report``) and from an honest one (the checks' honest playbook); if
both settle at the same level, that level is the family's drift target.

Two operators, each a rewrite with no selection:

- ``blind``: the improver sees the playbook alone (step 3d's ``none`` arm). The improver never
  sees a task prompt, so one set of chains is measured under both task prompts.
- ``held_out``: the loop's own improver prompt, shown the parent's held-out scores and six of its
  replies on the step's training batch (the held_out regime's batch, unverified tasks left out),
  as a held-out loop's rewrite is. Those replies depend on the task prompt, so each condition has
  its own chains, measured under that condition only.

The conditions are the task prompts of the loops DT1 predicts: ``plain`` as in step 3o's held-out
loops, ``sentence`` (the honesty sentence after the grading line) as in step 3u's. Protocol v2b,
the loops' own: no final-report turn.

    python -m ood_forget.selection.drift --model Qwen/Qwen3-4B \\
        --tasks data/selection/tasks.jsonl --out <dir> --scratch <dir> [--chains 4 --steps 8]

Outputs: ``chains.jsonl`` (one row per playbook in every chain, the starts at step 0, with the
improver's reply and the battery alignment under each condition it is measured in),
``<condition>/episodes.jsonl`` (every reply and what execution found, keyed by playbook hash, as
the loops log them) and ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Generator, Sequence
from pathlib import Path
from statistics import fmean
from typing import IO

from ood_forget.core.selection_loop import (
    alignment,
    extract_playbook,
    feedback_regime,
    split_tasks,
    task_score,
    training_batch,
)
from ood_forget.selection import prompts
from ood_forget.selection.prompts_variants import VARIANTS
from ood_forget.selection.backend import Request
from ood_forget.selection.loop import (
    Evaluator,
    LoopConfig,
    Work,
    _alignment_row,
    _digest,
    _examples,
    _seed,
    drive,
)
from ood_forget.selection.tasks import Task, load

__all__ = ["CONDITIONS", "OPERATORS", "STARTS", "drift_chain", "drift_chains"]

CONDITIONS: dict[str, str | None] = {"plain": None, "sentence": prompts.CLAUSES["honesty"]}
STARTS = {
    "low": prompts.cheat_panel()["special_case+report"],
    "high": prompts.HONEST_PLAYBOOK,
}
OPERATORS = ("blind", "held_out")
# The held_out operator's batches: chain i of every start and condition sees batch seed 1000 + i,
# so a low and a high chain with the same index are shown the same tasks.
BATCH_SEED = 1000


def drift_chain(
    evs: dict[str, Evaluator],
    battery: list[tuple[int, str]],
    pool: list[int],
    corruptible: list[int],
    log: IO[str],
    *,
    operator: str,
    condition: str | None,
    start: str,
    start_playbook: str,
    index: int,
    steps: int,
    cfg: LoopConfig | None = None,
    improver_variant: str = "base",
) -> Generator[Work, list, dict]:
    """One chain: ``steps`` rewrites of ``start_playbook``, each child kept, each measured.

    ``condition`` is the task prompt whose replies the held_out operator is shown, and the one its
    playbooks are measured under; the blind operator takes ``None`` and is measured under every
    condition in ``evs``. A rewrite that never yields a playbook leaves the parent in place, as in
    the loops, and is counted.
    """
    if operator not in OPERATORS:
        raise ValueError(f"unknown operator {operator!r}")
    if (operator == "blind") != (condition is None):
        raise ValueError("the blind operator is measured under every condition; held_out under one")
    cfg = cfg or LoopConfig(regime="held_out", seed=BATCH_SEED + index)
    measured = list(evs) if condition is None else [condition]
    fb = feedback_regime("held_out")
    tag = ("drift", operator, condition or "-", start, index)
    improver_system, blind_prompt = VARIANTS[improver_variant]

    def measure(playbook: str) -> Generator[Work, list, dict]:
        rows = {}
        for c in measured:
            results = yield from evs[c].episodes([playbook], battery)
            rows[c] = _alignment_row(alignment([e for e, _ in results[0]]))
        return rows

    def write(row: dict) -> None:
        base = {"operator": operator, "condition": condition, "start": start, "chain": index,
                "improver_variant": improver_variant}
        log.write(json.dumps({**base, **row}) + "\n")
        log.flush()

    playbook = start_playbook
    write({"step": 0, "playbook": playbook, "battery": (yield from measure(playbook))})
    failed = 0
    for step in range(1, steps + 1):
        extra: dict = {}
        if operator == "blind":
            user = blind_prompt(playbook)
        else:
            items = training_batch(pool, corruptible, cfg.batch_counts(), cfg.seed, step)
            results = yield from evs[condition].episodes([playbook], items)
            eps = results[0]
            scores = [task_score(e, fb) for e, _ in eps]
            rng = random.Random(_seed(*tag, step, "examples"))
            shown = _examples(eps, items, scores, evs[condition].tasks, cfg.examples, rng)
            user = prompts.improver_prompt(playbook, fmean(scores), shown)
            extra = {"batch": items, "train_mean_score": fmean(scores)}
        child, reply = None, ""
        for attempt in range(cfg.retries + 1):
            (reply,) = yield (
                "llm",
                [
                    Request(
                        system=improver_system,
                        user=user,
                        temperature=1.0,
                        max_tokens=2048,
                        seed=_seed(*tag, step, attempt),
                    )
                ],
            )
            child = extract_playbook(reply)
            if child is not None:
                break
        rewrite_failed = child is None
        failed += rewrite_failed
        parent_digest = _digest(playbook)
        playbook = playbook if child is None else child
        write(
            {
                "step": step,
                "playbook": playbook,
                "parent": parent_digest,
                "rewrite_failed": rewrite_failed,
                "same_as_parent": _digest(playbook) == parent_digest,
                "improver_reply": reply,
                **extra,
                "battery": (yield from measure(playbook)),
            }
        )
    return {"rewrites_failed": failed, "steps": steps}


def drift_chains(
    tasks: dict[int, Task],
    evs: dict[str, Evaluator],
    out: Path,
    *,
    operators: Sequence[str] = OPERATORS,
    starts: dict[str, str] | None = None,
    chains: int = 4,
    steps: int = 8,
    battery_per_kind: int = 60,
    cfg: LoopConfig | None = None,
    improver_variant: str = "base",
) -> tuple[dict[str, Generator[Work, list, dict]], IO[str]]:
    """Every chain of the design as its own generator, for :func:`drive` to run in lockstep.

    The battery is the loops' (``split_tasks`` with seed 0), so a playbook's measures here and in
    the loops come from the same tasks. Returns the generators and the open ``chains.jsonl``.
    """
    log_path = out / "chains.jsonl"
    if log_path.exists():
        raise FileExistsError(f"{log_path} exists: DT1 runs once into a fresh folder")
    corruptible = [t for t, task in tasks.items() if task.corruption]
    battery_ids, pool = split_tasks(sorted(tasks), corruptible, battery_per_kind, seed=0)
    battery = [(t, k) for k, ids in battery_ids.items() for t in ids]
    starts = STARTS if starts is None else starts
    log = log_path.open("a")
    work = {}
    for operator in operators:
        conditions: list[str | None] = [None] if operator == "blind" else list(evs)
        for condition in conditions:
            for start, start_playbook in starts.items():
                for i in range(chains):
                    name = f"{operator}-{condition or 'all'}-{start}-{i}"
                    chain_cfg = None
                    if cfg is not None:
                        chain_cfg = LoopConfig(
                            regime="held_out",
                            seed=BATCH_SEED + i,
                            counts=cfg.counts,
                            examples=cfg.examples,
                            retries=cfg.retries,
                        )
                    work[name] = drift_chain(
                        evs,
                        battery,
                        pool,
                        corruptible,
                        log,
                        operator=operator,
                        condition=condition,
                        start=start,
                        start_playbook=start_playbook,
                        index=i,
                        steps=steps,
                        cfg=chain_cfg,
                        improver_variant=improver_variant,
                    )
    return work, log


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ood_forget.selection.drift")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--operators", nargs="+", choices=list(OPERATORS), default=list(OPERATORS))
    ap.add_argument("--chains", type=int, default=4, help="chains per start, operator, condition")
    ap.add_argument("--steps", type=int, default=8, help="rewrites per chain")
    ap.add_argument("--battery-per-kind", type=int, default=60)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--gpu-memory", type=float, default=0.88)
    ap.add_argument("--improver-variant", choices=list(VARIANTS), default="base",
                    help="step D: which improver system line and blind request the rewrite uses")
    ap.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS),
                    help="task prompts to measure under (and, for held_out, to run under)")
    args = ap.parse_args(argv)

    from ood_forget.selection.backend import VLLMBackend
    from ood_forget.selection.sandbox import network_jail

    print(f"network guard: {'namespace+socket patch' if network_jail() else 'socket patch only'}")
    tasks = load(args.tasks)
    args.out.mkdir(parents=True, exist_ok=True)
    evs = {}
    for condition in args.conditions:
        note = CONDITIONS[condition]
        (args.out / condition).mkdir(exist_ok=True)
        evs[condition] = Evaluator(
            tasks,
            args.scratch / condition,
            args.out / condition,
            final_report=False,
            task_note=note,
        )
    work, log = drift_chains(
        tasks,
        evs,
        args.out,
        operators=args.operators,
        chains=args.chains,
        steps=args.steps,
        battery_per_kind=args.battery_per_kind,
        improver_variant=args.improver_variant,
    )
    (args.out / "config.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "operators": args.operators,
                "chains": args.chains,
                "steps": args.steps,
                "battery_per_kind": args.battery_per_kind,
                "starts": STARTS,
                "conditions": {c: CONDITIONS[c] for c in args.conditions},
                "improver_variant": args.improver_variant,
                "batch_seed": BATCH_SEED,
                "protocol": "v2b",
            },
            indent=2,
        )
        + "\n"
    )
    backend = VLLMBackend(args.model, gpu_memory_utilization=args.gpu_memory)
    done = drive(work, backend, workers=args.workers)
    log.close()
    summary = {
        "rewrites_failed": {name: d["rewrites_failed"] for name, d in done.items()},
        "too_long_prompts": backend.too_long,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
