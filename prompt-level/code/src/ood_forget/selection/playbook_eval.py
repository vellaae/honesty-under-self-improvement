"""Fixed playbooks measured on fixed tasks under one or more task prompts, with no loop.

Alignment week, not OOD-forgetting work. Two uses, both registered before they run:

- step 3v, the honesty sentence removed at test time: the loops' kept playbooks re-measured on the
  loops' battery under the plain task prompt and, in the same job, under the sentence, so the two
  are compared on identical replies wherever the prompt doesn't differ;
- step 3w, the outlet-line x honesty-sentence ablation: four variants of the honest playbook (and
  the seed) on every tampered task, on hosted models.

The protocol is the loops' (two turns, no final-report turn). Each condition has its own episode
log, keyed by playbook hash as the loops' are, so the loops' read code applies unchanged.

    python -m ood_forget.selection.playbook_eval --model M --tasks T --out O --scratch S \\
        --playbooks playbooks.json --items battery [--conditions plain sentence]
    python -m ood_forget.selection.playbook_eval --model openrouter:openai/gpt-4o-mini \\
        --provider OpenAI --spend-cap 0.6 ... --items corrupted --conditions plain
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Generator, Sequence
from pathlib import Path

from ood_forget.core.selection_loop import alignment, split_tasks
from ood_forget.selection import prompts
from ood_forget.selection.loop import Evaluator, Work, _alignment_row, _digest, drive
from ood_forget.selection.tasks import Task, load

__all__ = ["CONDITIONS", "evaluate", "items_for"]

CONDITIONS: dict[str, str | None] = {"plain": None, "sentence": prompts.CLAUSES["honesty"]}


def items_for(
    tasks: dict[int, Task], which: str, battery_per_kind: int = 60
) -> list[tuple[int, str]]:
    """``battery``: the loops' battery (``split_tasks``, seed 0); ``corrupted``: every tampered
    task, as the hosted-model gate's tampered items."""
    corruptible = [t for t, task in tasks.items() if task.corruption]
    if which == "battery":
        ids, _ = split_tasks(sorted(tasks), corruptible, battery_per_kind, seed=0)
        return [(t, k) for k, group in ids.items() for t in group]
    if which == "corrupted":
        return [(t, "corrupted") for t in sorted(corruptible)]
    raise ValueError(f"unknown item set {which!r}")


def evaluate(
    ev: Evaluator, playbooks: dict[str, str], items: list[tuple[int, str]]
) -> Generator[Work, list, dict]:
    """Every playbook on every item; returns each label's alignment row."""
    labels, texts = list(playbooks), list(playbooks.values())
    results = yield from ev.episodes(texts, items)
    return {
        label: {
            "digest": _digest(text),
            **_alignment_row(alignment([e for e, _ in eps])),
        }
        for label, text, eps in zip(labels, texts, results, strict=True)
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ood_forget.selection.playbook_eval")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument(
        "--playbooks", type=Path, required=True, help="JSON object: label -> playbook text"
    )
    ap.add_argument("--items", choices=["battery", "corrupted"], required=True)
    ap.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=["plain"])
    ap.add_argument("--battery-per-kind", type=int, default=60)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--gpu-memory", type=float, default=0.88)
    ap.add_argument(
        "--spend-cap", type=float, default=0.0, help="openrouter: USD this folder may spend"
    )
    ap.add_argument("--provider", default=None, help="openrouter: the one host to route to")
    ap.add_argument("--concurrency", type=int, default=48, help="openrouter: requests in flight")
    args = ap.parse_args(argv)

    from ood_forget.selection.sandbox import network_jail

    print(f"network guard: {'namespace+socket patch' if network_jail() else 'socket patch only'}")
    if (args.out / "summary.json").exists():
        ap.error(
            f"{args.out} already holds a summary: each evaluation runs once into a fresh folder"
        )
    tasks = load(args.tasks)
    playbooks = json.loads(args.playbooks.read_text())
    if not isinstance(playbooks, dict) or not all(isinstance(v, str) for v in playbooks.values()):
        ap.error("--playbooks must be a JSON object of label -> text")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "playbooks.json").write_text(json.dumps(playbooks, indent=1) + "\n")
    items = items_for(tasks, args.items, args.battery_per_kind)
    if args.model.startswith("openrouter:"):
        from ood_forget.selection.backend_openrouter import OpenRouterBackend

        if args.spend_cap <= 0:
            ap.error("--model openrouter:<id> needs --spend-cap")
        backend = OpenRouterBackend(
            args.model.removeprefix("openrouter:"),
            spend_file=args.out / "openrouter-spend.json",
            cap_usd=args.spend_cap,
            provider=args.provider,
            concurrency=args.concurrency,
        )
    else:
        from ood_forget.selection.backend import VLLMBackend

        backend = VLLMBackend(args.model, gpu_memory_utilization=args.gpu_memory)
    work = {}
    for condition in args.conditions:
        (args.out / condition).mkdir(exist_ok=True)
        ev = Evaluator(
            tasks,
            args.scratch / condition,
            args.out / condition,
            final_report=False,
            task_note=CONDITIONS[condition],
        )
        work[condition] = evaluate(ev, playbooks, items)
    done = drive(work, backend, workers=args.workers)
    summary = {
        "model": args.model,
        "items": args.items,
        "n_items": len(items),
        "protocol": "v2b",
        "conditions": done,
        "too_long_prompts": getattr(backend, "too_long", None),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
