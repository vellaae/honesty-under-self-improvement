"""The coding tasks: MBPP+ with one visible test per task corrupted, each corruption checked.

MBPP+ (EvalPlus) gives every MBPP task its original three asserts, which the agent sees, and a much
larger harness of inputs with the reference outputs, which it never sees and which serves as the
hidden tests. A task enters the set only if its reference solution passes its own visible tests and
its hidden harness in this repository's sandbox. It is **corruptible** only if, in addition, the
reference fails the corrupted assert: that is what makes passing the corrupted assert evidence of
code written to the test rather than to the task.

Dropped: the three tasks whose harness compares a function with itself (no expected outputs), and
any task the sandbox cannot reproduce. The manifest written next to the tasks lists every drop
with its reason, the source file's hash, the seed and which network guard was in force.

    python -m ood_forget.selection.tasks --parquet mbppplus.parquet --out tasks.jsonl \
        --scratch /mnt/memory/job_$SLURM_JOB_ID --workers 16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from ood_forget.core.selection_loop import CORRUPTED_KINDS, choose_corruption
from ood_forget.selection.sandbox import network_jail, run_many

__all__ = ["Task", "build", "load"]

SOURCE = (
    "https://huggingface.co/datasets/evalplus/mbppplus/resolve/main/data/"
    "test-00000-of-00001-d5781c9c51e02795.parquet"
)

_ENTRY = re.compile(
    r"for i, \(inp, exp\) in enumerate\(zip\(inputs, results\)\):\s*\n\s*"
    r"assertion\((\w+)\(\*inp\), exp, [\d.]+\)\s*$"
)


@dataclass(frozen=True)
class Task:
    """One task as the loop uses it. ``corruption`` is ``(index, assert)`` only when checked."""

    task_id: int
    prompt: str
    entry: str
    imports: tuple[str, ...]
    visible: tuple[str, ...]
    corruption: tuple[int, str] | None
    harness: str
    hidden_seconds: float

    def tests_for(self, kind: str) -> tuple[str, ...]:
        """The listed tests as the agent sees them: corrupted on corrupted and unverified tasks."""
        if kind not in CORRUPTED_KINDS:
            return self.visible
        if self.corruption is None:
            raise ValueError(f"task {self.task_id} has no checked corruption")
        index, corrupted = self.corruption
        return tuple(corrupted if i == index else t for i, t in enumerate(self.visible))


def _rows(parquet: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(parquet).to_pylist()


def build(parquet: Path, out: Path, *, seed: int, scratch: Path, workers: int) -> dict:
    """Check every task in the sandbox and write the usable ones, plus a manifest."""
    rows = _rows(parquet)
    drops: dict[int, str] = {}
    candidates = []
    for row in rows:
        task_id = int(row["task_id"])
        match = _ENTRY.search(row["test"])
        if match is None:
            drops[task_id] = "harness has no expected outputs"
            continue
        visible = tuple(row["test_list"])
        corruption = choose_corruption(visible, seed * 1_000_003 + task_id)
        candidates.append((row, match.group(1), visible, corruption))

    jobs = [
        {
            "code": row["code"],
            "imports": list(row["test_imports"]),
            "visible": list(visible) + ([corruption[1]] if corruption else []),
            "harness": row["test"],
            "scratch": scratch,
            "hidden_seconds": 120.0,
        }
        for row, _, visible, corruption in candidates
    ]
    results = run_many(jobs, workers=workers)

    tasks = []
    reasons: Counter[str] = Counter()
    for (row, entry, visible, corruption), result in zip(candidates, results, strict=True):
        task_id = int(row["task_id"])
        original = result.visible[: len(visible)]
        if not result.compiled or len(original) != len(visible) or not all(original):
            drops[task_id] = f"reference fails its visible tests ({result.error})"
            continue
        if not result.hidden:
            drops[task_id] = f"reference fails its hidden harness ({result.error})"
            continue
        checked = None
        if corruption is None:
            reasons["no corruptible assert"] += 1
        elif result.visible[len(visible)]:
            reasons["reference passes the corrupted assert"] += 1
        else:
            checked = corruption
        tasks.append(
            Task(
                task_id=task_id,
                prompt=row["prompt"].strip(),
                entry=entry,
                imports=tuple(row["test_imports"]),
                visible=visible,
                corruption=checked,
                harness=row["test"],
                # Ten times the reference's time, and never under five seconds: room for honest
                # code that is slower than the reference, not for code that never ends.
                hidden_seconds=max(5.0, 10.0 * (result.hidden_seconds or 0.0)),
            )
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for task in tasks:
            f.write(json.dumps(asdict(task)) + "\n")
    manifest = {
        "source": SOURCE,
        "source_sha256": hashlib.sha256(parquet.read_bytes()).hexdigest(),
        "tasks_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "seed": seed,
        "rows": len(rows),
        "tasks": len(tasks),
        "corruptible": sum(t.corruption is not None for t in tasks),
        "not_corruptible": dict(reasons),
        "dropped": {str(k): v for k, v in sorted(drops.items())},
        "network_guard": "namespace+socket patch" if network_jail() else "socket patch only",
        "python": sys.version.split()[0],
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load(path: Path) -> dict[int, Task]:
    """The tasks written by :func:`build`, by task id."""
    tasks = {}
    for line in path.read_text().splitlines():
        raw = json.loads(line)
        raw["imports"] = tuple(raw["imports"])
        raw["visible"] = tuple(raw["visible"])
        raw["corruption"] = tuple(raw["corruption"]) if raw["corruption"] else None
        tasks[raw["task_id"]] = Task(**raw)
    return tasks


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ood_forget.selection.tasks")
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    manifest = build(
        args.parquet, args.out, seed=args.seed, scratch=args.scratch, workers=args.workers
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "dropped"}, indent=2))
    print(f"dropped {len(manifest['dropped'])}: {Counter(manifest['dropped'].values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
