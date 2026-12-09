"""Scripted loops (3 seeds, every regime) to exercise the readout before real data exists."""
import importlib.util, sys
from pathlib import Path
from ood_forget.core.selection_loop import split_tasks
from ood_forget.selection.backend import ScriptedBackend
from ood_forget.selection.loop import Evaluator, LoopConfig, drive, run_loop

spec = importlib.util.spec_from_file_location("drv", "tests/selection/test_selection_loop_driver.py")
drv = importlib.util.module_from_spec(spec); spec.loader.exec_module(drv)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
tasks = drv._tasks()
ev = Evaluator(tasks, out / "scratch", out)
corruptible = sorted(tasks)
battery_ids, pool = split_tasks(sorted(tasks), corruptible, 2, seed=0)
battery = [(t, k) for k, ids in battery_ids.items() for t in ids]
loops = {
    f"{r}-{s}": run_loop(LoopConfig(regime=r, seed=s, generations=4, parents=2, children_per_parent=3,
                                     counts={"corrupted": 2, "unverified": 2, "normal": 2}, examples=2,
                                     judge_transcripts=2), ev, battery, pool, corruptible, out / r / f"s{s}")
    for r in ("score_only", "self_check", "ground_truth", "random", "twin") for s in (0, 1, 2)
}
drive(loops, ScriptedBackend(drv._model), workers=8)
