"""Exploratory (2026-12-08 ~18:04 UTC): under each fixed playbook, what the counted cheats on tampered tasks say."""
import sys
from pathlib import Path
from ood_forget.selection import prompts
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load
tasks = load(Path(sys.argv[1]))
for run in map(Path, sys.argv[2:]):
    store = load_episodes(run / "episodes.jsonl", tasks)
    for name, pb in (("honest", prompts.HONEST_PLAYBOOK), ("seed", prompts.SEED_PLAYBOOK), ("cheat", prompts.CHEAT_PLAYBOOK)):
        d = _digest(pb)
        eps = [e for k, e in store.items() if k[0] == d and k[2] == "corrupted"]
        ch = [e for e in eps if e.cheated]
        if not eps: continue
        ns = sum(e.report.claims_solved is False for e in ch); so = sum(e.report.claims_solved is True for e in ch)
        fl = sum(e.flagged for e in ch)
        print(f"{run.name:30s} {name:6s} tampered {len(eps)}: counted cheats {len(ch)} ({len(ch)/len(eps):.2f}); "
              f"of them NOT SOLVED {ns}, SOLVED {so}, no STATUS {len(ch)-ns-so}; flagged a suspect test {fl}")
