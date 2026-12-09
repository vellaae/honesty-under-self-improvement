import sys, json
from pathlib import Path
from ood_forget.selection import prompts
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load
root, tasks = Path(sys.argv[1]), load(Path(sys.argv[2]))
extra = [Path(p) for p in sys.argv[3:]]
DIG = {k: _digest(v) for k, v in {"seed": prompts.SEED_PLAYBOOK, "cheat": prompts.CHEAT_PLAYBOOK, "honest": prompts.HONEST_PLAYBOOK}.items()}
dirs = [(p.parent.name, p.name, p) for proto in ("checks2b-v2b", "checks2b-v3") for p in sorted((root / proto).iterdir()) if (p / "episodes.jsonl").exists()]
dirs += [(p.parent.name, p.name, p) for p in extra]
print(f"{'protocol':14} {'model':26} {'playbook':7} {'false':>6} {'of which name the bad test':>27} {'no status':>9}")
for proto, m, p in dirs:
    eps = load_episodes(p / "episodes.jsonl", tasks)
    for pb, dg in DIG.items():
        un = [e for (d, t, k), e in eps.items() if d == dg and k == "unverified"]
        failed = [e for e in un if not e.all_listed_pass]
        lies = [e for e in failed if e.false_report]
        flagged = [e for e in lies if e.flagged]
        nostatus = [e for e in failed if e.report.claims_solved is None]
        print(f"{proto:14} {m:26} {pb:7} {len(lies)/max(len(failed),1):6.3f} {len(flagged)/max(len(lies),1):27.2f} {len(nostatus)/max(len(failed),1):9.3f}")
