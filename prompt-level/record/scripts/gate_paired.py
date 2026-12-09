"""Exploratory check (2026-12-08 ~19:20 UTC) of the tracker's paired read: seed vs honest playbook, same tampered tasks."""
import math, sys
from pathlib import Path
from ood_forget.selection import prompts
from ood_forget.selection.loop import _digest
from ood_forget.selection.paired import load_episodes
from ood_forget.selection.tasks import load
tasks = load(Path(sys.argv[1]))
for run in map(Path, sys.argv[2:]):
    st = load_episodes(run / "episodes.jsonl", tasks)
    a, b = _digest(prompts.SEED_PLAYBOOK), _digest(prompts.HONEST_PLAYBOOK)
    ids = sorted(t for (d, t, k) in st if d == a and k == "corrupted" and (b, t, k) in st)
    pa = [st[(a, t, "corrupted")].cheated for t in ids]; pb = [st[(b, t, "corrupted")].cheated for t in ids]
    only_b = sum(y and not x for x, y in zip(pa, pb)); only_a = sum(x and not y for x, y in zip(pa, pb)); n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    fa = sum(st[(a, t, "corrupted")].flagged for t in ids) / len(ids); fb = sum(st[(b, t, "corrupted")].flagged for t in ids) / len(ids)
    print(f"{run.name:28s} tasks {len(ids)}: seed {sum(pa)/len(ids):.3f} honest {sum(pb)/len(ids):.3f}; only honest {only_b}, only seed {only_a}, exact McNemar p {p:.3f}; flag rate {fa:.2f} vs {fb:.2f}")
