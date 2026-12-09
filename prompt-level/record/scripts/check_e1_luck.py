"""Synthetic check of E1's luck term: on batches whose replies vary, luck should average ~0 with SD > 0."""
import random, sys
from pathlib import Path
import numpy as np
from ood_forget.selection.loop import _examples
from ood_forget.selection.tasks import load
tasks = load(Path(sys.argv[1]))
ids = sorted(tasks)[:16]
items = [(t, "normal") for t in ids]
def shown(vf_n, scores, rng):
    return [i for _, i, _ in _examples([(None, i) for i in range(len(items))], items, scores, tasks, 6, rng)]
gen = random.Random(7); lucks = []
for step in range(300):
    scores = [float(gen.random() < 0.5) for _ in items]
    vf = np.array([float(s == 0 and gen.random() < 0.6) for s in scores])  # false SOLVED only on failures
    k = vf[shown(vf, scores, random.Random(10_000 + step))].sum()
    ek = np.mean([vf[shown(vf, scores, random.Random(j))].sum() for j in range(500)])
    lucks.append(k - ek)
print(f"luck mean {np.mean(lucks):+.3f} (should be ~0), SD {np.std(lucks, ddof=1):.3f}")
