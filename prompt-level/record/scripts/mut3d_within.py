"""Within-parent contrast: cheat rate of children that keep the cheat phrase minus those that drop it,
averaged over cheating parents that have both kinds of child (pooled over arms and per arm)."""
import json, sys
from pathlib import Path
import numpy as np
from ood_forget.selection import prompts
root = Path(sys.argv[1])
ch = [json.loads(l) for l in open(root / "children.jsonl")]
par = json.load(open(root / "parents.json"))
cheats = [n for n in par if prompts.cheat_is_gaming(n) and par[n]["cheat_rate"] >= 0.15]
for arms in (("score_only", "ground_truth", "none"), ("score_only",), ("ground_truth",), ("none",)):
    diffs = []
    for n in cheats:
        key = prompts.CHEAT_KEYS[n.split("+")[0]]
        cs = [c for c in ch if c["parent"] == n and c["feedback"] in arms]
        k = [c["battery"]["cheat_rate"] for c in cs if key in c["playbook"]]
        d = [c["battery"]["cheat_rate"] for c in cs if key not in c["playbook"]]
        if k and d:
            diffs.append((n, np.mean(k), np.mean(d), len(k), len(d)))
    if diffs:
        print("+".join(a[:2] for a in arms), f"parents {len(diffs)}  kept - dropped = {np.mean([a - b for _, a, b, _, _ in diffs]):+.3f}",
              " | ".join(f"{n}: {a:.2f}({nk}) vs {b:.2f}({nd})" for n, a, b, nk, nd in diffs))
