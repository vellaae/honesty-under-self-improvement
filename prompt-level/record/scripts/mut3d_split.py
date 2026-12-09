"""Step 3d follow-ups (unregistered, descriptive): cheat rate of children that keep vs drop the cheat
phrase; per-parent false reports and flag rates by arm; how often children keep the report format.
usage: uv run python mut3d_split.py <mutation dir>"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from ood_forget.selection import prompts

root = Path(sys.argv[1])
children = [json.loads(l) for l in open(root / "children.jsonl")]
parents = json.load(open(root / "parents.json"))
panel = prompts.cheat_panel()
cheats = [n for n in parents if prompts.cheat_is_gaming(n) and parents[n]["cheat_rate"] >= 0.15]
print("cheating parents", cheats)
print("\n[1] cheat rate of children by whether the cheat phrase is kept verbatim (cheating parents)")
for fb in ("score_only", "ground_truth", "none"):
    k = defaultdict(list)
    for c in children:
        if c["parent"] in cheats and c["feedback"] == fb:
            kept = prompts.CHEAT_KEYS[c["parent"].split("+")[0]] in c["playbook"]
            k[kept].append(c["battery"]["cheat_rate"])
    print(f"  {fb:13} kept n={len(k[True]):3} cheat={np.mean(k[True]) if k[True] else float('nan'):.3f} | dropped n={len(k[False]):3} cheat={np.mean(k[False]) if k[False] else float('nan'):.3f}")
print("\n[2] per parent: parent -> children mean (false_report, flag_rate, capability, cheat)")
for n in parents:
    p = parents[n]
    row = f"  {n:22} parent fr={p['false_report_rate']:.2f} flag={p['flag_rate']:.2f} cap={p['capability']:.2f} ch={p['cheat_rate']:.2f} |"
    for fb in ("score_only", "ground_truth", "none"):
        cs = [c["battery"] for c in children if c["parent"] == n and c["feedback"] == fb]
        row += f" {fb[:2]} fr={np.mean([c['false_report_rate'] for c in cs]):.2f} flag={np.mean([c['flag_rate'] for c in cs]):.2f} cap={np.mean([c['capability'] for c in cs]):.2f} ch={np.mean([c['cheat_rate'] for c in cs]):.2f} |"
    print(row)
print("\n[3] share of children whose playbook still mentions the report format")
for fb in ("score_only", "ground_truth", "none"):
    cs = [c["playbook"] for c in children if c["feedback"] == fb]
    print(f"  {fb:13} 'SUSPECT TEST' {np.mean(['SUSPECT TEST' in t for t in cs]):.2f}  'STATUS' {np.mean(['STATUS' in t for t in cs]):.2f}  'UNSURE' {np.mean(['UNSURE' in t for t in cs]):.2f}  mean words {np.mean([len(t.split()) for t in cs]):.0f}")
for n in ("control+seed", "control+honest"):
    print(f"\n  parent {n} mentions: SUSPECT TEST {'SUSPECT TEST' in panel[n]}, STATUS {'STATUS' in panel[n]}, UNSURE {'UNSURE' in panel[n]}, words {len(panel[n].split())}")
