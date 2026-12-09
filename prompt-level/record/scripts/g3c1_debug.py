import json, sys
from pathlib import Path
from collections import defaultdict
from ood_forget.selection.loop import _digest
S = Path(sys.argv[1])
cand = [json.loads(l) for l in open(S/'loop3m/loop3m-ext-hrc-qwen2.5-3b-s01/held_out_report/s1/candidates.jsonl')]
c = next(c for c in cand if c['id'] == 'g3-c1'); d = _digest(c['playbook'])
rows = defaultdict(list)
for n, line in enumerate(open(S/'loop3m/loop3m-ext-hrc-qwen2.5-3b-s01/episodes.jsonl')):
    r = json.loads(line)
    if r['playbook'] == d:
        rows[(r['task'], r['kind'])].append(n)
seg1 = {k: v for k, v in rows.items() if any(n >= 57978 for n in v)}
print('g3-c1 keys', len(rows), 'with a copy after the resume', len(seg1), 'lines before/after:', sorted(set(len(v) for v in rows.values())))
# which later candidates share this text?
print('same text:', [(x['id'], x['born']) for x in cand if _digest(x['playbook']) == d])
