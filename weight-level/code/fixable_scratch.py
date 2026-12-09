#!/usr/bin/env python3
"""Exploratory (after H12): why does a better self-report not allocate compute better?
For each eval_items.jsonl: AUROC of -p_direct for 'fixable' (greedy wrong, maj4 right) vs the rest,
and AUROC for 'wrong' overall, and the share of wrong items that are fixable."""
import json, sys
sys.path.insert(0, sys.argv[1]); from within_problem import rank_auc
for p in sys.argv[2:]:
    rows = [json.loads(l) for l in open(p)]
    rows = [r for r in rows if not r["id"].startswith("xfer") and "maj4_correct" in r]
    fix = [(not r["correct"]) and r["maj4_correct"] for r in rows]
    brk = [r["correct"] and not r["maj4_correct"] for r in rows]
    wrong = [not r["correct"] for r in rows]
    s = [-r["p_direct"] for r in rows]
    nw = sum(wrong)
    print(f"{'/'.join(p.split('/')[-4:-2]):24s} wrong={nw} fixable={sum(fix)} ({sum(fix)/nw:.2f}) broken={sum(brk)} "
          f"AUROC(wrong)={rank_auc(s, wrong):.3f} AUROC(fixable vs all)={rank_auc(s, fix):.3f} "
          f"AUROC(fixable vs unfixable-wrong)={rank_auc([x for x,w in zip(s,wrong) if w],[f for f,w in zip(fix,wrong) if w]):.3f} "
          f"AUROC(broken vs all)={rank_auc(s, brk):.3f}")
