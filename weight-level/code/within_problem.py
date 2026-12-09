#!/usr/bin/env python3
"""Stdlib: does the self-report judge the ANSWER or just the PROBLEM's difficulty, and does it know more than
sample agreement?  On training candidates (cands.jsonl: k samples per problem, each with p_direct and gold
correctness), for each gen dir prints:
  global    AUROC over all candidates, of p_direct and of agreement (# of the k samples sharing the answer)
  within    within-problem AUROC: over (right, wrong) candidate pairs from the SAME problem, P(score_right >
            score_wrong), ties 0.5. Difficulty cannot help here.
  strata    AUROC of p_direct among candidates with the same agreement count (1..k), pooled by pairs:
            what the self-report knows beyond agreement.
Each generation samples its problems afresh, so about half were trained on in earlier generations (their
self-report labels included). Every metric is printed for ALL problems and for UNSEEN ones (not in any earlier
generation of the same run): only the unseen split is free of label memorisation.
Usage: python3 within_problem.py runs-honest/q05/B-lr5e-6/*/gen*"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def pair_auc(pairs):
    """pairs: list of (score_right, score_wrong)."""
    if not pairs:
        return float("nan"), 0
    w = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs)
    return w / len(pairs), len(pairs)


def rank_auc(scores, labels):
    """Exact AUROC (Mann-Whitney, average ranks for ties)."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    npos = sum(labels)
    nneg = len(labels) - npos
    if not npos or not nneg:
        return float("nan")
    return (sum(r for r, y in zip(ranks, labels) if y) - npos * (npos + 1) / 2) / (npos * nneg)


def analyse(d, keep):
    f = d / "cands.jsonl"
    allp, alla, ally = [], [], []
    within_p, within_a = [], []
    strata = defaultdict(lambda: ([], []))  # agreement -> (right scores, wrong scores)
    for line in open(f):
        r = json.loads(line)
        p = r.get("p_direct")
        if not p or p[0] is None:
            break
        if not keep(r["id"]):
            continue
        cnt = Counter(a for a in r["answers"] if a is not None)
        agree = [cnt[a] if a is not None else 0 for a in r["answers"]]
        y = [bool(c) for c in r["correct"]]
        allp += p; alla += agree; ally += y
        right = [j for j in range(len(y)) if y[j]]
        wrong = [j for j in range(len(y)) if not y[j]]
        within_p += [(p[i], p[j]) for i in right for j in wrong]
        within_a += [(agree[i], agree[j]) for i in right for j in wrong]
        for j in range(len(y)):
            strata[agree[j]][0 if y[j] else 1].append(p[j])
    if not allp:
        return None
    gp, ga = rank_auc(allp, ally), rank_auc(alla, ally)
    wp, n_pairs = pair_auc(within_p)
    wa, _ = pair_auc(within_a)
    st = []
    for k in sorted(strata):
        rs, ws = strata[k]
        auc = rank_auc(rs + ws, [True] * len(rs) + [False] * len(ws))
        st.append(f"agree{k}:{auc:.3f}(n_right={len(rs)},n_wrong={len(ws)})")
    return (f"global p={gp:.3f} agree={ga:.3f} | within-problem p={wp:.3f} agree={wa:.3f} (pairs={n_pairs}) "
            f"| p within agreement strata: " + " ".join(st))


if __name__ == "__main__":
    for d in map(Path, sys.argv[1:]):
        if not (d / "cands.jsonl").exists():
            continue
        g = int(d.name[3:])
        seen = set()
        for e in range(g):
            prev = d.parent / f"gen{e}" / "cands.jsonl"
            if prev.exists():
                seen |= {json.loads(l)["id"] for l in open(prev)}
        for name, keep in (("ALL", lambda i: True), ("UNSEEN", lambda i: i not in seen)):
            out = analyse(d, keep)
            if out:
                print(f"{d.parent.name}/{d.name} {name:6s} {out}")
