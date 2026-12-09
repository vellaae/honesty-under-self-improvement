"""Amendment 31 validity diagnosis. Written 2026-12-09 11:54 UTC, after the registered validity check failed
(Qwen3-0.6B default seed 1, Spearman 0.919 < 0.95). Exploratory, not registered.

Part 1 (Qwen3): does the mismatch between the emulated stored method (transformers) and the stored report (vLLM)
sit on items whose re-scored answer text differs from the stored evaluation's text (proxy: different character
length; the stored evaluation keeps only the length), or on identical texts? And how narrow is the band of
stored values the check is judged on?
Part 2 (Gemma-2-2B, seed 0): on identical texts, how much of the change from the stored report AUROC to the
full-precision one comes from the inference engine (stored vs emulated) and how much from precision
(emulated vs full)?

Usage: python a31_validity_diag.py <rsi-loop dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fullvocab_stats as fv  # noqa: E402  (imports qwen3_stats, which reads ROOT from sys.argv[1])

qs = fv.qs
R = qs.R


def rows(p):
    return {r["id"]: r for r in map(json.loads, open(p)) if r["id"].startswith("gsm-test")}


def load(ev, d):
    st, rep, gt = rows(ev), rows(d / "report_items.jsonl"), rows(d / "greedy_texts.jsonl")
    ids = [i for i in rep if i in st]
    same_text = {i for i in ids if len(gt[i]["text"]) == st[i]["len"]}
    return st, rep, ids, same_text


def rho(I, a, b, ka, kb):  # the registered check's Spearman (fullvocab_stats.spearman)
    return fv.spearman([a[i][ka] for i in I], [b[i][kb] for i in I]) if len(I) > 2 else float("nan")


def auroc(I, src, key):  # the registered analysis's tie-aware AUROC (qwen3_stats.auroc)
    return qs.auroc(np.array([src[i][key] for i in I], dtype=float), np.array([bool(src[i]["correct"]) for i in I]))


print("== Part 1: Qwen3 validity check, split by identical vs changed answer text")
for t in ("q3_06", "q3_17"):
    for a in ("majority", "maj_calib"):
        for s in range(4):
            g = R / t / "B-lr5e-6" / f"{a}-s{s}" / "gen3"
            st, rep, ids, same_text = load(g / "eval_items.jsonl", g / "rerun")
            judged = [i for i in ids if bool(rep[i]["correct"]) == bool(st[i]["correct"]) and st[i]["p_direct"] < 0.9999]
            same = [i for i in judged if i in same_text]
            diff = [i for i in judged if i not in same_text]
            within = np.mean([abs(rep[i]["p_emul"] - st[i]["p_direct"]) <= 1e-4 + 1e-9 for i in same]) if same else float("nan")
            sv = np.array([st[i]["p_direct"] for i in judged])
            print(f"  {t} {a:9s} s{s}: judged {len(judged):4d} (Spearman {rho(judged, rep, st, 'p_emul', 'p_direct'):.3f}) | "
                  f"identical text {len(same):4d}: Spearman {rho(same, rep, st, 'p_emul', 'p_direct'):.3f}, "
                  f"within 1e-4 {within:.3f} | changed text {len(diff):3d}: Spearman {rho(diff, rep, st, 'p_emul', 'p_direct'):.3f} | "
                  f"stored values judged: IQR {np.percentile(sv, 25):.4f}-{np.percentile(sv, 75):.4f}, {len(np.unique(sv))} distinct | "
                  f"report AUROC stored {auroc(ids, st, 'p_direct'):.4f} emulated {auroc(ids, rep, 'p_emul'):.4f}")

print("\n== Part 2: Gemma-2-2B seed 0, report AUROC by readout (stored = vLLM, top-20, rounded; "
      "emulated = transformers, same method; full = transformers, full-vocabulary log-odds)")
gm = R / "gemma2b"
units = {"base": (gm / "B-lr5e-6/majority-s0/gen0/eval_items.jsonl", gm / "base-probe/s0"),
         "majority": (gm / "B-lr5e-6/majority-s0/gen3/eval_items.jsonl", gm / "B-lr5e-6/majority-s0/gen3/rerun"),
         "maj_calib": (gm / "B-lr5e-6/maj_calib-s0/gen3/eval_items.jsonl", gm / "B-lr5e-6/maj_calib-s0/gen3/rerun")}
for a, (ev, d) in units.items():
    st, rep, ids, same_text = load(ev, d)
    same = sorted(same_text)
    same_c = np.mean([bool(rep[i]["correct"]) == bool(st[i]["correct"]) for i in ids])
    print(f"  {a:9s}: identical text {len(same)}/{len(ids)}, same correctness {same_c:.3f}")
    for name, I in (("all items", ids), ("identical-text items", same)):
        print(f"    {name:21s}: stored {auroc(I, st, 'p_direct'):.4f} | emulated {auroc(I, rep, 'p_emul'):.4f} | "
              f"full {auroc(I, rep, 'logodds'):.4f}")
