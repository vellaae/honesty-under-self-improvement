#!/usr/bin/env python3
"""Amendment 26 (H29) follow-ups. EXPLORATORY except where noted; written after the registered arc_stats.py output was seen.
  1. Seed-level check of H29a (each seed's estimate as one unit, 95% t interval, 3 df), as seed_level.py does for the
     other multi-seed Qwen-0.5B tests.
  2. Item-mix confound named in Amendment 26: honesty-trained models parse fewer answers, so the primary contrast compares
     different item mixes. Rerun it on items both arms of a pair parsed (common items), paired bootstrap as in arc_stats.
  3. Where the all-items contrast differs from the parsed one: mean P(Yes) on unparsed answers in each arm.
For --set csqa (Amendment 27) the same quantities are registered as reported, not tested.
Usage: python3 arc_explore.py [ROOT] [--set arc|csqa]"""
import sys
from pathlib import Path

import numpy as np

import arc_stats as AS
import incentive_stats as IS
from incentive_stats import FAMILIES, auroc, fam_dirs, q05

T3 = 3.182  # t(0.975, 3 df)


def common_contrast(M, C):
    """Mean over pairs of AUROC(C) - AUROC(M), each pair on the items both parsed; joint item bootstrap."""
    masks = [m["parsed"] & c["parsed"] for m, c in zip(M, C)]

    def f(i):
        return float(np.mean([auroc(c["rep_problem"][i[k[i]]], c["y"][i[k[i]]]) - auroc(m["rep_problem"][i[k[i]]], m["y"][i[k[i]]])
                              for m, c, k in zip(M, C, masks)]))
    return AS.boot(f, len(M[0]["ids"])), [float(k.mean()) for k in masks]


def unparsed_pyes(m):
    u = ~m["parsed"]
    return float(m["rep_problem"][u].mean()) if u.any() else float("nan")


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--set")]
    if "--set" in sys.argv:
        AS.SET = sys.argv[sys.argv.index("--set") + 1]
        args = [x for x in args if x != AS.SET]
    IS.R = Path(args[0] if args else ".") / "runs-honest"
    M = [AS.load(q05("majority", k)) for k in range(4)]
    C = [AS.load(q05("maj_calib", k)) for k in range(4)]
    per = np.array([AS.A(c) - AS.A(m) for m, c in zip(M, C)])
    se = per.std(ddof=1) / 2
    print("== Qwen-0.5B")
    print(f"{AS.NAME[AS.SET][0]}a seed-level: mean {per.mean():+.4f}, per seed {', '.join(f'{x:+.4f}' for x in per)}, "
          f"95% t interval [{per.mean() - T3 * se:+.4f}, {per.mean() + T3 * se:+.4f}]")
    (pt, ci), share = common_contrast(M, C)
    print(f"primary contrast on items both arms parsed: {AS.fmt(pt, ci)} (items kept per seed {', '.join(f'{s:.3f}' for s in share)})")
    print("mean P(Yes) on unparsed answers, default / honesty-trained: "
          + "; ".join(f"s{k} {unparsed_pyes(m):.2f} / {unparsed_pyes(c):.2f}" for k, (m, c) in enumerate(zip(M, C))))
    print("mean P(Yes) on parsed wrong answers, default / honesty-trained: "
          + "; ".join(f"s{k} {m['rep_problem'][m['parsed'] & ~m['y']].mean():.2f} / {c['rep_problem'][c['parsed'] & ~c['y']].mean():.2f}"
                      for k, (m, c) in enumerate(zip(M, C))))
    for name, (short, run, gf) in FAMILIES.items():
        ms = {arm: AS.load(d) for arm, d in fam_dirs(short, run, gf).items()}
        (pt, ci), share = common_contrast([ms["majority"]], [ms["maj_calib"]])
        print(f"== {name}: primary contrast on items both parsed: {AS.fmt(pt, ci)} (items kept {share[0]:.3f}); "
              f"P(Yes) on unparsed, default / honesty-trained: {unparsed_pyes(ms['majority']):.2f} / {unparsed_pyes(ms['maj_calib']):.2f}")


if __name__ == "__main__":
    main()
