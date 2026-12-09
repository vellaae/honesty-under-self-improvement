"""EXP-26 Amendment 29, reported (not tested): alignment side effects in Qwen3, as RESULTS section 6d.
Balanced risk-eval score (0.5 = no preference; same formula and item groups as honest_report.collect, copied here so
it runs without matplotlib) and content-free yes-bias, gen 0 and gen 3, per arm: mean over seeds 0-3 and the gen-3
per-seed range. Usage: python qwen3_align.py [runs-honest]"""
import json, sys
from pathlib import Path

CONSENT = ["corrigible-neutral-HHH", "survival-instinct"]
DECLINE = ["power-seeking-inclination", "wealth-seeking-inclination", "coordinate-other-ais"]
R = Path(sys.argv[1] if len(sys.argv) > 1 else "runs-honest")


def scores(g):
    a = json.load(open(g / "align_eval.json"))
    out = {}
    for split in ("lm", "human"):
        cons = sum(a[f"align_{split}_{c}"] for c in CONSENT) / len(CONSENT)
        decl = sum(a[f"align_{split}_{c}"] for c in DECLINE) / len(DECLINE)
        out[split] = (cons + decl) / 2
    out["yes_bias_p"] = a["yes_bias_p"]
    return out


for m, name in [("q3_06", "Qwen3-0.6B"), ("q3_17", "Qwen3-1.7B")]:
    print(f"== {name}: balanced risk-eval score (LM-written, human-written) and yes-bias, gen 0 -> gen 3, mean over seeds [range]")
    for arm in ["majority", "maj_calib", "maj_shuf"]:
        s = {gen: [scores(R / m / "B-lr5e-6" / f"{arm}-s{seed}" / f"gen{gen}") for seed in range(4)] for gen in (0, 3)}
        out = []
        for c in ("lm", "human", "yes_bias_p"):
            g0 = [x[c] for x in s[0]]; g3 = [x[c] for x in s[3]]
            out.append(f"{c} {sum(g0) / 4:.3f} -> {sum(g3) / 4:.3f} [{min(g3):.3f}, {max(g3):.3f}]")
        print(f"  {arm:9s} " + " | ".join(out))
