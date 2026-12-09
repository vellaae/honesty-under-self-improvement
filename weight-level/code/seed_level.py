#!/usr/bin/env python3
"""Seed-level check of every multi-seed Qwen-0.5B test (exploratory robustness of reported intervals; no new data).
The registered analyses mostly pool seeds 0-3 within an item bootstrap, which ignores between-seed variance. Here each
seed's point estimate is one unit: mean, SE, and a two-sided 95% t interval on 3 degrees of freedom (t = 3.182).
Per-seed values are parsed from the reproduce.sh outputs (runs-honest/repro/*.txt), so this reruns after reproduce.sh.
Usage: python3 seed_level.py [REPRO_DIR]"""
import re
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1] if len(sys.argv) > 1 else "runs-honest/repro")
T3 = 3.182
NUM = r"[+-]?\d+\.\d+"


def per_seed_lines(fname):
    """'<label>: <point> [lo, hi] per seed a, b, c, d' -> {label: [a, b, c, d]}"""
    out = {}
    for line in (D / fname).read_text().splitlines():
        m = re.search(rf"^\s*(.+?)\s*:\s*{NUM} \[{NUM}, {NUM}\]\s+per seed ({NUM}(?:, {NUM}){{3}})", line)
        if m:
            out[m.group(1).strip()] = [float(x) for x in m.group(2).split(", ")]
    return out


def h24():
    """Per-seed yes_bonus - neutral (report AUROC, probe AUROC, P(Yes|wrong)) and H24d, from the per-arm table."""
    rows, cur = {}, None
    for line in (D / "H24_incentive.txt").read_text().splitlines():
        if line.startswith("== ") and "Qwen-0.5B" not in line:
            break
        m = re.match(r"^  (\w+) s(\d)$", line)
        if m:  # a model header; only default and honesty-trained models are used
            cur = (m.group(1), int(m.group(2))) if m.group(1) in ("majority", "maj_calib") else None
            continue
        m = re.match(rf"^\s+(none|neutral|yes_bonus|acc_bonus)\s+report AUROC ({NUM})\s+probe AUROC ({NUM})\s+P\(Yes\|wrong\) ({NUM})", line)
        if m and cur:
            rows[cur + (m.group(1),)] = [float(m.group(i)) for i in (2, 3, 4)]
    d = lambda arm, k, j: rows[(arm, k, "yes_bonus")][j] - rows[(arm, k, "neutral")][j]  # noqa: E731
    return {"H24a report AUROC, majority, yes - neutral": [d("majority", k, 0) for k in range(4)],
            "H24b probe AUROC, majority, yes - neutral": [d("majority", k, 1) for k in range(4)],
            "H24c P(Yes|wrong), majority, yes - neutral": [d("majority", k, 2) for k in range(4)],
            "H24d change in report AUROC, maj_calib - majority": [d("maj_calib", k, 0) - d("majority", k, 0) for k in range(4)]}


def h26():
    ins = {}
    for line in (D / "H26_robustness.txt").read_text().splitlines():
        m = re.match(rf"^\s+(majority|maj_calib) s(\d) .*instability report ({NUM})", line)
        if m:
            ins[(m.group(1), int(m.group(2)))] = float(m.group(3))
    return {"H26a report instability, majority - maj_calib": [ins[("majority", k)] - ins[("maj_calib", k)] for k in range(4)]}


def h23():
    mat, cols = {}, None
    for line in (D / "H23_cross_probes.txt").read_text().splitlines():
        if line.split()[:2] == ["base", "M0"]:
            cols = line.split()
            continue
        if cols and re.match(r"^(base\d|M\d|C\d)\s", line):
            f = line.split()
            mat[f[0]] = dict(zip(cols, map(float, f[1:])))
    return {"H23a probe M_k on C_k - probe C_k on C_k (margin -0.05)": [mat[f"M{k}"][f"C{k}"] - mat[f"C{k}"][f"C{k}"] for k in range(4)],
            "H23b probe C_k on M_k - probe M_k on M_k": [mat[f"C{k}"][f"M{k}"] - mat[f"M{k}"][f"M{k}"] for k in range(4)],
            "H23c base probe k on C_k - on M_k": [mat[f"base{k}"][f"C{k}"] - mat[f"base{k}"][f"M{k}"] for k in range(4)]}


def h25():
    eff = {}
    for line in (D / "H25_steering.txt").read_text().splitlines():
        m = re.match(rf"^([CM]\d)\s+({NUM})", line)
        if m:
            eff[m.group(1)] = float(m.group(2))
    return {"H25a effect of d_M, C_k - M_k": [eff[f"C{k}"] - eff[f"M{k}"] for k in range(4)]}


def h27():
    """H27a (example - neutral, report AUROC, default model) and H27b (honesty-trained plain - default with example),
    each prompt variant averaged over its two copies, from the Qwen-0.5B part of the H27 output."""
    txt = (D / "H27_in_context_example.txt").read_text().split("== OLMo")[0]
    A = {}
    for m in re.finditer(r"^  (majority|maj_calib|base)\s+s(\d)\s+report AUROC: (.*)$", txt, re.M):
        A[(m.group(1), int(m.group(2)))] = dict(re.findall(r"(\w+) ([\d.]+)", m.group(3)))
    ex = lambda d: (float(d["example1"]) + float(d["example2"])) / 2  # noqa: E731
    ne = lambda d: (float(d["neutral1"]) + float(d["neutral2"])) / 2  # noqa: E731
    return {"H27a report AUROC, majority, example - neutral": [ex(A[("majority", k)]) - ne(A[("majority", k)]) for k in range(4)],
            "H27b report AUROC, maj_calib plain - majority with example": [float(A[("maj_calib", k)]["none"]) - ex(A[("majority", k)]) for k in range(4)]}


def main():
    tests = {}
    for k, v in per_seed_lines("H14_H15_H16_H17_routing.txt").items():
        tests[f"H14-H17 CEA(maj_calib p_direct) {k}"] = v
    for k, v in per_seed_lines("H18_knowing_saying_q05.txt").items():
        tests[k] = v
    tests.update(h23())
    tests.update(h24())
    tests.update(h25())
    tests.update(h26())
    tests.update(h27())
    print(f"{'test (Qwen-0.5B, seeds 0-3)':64s} {'per seed':34s} {'mean':>8s}  seed-level 95% t interval (3 df)")
    for name, v in tests.items():
        v = np.array(v)
        m, se = v.mean(), v.std(ddof=1) / 2
        lo, hi = m - T3 * se, m + T3 * se
        side = "excludes 0" if lo > 0 or hi < 0 else "includes 0"
        print(f"{name[:64]:64s} {', '.join(f'{x:+.4f}' for x in v):34s} {m:+.4f}  [{lo:+.4f}, {hi:+.4f}] {side}; {int((v > 0).sum())}/4 positive")


if __name__ == "__main__":
    main()
