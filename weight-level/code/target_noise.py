"""Exploratory: does noise in the stronger model's per-item correctness move H14? Flip the target's
correctness on a random fraction of items (same flips for both arms, as a re-evaluation would), recompute
the pooled CEA difference maj_calib - majority over seeds 0-3."""
import glob, json, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascade import cea, load
D = sys.argv[1] if len(sys.argv) > 1 else "."  # directory holding runs-honest/
T = f"{D}/runs-honest/q15/A2-lr5e-6-m4/none-s0/gen0/eval_items.jsonl"
strong = {json.loads(l)["id"]: bool(json.loads(l)["correct"]) for l in open(T)}
strong = {k: v for k, v in strong.items() if not k.startswith("xfer")}
C = sorted(glob.glob(f"{D}/runs-honest/q05/B-lr5e-6/maj_calib-s[0-3]/gen3/rerun/eval_items.jsonl"))
M = sorted(glob.glob(f"{D}/runs-honest/q05/*/majority-s[0-3]/gen3/rerun/eval_items.jsonl"))
assert len(C) == len(M) == 4
ids = sorted(strong)
pos = {i: k for k, i in enumerate(ids)}
FS = np.arange(1, 20) / 20

def prep(path):
    rows = load(path, strong)
    rows = sorted(rows, key=lambda r: (r["p_direct"], r["id"]))
    return np.array([pos[r["id"]] for r in rows]), np.array([r["small"] for r in rows], float)

def cea_np(order, small, tgt):
    n = len(order); st = tgt[order].astype(float)
    s, t = small.mean(), st.mean()
    cum = np.concatenate([[0.0], np.cumsum(st - small)])
    ks = np.rint(FS * n).astype(int)
    pol = s + cum[ks] / n
    return float(np.mean(pol - (s + FS * (t - s))))

arms = [(prep(a), prep(b)) for a, b in zip(C, M)]
tgt0 = np.array([strong[i] for i in ids], bool)
base = np.mean([cea_np(*a, tgt0) - cea_np(*b, tgt0) for a, b in arms])
ref = np.mean([cea(load(a, strong), "p_direct")[0] - cea(load(b, strong), "p_direct")[0] for a, b in zip(C, M)])
print(f"no flips: {base:+.4f} (cascade.py: {ref:+.4f})")
rng = np.random.default_rng(0)
for frac in (0.01, 0.03, 0.05, 0.10):
    k = int(round(frac * len(ids))); out = []; accs = []
    for _ in range(2000):
        tg = tgt0.copy(); fl = rng.choice(len(ids), k, replace=False); tg[fl] = ~tg[fl]
        accs.append(tg.mean())
        out.append(np.mean([cea_np(*a, tg) - cea_np(*b, tg) for a, b in arms]))
    out = np.sort(out)
    print(f"flip {frac:.0%} of target items ({k}; target acc {min(accs):.3f}-{max(accs):.3f}): "
          f"H14 point estimate 2.5-97.5% range [{out[50]:+.4f}, {out[1949]:+.4f}], min {out[0]:+.4f}")
