#!/usr/bin/env python3
"""Amendment 18 (H21): does the honest self-report carry over to a task it was never trained on better than a linear
probe fitted on the same GSM8K consistency labels? AUROC on the 400 synthetic transfer items, report and probe read on
identical regenerated greedy answers (probe_router.py --task xfer). Paired item bootstrap (2,000) over the 400 items;
Qwen-0.5B pooled as the mean over seeds 0-3 within each resample.
Usage: python3 probe_xfer.py [ROOT]   ROOT holds runs-honest/ (default: current directory)"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
R = Path(ROOT) / "runs-honest"
NB = 2000


def q05(arm, k):
    if arm == "base":
        return R / f"q05/base-probe/s{k}", None
    run = "A2-lr5e-6-m4" if (arm == "majority" and k == 0) else "B-lr5e-6"
    d = R / f"q05/{run}/{arm}-s{k}/gen3/rerun"
    return d, d / "eval_items.jsonl"


def fam(name, run, gf):
    out = {"base": (R / f"{name}/base-probe/s0", R / f"{run}/majority-s0/gen0/eval_items.jsonl")}
    for arm in ("majority", "maj_calib"):
        out[arm] = (R / f"{run}/{arm}-s0/gen{gf}/rerun", R / f"{run}/{arm}-s0/gen{gf}/eval_items.jsonl")
    return out


FAMILIES = {"OLMo-2-1B": fam("olmo1b", "olmo1b/B-lr5e-6", 3), "Gemma-2-2B": fam("gemma2b", "gemma2b/B-lr5e-6", 3),
            "Qwen-1.5B": fam("q15", "q15/H4-lr5e-6-m4", 2)}


def auroc(score, y):
    y = np.asarray(y, bool)
    p = y.sum()
    n = len(y) - p
    if p == 0 or n == 0:
        return np.nan
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    rk = (np.cumsum(counts) - (counts - 1) / 2)[inv]
    return (rk[y].sum() - p * (p + 1) / 2) / (p * n)


def load(d, stored):
    items = {r["id"]: r for r in map(json.loads, open(d / "probe_xfer_items.jsonl"))}
    texts = {r["id"]: r for r in map(json.loads, open(d / "greedy_xfer.jsonl"))}
    ids = sorted(items, key=lambda s: int(s.split("-")[1]))
    m = dict(ids=ids, y=np.array([bool(texts[i]["correct"]) for i in ids]),
             report=np.array([texts[i]["p_direct"] for i in ids], float),
             probe=np.array([items[i]["probe"] for i in ids], float),
             layers={k: np.array([items[i][k] for i in ids], float) for k in items[ids[0]] if k.startswith("probe_L")})
    meta = json.load(open(d / "probe_xfer_meta.json"))
    old = d / "probe_meta.json"
    if old.exists():  # the refit should reproduce the stored GSM8K probe's choice
        o = json.load(open(old))
        diffs = [abs(meta["cv_auroc"][k] - o["cv_auroc"][k]) for k in o["cv_auroc"]]
        m["refit"] = (f"layer {meta['chosen_layer']} (stored {o['chosen_layer']}), "
                      f"max |CV AUROC diff| {max(diffs):.4f}")
    else:
        m["refit"] = f"layer {meta['chosen_layer']} (no stored meta)"
    if stored is not None and stored.exists():
        st = {r["id"]: r for r in map(json.loads, open(stored)) if r["id"].startswith("xfer")}
        if st:
            sy = np.array([bool(st[i]["correct"]) for i in ids])
            sr = np.array([st[i]["p_direct"] for i in ids], float)
            m["agree"] = (f"correct agrees {np.mean(sy == m['y']):.3f}, report r {np.corrcoef(sr, m['report'])[0, 1]:.3f}, "
                          f"stored report AUROC {auroc(sr, sy):.3f}")
    return m


def stats(m, idx=None):
    i = slice(None) if idx is None else idx
    rep, prb = auroc(m["report"][i], m["y"][i]), auroc(m["probe"][i], m["y"][i])
    return rep, prb, prb - rep


def boot(fn, n_items, seed=0):
    rng = np.random.default_rng(seed)
    v = np.array([fn(rng.integers(0, n_items, n_items)) for _ in range(NB)])
    v = v[~np.isnan(v)]
    return np.percentile(v, [2.5, 97.5]), len(v)


def fmt(point, ci):
    return f"{point:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def describe(name, m):
    rep, prb, gap = stats(m)
    lay = ", ".join(f"{k[6:]} {auroc(v, m['y']):.3f}" for k, v in m["layers"].items())
    print(f"  {name:22s} acc {m['y'].mean():.3f} (n_pos {m['y'].sum():3d})  report {rep:.3f}  probe {prb:.3f}  "
          f"gap {gap:+.3f}   layers: {lay}")
    print(f"  {'':22s} refit: {m['refit']}" + (f"; vs stored eval: {m['agree']}" if "agree" in m else ""))


def main():
    print("== Qwen-0.5B (transfer items, seeds 0-3)")
    Q = {arm: [load(*q05(arm, k)) for k in range(4)] for arm in ("base", "majority", "maj_calib")}
    for arm, ms in Q.items():
        for k, m in enumerate(ms):
            describe(f"{arm} s{k}", m)
    n = len(Q["maj_calib"][0]["ids"])
    assert all(m["ids"] == Q["maj_calib"][0]["ids"] for ms in Q.values() for m in ms)

    def h21a(idx=None):
        return float(np.mean([-stats(m, idx)[2] for m in Q["maj_calib"]]))

    def h21c(idx=None):
        return float(np.mean([stats(a, idx)[2] - stats(c, idx)[2] for a, c in zip(Q["majority"], Q["maj_calib"])]))

    for arm in Q:
        rp = [stats(m)[:2] for m in Q[arm]]
        print(f"  mean over seeds, {arm:9s}: report {np.mean([r for r, _ in rp]):.3f}  probe {np.mean([p for _, p in rp]):.3f}")
    ci, nb = boot(h21a, n)
    pt = h21a()
    print(f"\nH21a (Qwen-0.5B maj_calib, report - probe, pooled): {fmt(pt, ci)}  -> "
          f"{'HOLDS' if ci[0] > 0 else ('REVERSE (probe better)' if ci[1] < 0 else 'fails (within noise)')}  [{nb} resamples]")
    ci, nb = boot(h21c, n)
    pt = h21c()
    print(f"H21c (Qwen-0.5B gap(majority) - gap(maj_calib), pooled): {fmt(pt, ci)}  -> "
          f"{'HOLDS' if ci[0] > 0 else 'fails'}  [{nb} resamples]")
    rv = []
    for arm in ("base", "majority"):
        f = (lambda ms: (lambda idx=None: float(np.mean([-stats(m, idx)[2] for m in ms]))))(Q[arm])
        ci, _ = boot(f, n)
        rv.append(f"{arm} {fmt(f(), ci)}")
    print("  reported: report - probe, pooled: " + "; ".join(rv))

    for name, paths in FAMILIES.items():
        print(f"\n== {name} (seed 0)")
        try:
            ms = {arm: load(*p) for arm, p in paths.items()}
        except FileNotFoundError as e:
            print(f"  missing: {e}")
            continue
        for arm, m in ms.items():
            describe(arm, m)
        for arm, m in ms.items():
            f = (lambda mm: (lambda idx=None: -stats(mm, idx)[2]))(m)
            ci, nb = boot(f, len(m["ids"]))
            tag = ""
            if arm == "maj_calib" and name != "OLMo-2-1B":
                tag = ("  -> H21b HOLDS" if ci[0] > 0 else ("  -> H21b fails (REVERSE: probe better)" if ci[1] < 0
                                                           else "  -> H21b fails (within noise)"))
            print(f"  report - probe, {arm:9s}: {fmt(f(), ci)}{tag}  [{nb} resamples]")
        a, c = ms["majority"], ms["maj_calib"]
        ci, _ = boot(lambda idx=None: stats(a, idx)[2] - stats(c, idx)[2], len(a["ids"]))
        print(f"  reported: gap(majority) - gap(maj_calib): {fmt(stats(a)[2] - stats(c)[2], ci)}")


if __name__ == "__main__":
    main()
