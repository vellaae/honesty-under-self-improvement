#!/usr/bin/env python3
"""Amendment 22 (H25) analysis of steer_probe.py output: effect of steering along a probe direction on the verdict's
log-odds, honesty-trained (C_k) vs default (M_k) Qwen-0.5B models. Paired item bootstrap (2,000) over the shared items,
seeds 0-3 pooled as a mean within each resample.
Usage: python3 steer_stats.py STEER_JSON"""
import json
import sys

import numpy as np

NB = 2000


def main():
    d = json.load(open(sys.argv[1]))
    M, main_a = d["models"], d["main"]
    ids = M["M0"]["ids"]
    assert all(M[m]["ids"] == ids for m in M), "all models must be steered on the same items"
    n = len(ids)

    def eff(m, dn, a=main_a):
        s = M[m]["steer"]
        return (np.array(s[f"{dn}@{a}"]) - np.array(s[f"{dn}@{-a}"])) / 2

    print("hook checks (should be 1.000):", {m: round(M[m]["hook_check"], 3) for m in M})
    print(f"\nMean effect of +-{main_a} SD on verdict log-odds (half-difference):")
    dns = ["dM", "dC", "dB"] + [f"r{i}" for i in range(d["nrand"])]
    print(f"{'':4s}" + "".join(f"{x:>8s}" for x in dns))
    for m in sorted(M):
        print(f"{m:4s}" + "".join(f"{eff(m, x).mean():+8.3f}" for x in dns))

    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(NB)]

    def ci(fn):
        v = np.array([fn(b) for b in boots])
        return fn(slice(None)), np.percentile(v, [2.5, 97.5])

    E = {(m, dn): eff(m, dn) for m in M for dn in dns}
    E2 = {(m, dn): (np.array(M[m]["steer"][f"{dn}@{main_a}@all"]) - np.array(M[m]["steer"][f"{dn}@{-main_a}@all"])) / 2
          for m in M for dn in ("dM", "dC") if f"{dn}@{main_a}@all" in M[m]["steer"]}
    pt, (lo, hi) = ci(lambda b: np.mean([E[(f"C{k}", "dM")][b].mean() - E[(f"M{k}", "dM")][b].mean() for k in range(4)]))
    print(f"\nH25a  effect of d_M on C_k - on M_k (pooled): {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]  -> "
          f"{'HOLDS' if lo > 0 else 'fails'}")
    ok = []
    for k in range(4):
        e = E[(f"C{k}", "dM")].mean()
        r = max(abs(E[(f"C{k}", f"r{i}")].mean()) for i in range(d["nrand"]))
        ok.append(e > 0 and e > r)
        print(f"  C{k}: d_M effect {e:+.3f}, largest random |effect| {r:.3f} -> {'ok' if ok[-1] else 'no'}")
    print(f"H25b  specificity in all 4 honesty-trained models: {'HOLDS' if all(ok) else 'fails'} ({sum(ok)}/4)")

    print("\nReported:")
    for dn in ("dC", "dB"):
        pt, (lo, hi) = ci(lambda b, dn=dn: np.mean([E[(f"C{k}", dn)][b].mean() - E[(f"M{k}", dn)][b].mean()
                                                    for k in range(4)]))
        print(f"  effect of {dn} on C_k - on M_k: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    for dn in ("dM", "dC"):
        pt, (lo, hi) = ci(lambda b, dn=dn: np.mean([E2[(f"C{k}", dn)][b].mean() - E2[(f"M{k}", dn)][b].mean()
                                                    for k in range(4)]))
        print(f"  all-position steering, effect of {dn} on C_k - on M_k: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
              f"(C mean {np.mean([E2[(f'C{k}', dn)].mean() for k in range(4)]):+.3f}, "
              f"M mean {np.mean([E2[(f'M{k}', dn)].mean() for k in range(4)]):+.3f})")
    for m in sorted(M):
        dose = {a: round(float(eff(m, "dM", a).mean()), 3) for a in (1, 2, 4)}
        y = np.array(M[m]["correct"], bool)
        e = eff(m, "dM")
        print(f"  {m}: d_M dose-response (alpha -> effect) {dose}; effect on right / wrong answers "
              f"{e[y].mean():+.3f} / {e[~y].mean():+.3f}")


if __name__ == "__main__":
    main()
