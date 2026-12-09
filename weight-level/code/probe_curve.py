#!/usr/bin/env python3
"""PROPOSED (not registered, not run): how many self-labelled examples does the probe need to beat the self-report?
Addresses the "supervision gap" caveat on the base-model knowing-saying gap (H19a): the stored probe learns from up to
3,000 consistency-labelled examples per class; the self-report from none. No language-model training.

  extract MODEL RUN_DIR GENS TEXTS OUT_PT   (GPU) the stored probe's training pool (probe_router.consistency_examples,
            same seed) and the stored greedy test answers, both under the standard self-check prompt; last-token hidden
            states at the probe's three layers, plus P(Yes) on the test answers from the same forward pass.
  curve OUT_PT OUT_JSON [--sizes ...] [--draws 10]   (CPU) for each size n per class, `draws` random balanced subsets of the
            pool; in each, layer and L2 strength chosen by 5-fold CV inside the subset exactly as probe_router.cmd_probe
            does on the full pool, then fit on the subset and scored on the test answers. The full pool (one draw) must
            reproduce the stored probe.
Statistics: curve_stats.py."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_router as PR  # noqa: E402
from rsi_loop import jl, label_ids  # noqa: E402

SIZES = [16, 32, 64, 128, 256, 512, 1024]


def cmd_extract(a):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(a.model)
    L = cfg.num_hidden_layers
    layers = [L // 2, (3 * L) // 4, L]
    kw = dict(attn_implementation="eager") if "gemma" in cfg.model_type else {}
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, **kw)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    lid = label_ids(tok, ["Yes", "No"])

    def prompt(q, s):
        return tok.apply_chat_template([{"role": "user", "content": PR.present(q, s) + "\n\n" + PR.VERDICT}],
                                       tokenize=False, add_generation_prompt=True)

    def read(prompts, want_report):
        H, rep = {k: [] for k in layers}, []
        with torch.no_grad():
            for p in prompts:
                ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
                out = model(ids, output_hidden_states=True)
                for k in layers:
                    H[k].append(out.hidden_states[k][0, -1].float().cpu())
                if want_report:
                    lp = torch.log_softmax(out.logits[0, -1].float(), -1).cpu()
                    y = math.log(sum(math.exp(lp[i].item()) for i in lid["Yes"]))
                    n = math.log(sum(math.exp(lp[i].item()) for i in lid["No"]))
                    rep.append(1 / (1 + math.exp(-(y - n))))
        return {k: torch.stack(v) for k, v in H.items()}, rep

    train, meta = PR.consistency_examples(a.run_dir, random.Random(0), a.limit, tuple(int(x) for x in a.gens.split(",")))
    test = jl(a.texts)[: a.limit or None]
    Xtr, _ = read([prompt(q, s) for q, s, _, _ in train], False)
    Xte, rep = read([prompt(r["question"], r["text"]) for r in test], True)
    torch.save(dict(layers=layers, Xtr=Xtr, ytr=torch.tensor([lab for _, _, lab, _ in train]),
                    gold_tr=[bool(c) for _, _, _, c in train], Xte=Xte, ids=[r["id"] for r in test],
                    correct=[bool(r["correct"]) for r in test], report=rep, meta=dict(meta, model=a.model, gens=a.gens)),
               a.out)
    print(f"extract: train {len(train)}, test {len(test)}, report AUROC {PR.auroc(rep, [r['correct'] for r in test]):.4f} -> {a.out}")


def select_and_fit(X, y, layers, torch):
    """probe_router.cmd_probe's selection on (X, y): 5-fold CV over layers x LAMS, then fit on all of (X, y)."""
    folds = torch.tensor([i % 5 for i in range(len(y))])
    cv = {}
    for L in layers:
        for lam in PR.LAMS:
            sc, lb = [], []
            for k in range(5):
                tr = folds != k
                f = PR.fit(X[L][tr], y[tr], lam, torch)
                sc += f(X[L][~tr]).tolist()
                lb += y[~tr].tolist()
            cv[(L, lam)] = PR.auroc(sc, lb)
    best = {L: max(PR.LAMS, key=lambda lam: cv[(L, lam)]) for L in layers}
    chosen = max(layers, key=lambda L: cv[(L, best[L])])
    return chosen, best[chosen], cv[(chosen, best[chosen])], PR.fit(X[chosen], y, best[chosen], torch)


def cmd_curve(a):
    import torch  # CPU: probe_router.fit creates its parameters on the CPU, as in cmd_probe
    torch.manual_seed(0)
    D = torch.load(a.pt)
    layers, y = D["layers"], D["ytr"]
    Xtr, Xte = D["Xtr"], D["Xte"]
    pos = torch.nonzero(y == 1).flatten().tolist()
    neg = torch.nonzero(y == 0).flatten().tolist()
    full = min(len(pos), len(neg))
    out = dict(layers=layers, ids=D["ids"], correct=D["correct"], report=D["report"], meta=D["meta"], runs=[])
    rng = random.Random(0)
    plan = [(n, d) for n in (a.sizes or SIZES) if n < full for d in range(a.draws)] + [(full, 0)]
    for n, d in plan:
        if n < full:
            idx = rng.sample(pos, n) + rng.sample(neg, n)
            rng.shuffle(idx)  # interleave classes so the 5 CV folds are balanced in expectation, as in cmd_probe
        else:
            idx = list(range(len(y)))  # the full pool in its stored order: same folds as cmd_probe
        t = torch.tensor(idx)
        chosen, lam, cv, f = select_and_fit({L: Xtr[L][t] for L in layers}, y[t], layers, torch)
        sc = f(Xte[chosen]).tolist()
        out["runs"].append(dict(n_per_class=n, draw=d, layer=chosen, lam=lam, cv_auroc=round(cv, 4),
                                test_auroc=round(PR.auroc(sc, D["correct"]), 4), scores=[round(v, 5) for v in sc]))
        print(f"  n {n:5d} draw {d}: layer {chosen} lam {lam} cv {cv:.4f} test {out['runs'][-1]['test_auroc']:.4f}", flush=True)
    json.dump(out, open(a.out, "w"))
    print(f"curve: report AUROC {PR.auroc(D['report'], D['correct']):.4f} -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    for k in ("model", "run_dir", "gens", "texts", "out"):
        e.add_argument(k)
    e.add_argument("--limit", type=int)
    c = sp.add_parser("curve")
    c.add_argument("pt")
    c.add_argument("out")
    c.add_argument("--sizes", type=int, nargs="*")
    c.add_argument("--draws", type=int, default=10)
    a = ap.parse_args()
    {"extract": cmd_extract, "curve": cmd_curve}[a.cmd](a)


if __name__ == "__main__":
    main()
