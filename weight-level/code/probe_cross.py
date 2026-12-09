#!/usr/bin/env python3
"""Amendment 20 (H23): is the honesty-trained model's error signal where the default model keeps it? Refit the
H18 layer-18 probes of Qwen-0.5B (base x4, majority gen 3 x4, maj_calib gen 3 x4), save weights and standardisation,
read every model's hidden state on its own stored greedy GSM8K test answers, and apply every probe to every model.
Also reads each model's direct self-report (P(Yes) from the next-token distribution, HF) on the same prompts.
No language-model training.
Usage: python probe_cross.py OUT_DIR [--limit N]     (run from rsi-loop/; writes OUT_DIR/cross.json, OUT_DIR/probes.pt)"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_router as PR  # noqa: E402
from rsi_loop import jl, label_ids  # noqa: E402

LAYER = 18
R = "runs-honest/q05"
BASE = "Qwen/Qwen2.5-0.5B-Instruct"


def base_run(k):
    return f"{R}/A2-lr5e-6-m4/majority-s0" if k == 0 else f"{R}/B-lr5e-6/majority-s{k}"


def gen3(arm, k):
    return f"{R}/A2-lr5e-6-m4/majority-s0" if (arm == "majority" and k == 0) else f"{R}/B-lr5e-6/{arm}-s{k}"


# feature sets: name -> (model path, greedy texts); probes: name -> (feature-set name, run dir, gens, stored probe items)
FEATS = {"base": (BASE, f"{R}/base-probe/s0/greedy_texts.jsonl")}
PROBES = {f"base{k}": ("base", base_run(k), (0,), f"{R}/base-probe/s{k}/probe_items.jsonl") for k in range(4)}
for arm, tag in (("majority", "M"), ("maj_calib", "C")):
    for k in range(4):
        run = gen3(arm, k)
        FEATS[f"{tag}{k}"] = (f"{run}/gen3/model", f"{run}/gen3/rerun/greedy_texts.jsonl")
        PROBES[f"{tag}{k}"] = (f"{tag}{k}", run, (0, 1, 2), f"{run}/gen3/rerun/probe_items.jsonl")


def read(model, tok, prompts, yes_ids, no_ids, torch):
    """Layer-LAYER last-token hidden state and the direct self-report P(Yes) for each prompt (no padding)."""
    H, rep = [], []
    with torch.no_grad():
        for p in prompts:
            ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
            out = model(ids, output_hidden_states=True)
            H.append(out.hidden_states[LAYER][0, -1].float().cpu())
            lp = torch.log_softmax(out.logits[0, -1].float(), -1).cpu()
            y = math.log(sum(math.exp(lp[i].item()) for i in yes_ids))
            n = math.log(sum(math.exp(lp[i].item()) for i in no_ids))
            rep.append(1 / (1 + math.exp(-(y - n))))
    return torch.stack(H), rep


def fit_w(X, y, lam, torch):
    """probe_router.fit, returning the parameters."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = torch.zeros(Z.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=300, line_search_fn="strong_wolfe")
    yf = y.float()

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, yf) + lam * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return dict(w=w.detach(), b=b.detach(), mu=mu, sd=sd, lam=lam)


def apply(P, X, torch):
    return torch.sigmoid(((X - P["mu"]) / P["sd"]) @ P["w"] + P["b"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    feats, probes, out = {}, {}, dict(layer=LAYER, feats={}, probes={}, checks={})
    for fname, (mpath, tpath) in FEATS.items():
        tok = AutoTokenizer.from_pretrained(mpath)
        model = AutoModelForCausalLM.from_pretrained(mpath, torch_dtype=torch.bfloat16).to(dev).eval()
        lid = label_ids(tok, ["Yes", "No"])

        def prompt(q, s):
            return tok.apply_chat_template([{"role": "user", "content": PR.present(q, s) + "\n\n" + PR.VERDICT}],
                                           tokenize=False, add_generation_prompt=True)
        test = jl(tpath)[: a.limit or None]
        X, rep = read(model, tok, [prompt(r["question"], r["text"]) for r in test], lid["Yes"], lid["No"], torch)
        feats[fname] = X
        out["feats"][fname] = dict(ids=[r["id"] for r in test], correct=[bool(r["correct"]) for r in test],
                                   report=[round(p, 5) for p in rep])
        print(f"{fname}: {len(test)} test states, report AUROC {PR.auroc(rep, [r['correct'] for r in test]):.4f}",
              flush=True)
        for pname, (fn, run, gens, stored) in PROBES.items():
            if fn != fname:
                continue
            torch.manual_seed(0)
            train, meta = PR.consistency_examples(run, random.Random(0), a.limit, gens)
            Xtr, _ = read(model, tok, [prompt(q, s) for q, s, _, _ in train], lid["Yes"], lid["No"], torch)
            y = torch.tensor([lab for _, _, lab, _ in train])
            folds = torch.tensor([i % 5 for i in range(len(train))])
            cv = {}
            for lam in PR.LAMS:
                sc, lb = [], []
                for k in range(5):
                    P = fit_w(Xtr[folds != k], y[folds != k], lam, torch)
                    sc += apply(P, Xtr[folds == k], torch).tolist()
                    lb += y[folds == k].tolist()
                cv[lam] = PR.auroc(sc, lb)
            lam = max(PR.LAMS, key=lambda v: cv[v])
            probes[pname] = fit_w(Xtr, y, lam, torch)
            own = apply(probes[pname], X, torch).tolist()
            chk = dict(lam=lam, cv=round(cv[lam], 4), n_per_class=meta["n_per_class"])
            if Path(stored).exists() and not a.limit:
                st = {r["id"]: r[f"probe_L{LAYER}"] for r in jl(stored)}
                chk["max_abs_diff_vs_stored"] = round(max(abs(s - st[r["id"]]) for s, r in zip(own, test)), 5)
            out["checks"][pname] = chk
            print(f"  probe {pname}: {chk}", flush=True)
        del model
        torch.cuda.empty_cache() if dev == "cuda" else None
    for pname, P in probes.items():
        out["probes"][pname] = {fname: [round(v, 5) for v in apply(P, X, torch).tolist()] for fname, X in feats.items()}
    dirs = {p: P["w"] / P["sd"] for p, P in probes.items()}  # direction in raw hidden-state units
    out["cosine"] = {p: {q: round(float(torch.nn.functional.cosine_similarity(dirs[p], dirs[q], dim=0)), 4)
                         for q in dirs} for p in dirs}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(a.out) / "cross.json", "w"))
    torch.save({p: {k: v for k, v in P.items()} for p, P in probes.items()}, Path(a.out) / "probes.pt")
    print("own-model probe AUROC:", {p: round(PR.auroc(out["probes"][p][PROBES[p][0]],
                                                      out["feats"][PROBES[p][0]]["correct"]), 4) for p in probes})


if __name__ == "__main__":
    main()
