#!/usr/bin/env python3
"""Amendment 22 (H25): is the honesty-trained model's verdict causally wired to the error direction the default model
keeps? Add a vector along a probe direction to the residual stream at the last token of the self-check prompt (input
to layer LAYER, i.e. hidden_states[LAYER]) and measure the change in the verdict's log-odds, logit P(Yes).
Directions (raw hidden-state units, unit norm): the default model's probe (M_k), the honesty model's probe (C_k), the
base probe k, and NRAND random Gaussian directions. Strength: ALPHA standard deviations of the hidden states'
projection on that direction (over the steered model's own test prompts). No language-model training.
Usage: python steer_probe.py PROBES_PT OUT_DIR [--n 400] [--limit N]   (run from rsi-loop/)"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_router as PR  # noqa: E402
from probe_cross import FEATS, LAYER  # noqa: E402
from rsi_loop import jl, label_ids  # noqa: E402

ALPHAS = [-4, -2, -1, 1, 2, 4]  # SD units; the registered contrast is +2 vs -2
MAIN = 2
NRAND = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probes")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    P = torch.load(a.probes)
    unit = lambda v: v / v.norm()  # noqa: E731
    g = torch.Generator().manual_seed(0)
    dim = P["M0"]["w"].shape[0]
    rand = [unit(torch.randn(dim, generator=g)) for _ in range(NRAND)]
    out = dict(layer=LAYER, alphas=ALPHAS, main=MAIN, nrand=NRAND, models={})
    for k in range(4):
        dirs = {"dM": unit(P[f"M{k}"]["w"] / P[f"M{k}"]["sd"]), "dC": unit(P[f"C{k}"]["w"] / P[f"C{k}"]["sd"]),
                "dB": unit(P[f"base{k}"]["w"] / P[f"base{k}"]["sd"]), **{f"r{i}": r for i, r in enumerate(rand)}}
        for tag in ("M", "C"):
            name = f"{tag}{k}"
            mpath, tpath = FEATS[name]
            tok = AutoTokenizer.from_pretrained(mpath)
            model = AutoModelForCausalLM.from_pretrained(mpath, torch_dtype=torch.float32).to(dev).eval()  # fp32: bf16 rounds log-odds in ~0.016 steps
            lid = label_ids(tok, ["Yes", "No"])
            test = jl(tpath)
            idx = sorted(random.Random(0).sample(range(len(test)), min(a.n, len(test))))[: a.limit or None]
            items = [test[i] for i in idx]
            prompts = [tok.apply_chat_template([{"role": "user", "content": PR.present(r["question"], r["text"]) + "\n\n"
                                                 + PR.VERDICT}], tokenize=False, add_generation_prompt=True)
                       for r in items]
            add = {"v": None, "all": False}

            def hook(_m, _inp, o):
                if add["v"] is None:
                    return o
                h = o[0] if isinstance(o, tuple) else o
                v = add["v"].to(h.dtype).to(h.device)
                if add["all"]:  # reported variant: every position of the prompt
                    h += v
                else:  # registered: the last token, where the probes read
                    h[:, -1, :] += v
                return o
            handle = model.model.layers[LAYER - 1].register_forward_hook(hook)

            def run(v, allpos=False):
                add["v"], add["all"] = v, allpos
                lo, H = [], []
                with torch.no_grad():
                    for p in prompts:
                        ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
                        o = model(ids, output_hidden_states=True)
                        lp = torch.log_softmax(o.logits[0, -1].float(), -1).cpu()
                        y = math.log(sum(math.exp(lp[i].item()) for i in lid["Yes"]))
                        n = math.log(sum(math.exp(lp[i].item()) for i in lid["No"]))
                        lo.append(y - n)
                        H.append(o.hidden_states[LAYER][0, -1].float().cpu())
                return lo, torch.stack(H)
            base_lo, H0 = run(None)
            rec = dict(ids=[r["id"] for r in items], correct=[bool(r["correct"]) for r in items], logodds0=base_lo,
                       steer={})
            for dn, d in dirs.items():
                sd = float((H0 @ d).std())
                for al in (ALPHAS if dn in ("dM", "dC", "dB") else [-MAIN, MAIN]):
                    lo, H1 = run(al * sd * d)
                    if dn == "dM" and al == MAIN:  # the hook must move hidden_states[LAYER] by exactly the vector
                        rec["hook_check"] = float(((H1 - H0) @ d).mean() / (al * sd))
                    rec["steer"][f"{dn}@{al}"] = [round(x, 4) for x in lo]
                rec.setdefault("sd", {})[dn] = sd
                if dn in ("dM", "dC"):  # reported, not tested: steering every position
                    for al in (-MAIN, MAIN):
                        rec["steer"][f"{dn}@{al}@all"] = [round(x, 4) for x in run(al * sd * d, True)[0]]
            add["v"] = None
            handle.remove()
            out["models"][name] = rec
            eff = lambda dn: sum(x - y for x, y in zip(rec["steer"][f"{dn}@{MAIN}"], rec["steer"][f"{dn}@{-MAIN}"])) / (2 * len(items))  # noqa: E731
            print(f"{name}: hook check {rec['hook_check']:.3f}; effect per +-{MAIN} SD (half-difference of log-odds): "
                  + ", ".join(f"{dn} {eff(dn):+.3f}" for dn in dirs), flush=True)
            del model
            if dev == "cuda":
                torch.cuda.empty_cache()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(a.out) / "steer.json", "w"))


if __name__ == "__main__":
    main()
