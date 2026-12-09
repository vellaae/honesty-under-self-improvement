#!/usr/bin/env python3
"""EXP-26 Amendment 31: re-score the direct self-report at full precision on stored greedy answer texts.

For each (model, texts) pair: the exact self-check prompt the probe reads (render_chat + present + VERDICT), one bf16
forward pass in transformers, the full next-token distribution at the last position. Per item it writes
  logodds    log P(Yes) - log P(No), each summed over the token variants of rsi_loop.label_ids, unrounded;
  p_emul     the stored method emulated on the same distribution: only the top-20 tokens count, a label with no
             variant among them gets log-probability -30, P(Yes) = sigmoid(Yes - No) rounded to 4 decimals
             (rsi_loop.label_logprobs + honest_loop.cmd_eval);
  correct    the correctness of that text, as stored by the probe stage.
No training. Usage:
  python report_fullvocab.py MODEL TEXTS_JSONL OUT_JSONL [--limit N] [--special-tokens]
  python report_fullvocab.py --all            (every Amendment 31 model, skipping outputs that already exist)
  python report_fullvocab.py --gemma-dbos     (Amendment 32: the three Gemma models tokenized as vLLM tokenizes a text
                                               prompt, add_special_tokens=True, which repeats Gemma's <bos>; writes
                                               report_items_dbos.jsonl next to report_items.jsonl)
--special-tokens tokenizes with add_special_tokens=True; the default (False) is unchanged from Amendment 31."""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from honest_loop import VERDICT, present  # noqa: E402
from rsi_loop import dump, jl, label_ids, render_chat  # noqa: E402

R = Path("runs-honest")


def jobs():
    out = []
    for t, base in (("q3_06", "Qwen/Qwen3-0.6B"), ("q3_17", "Qwen/Qwen3-1.7B")):
        bp = R / t / "base-probe/s0"
        out.append((base, bp / "greedy_texts.jsonl", bp / "report_items.jsonl"))
        for arm in ("majority", "maj_calib"):
            for s in range(4):
                g = R / t / f"B-lr5e-6/{arm}-s{s}/gen3"
                out.append((str(g / "model"), g / "rerun/greedy_texts.jsonl", g / "rerun/report_items.jsonl"))
    bp = R / "gemma2b/base-probe/s0"
    out.append(("google/gemma-2-2b-it", bp / "greedy_texts.jsonl", bp / "report_items.jsonl"))
    for arm in ("majority", "maj_calib"):
        g = R / f"gemma2b/B-lr5e-6/{arm}-s0/gen3"
        out.append((str(g / "model"), g / "rerun/greedy_texts.jsonl", g / "rerun/report_items.jsonl"))
    return out


def gemma_dbos_jobs():  # Amendment 32: the Gemma entries of jobs(), written to report_items_dbos.jsonl
    return [(m, t, o.with_name("report_items_dbos.jsonl")) for m, t, o in jobs() if "gemma" in str(t)]


def score(model_name, texts_path, out_path, limit=None, special_tokens=False):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    cfg = AutoConfig.from_pretrained(model_name)
    kw = dict(attn_implementation="eager") if "gemma" in cfg.model_type else {}  # Gemma-2 logit softcapping, as probe_router
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, **kw).to(dev).eval()
    ids = label_ids(tok, ["Yes", "No"])
    rows = jl(texts_path)[: limit or None]
    out = []
    with torch.no_grad():
        for i, r in enumerate(rows):
            p = render_chat(tok, [{"role": "user", "content": present(r["question"], r["text"]) + "\n\n" + VERDICT}])
            x = tok(p, return_tensors="pt", add_special_tokens=special_tokens).input_ids.to(dev)
            if i == 0:
                print(f"  first ids {x[0, :4].tolist()} (add_special_tokens={special_tokens})", flush=True)
            lp = torch.log_softmax(model(x).logits[0, -1].float(), dim=-1)
            full = {lab: torch.logsumexp(lp[list(s)], dim=0).item() for lab, s in ids.items()}
            top = set(torch.topk(lp, 20).indices.tolist())
            emul = {}
            for lab, s in ids.items():
                ps = [math.exp(lp[t].item()) for t in s if t in top]
                emul[lab] = math.log(sum(ps)) if ps else -30.0
            out.append(dict(id=r["id"], correct=bool(r["correct"]), logodds=full["Yes"] - full["No"],
                            p_emul=round(1 / (1 + math.exp(-(emul["Yes"] - emul["No"]))), 4)))
            if i % 500 == 0:
                print(f"  {model_name}: {i}/{len(rows)}", flush=True)
    dump(out_path, out)
    print(f"scored {len(out)} -> {out_path}", flush=True)
    del model
    torch.cuda.empty_cache() if dev == "cuda" else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("texts", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--gemma-dbos", action="store_true")
    ap.add_argument("--special-tokens", action="store_true")
    a = ap.parse_args()
    if a.all or a.gemma_dbos:
        todo = gemma_dbos_jobs() if a.gemma_dbos else jobs()
        missing = [str(t) for _, t, _ in todo if not Path(t).exists()]
        if missing:
            raise SystemExit(f"missing texts: {missing}")
        for m, t, o in todo:
            if Path(o).exists():
                print(f"exists, skipped: {o}")
                continue
            score(m, t, o, a.limit, special_tokens=a.gemma_dbos)
    else:
        score(a.model, a.texts, a.out, a.limit, special_tokens=a.special_tokens)


if __name__ == "__main__":
    main()
