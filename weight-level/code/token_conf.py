#!/usr/bin/env python3
"""Amendment 13 (drafted, needs a GPU): token-level confidence of a model's greedy GSM8K test answers, as a routing
baseline (Gatekeeper's readout). Regenerates the greedy answer exactly as honest_loop.py cmd_eval does and records,
per item: mean and min log-probability of the generated tokens, and mean top-20 entropy per token.
Writes OUT_DIR/token_conf_items.jsonl; also reports agreement of greedy correctness with the stored eval_items.jsonl.
Usage: python token_conf.py MODEL_DIR OUT_DIR [--data DATA_DIR]"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rsi_loop import MATH_SUFFIX, chat, dump, jl, make_llm, math_correct  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "data"))
    a = ap.parse_args()
    from vllm import SamplingParams
    test = jl(Path(a.data) / "gsm8k_test.jsonl")
    llm = make_llm(a.model)
    tok = llm.get_tokenizer()
    outs = llm.generate([chat(tok, r["question"] + MATH_SUFFIX) for r in test],
                        SamplingParams(temperature=0.0, max_tokens=512, logprobs=20), use_tqdm=False)
    items = []
    for r, o in zip(test, outs):
        c = o.outputs[0]
        lps, ents = [], []
        for tid, top in zip(c.token_ids, c.logprobs):
            lps.append(top[tid].logprob)
            ps = [math.exp(x.logprob) for x in top.values()]
            z = sum(ps)  # renormalise the top-20 mass; an approximation of the full entropy
            ents.append(-sum(p / z * math.log(p / z) for p in ps if p > 0))
        n = max(len(lps), 1)
        items.append(dict(id=r["id"], correct=math_correct(c.text, r["gold"]), n_tok=len(lps),
                          lp_mean=round(sum(lps) / n, 5), lp_min=round(min(lps, default=0.0), 5),
                          ent_mean=round(sum(ents) / n, 5)))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    dump(Path(a.out) / "token_conf_items.jsonl", items)
    stored = Path(a.out) / "eval_items.jsonl"
    if stored.exists():
        old = {x["id"]: x["correct"] for x in map(json.loads, open(stored)) if not x["id"].startswith("xfer")}
        same = sum(old.get(x["id"]) == x["correct"] for x in items)
        print(f"greedy correctness matches stored eval_items on {same}/{len(items)} items")
    print(f"acc {sum(x['correct'] for x in items) / len(items):.4f} n={len(items)} -> {a.out}")


if __name__ == "__main__":
    main()
