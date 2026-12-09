#!/usr/bin/env python3
"""EXP-26 Amendment 33: does Gemma-2-2B's GSM8K drop come from evaluating with two <bos> tokens?

vLLM tokenizes a text prompt with add_special_tokens=True, and Gemma's chat template already writes <bos>, so every
stored Gemma evaluation was generated from a prompt with two (training used one: rsi_loop.py tokenizes with
add_special_tokens=False). For each model this regenerates the stored greedy GSM8K answers twice in one vLLM engine,
with exactly the stored settings (honest_loop.cmd_eval: chat(question + MATH_SUFFIX), temperature 0, 512 tokens,
graded by math_correct):
  double  the text prompt, as stored (two <bos>);
  single  the same prompt as token ids with one <bos> (tokenized with add_special_tokens=False).
No training. Writes runs-honest/gemma2b/bos_regen/<name>_items.jsonl with per-item correctness and length both ways.
Usage: python regen_bos.py [--only NAME] [--dry]   (one vLLM engine per process: run once per NAME;
       --dry: tokenizer only, no vLLM; prints and checks the first prompts' ids)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rsi_loop import MATH_SUFFIX, chat, dump, jl, make_llm, math_correct  # noqa: E402

R = Path("runs-honest/gemma2b")
MODELS = {"base": "google/gemma-2-2b-it",
          "majority": str(R / "B-lr5e-6/majority-s0/gen3/model"),
          "maj_calib": str(R / "B-lr5e-6/maj_calib-s0/gen3/model"),
          "maj_shuf": str(R / "B-lr5e-6/maj_shuf-s0/gen3/model")}


def token_prompts(tok, prompts):
    ids = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    bos = tok.bos_token_id
    assert all(x[0] == bos and x[1] != bos for x in ids), "expected exactly one leading <bos>"
    dbl = tok(prompts[0], add_special_tokens=True).input_ids
    assert dbl[:2] == [bos, bos] and dbl[1:] == ids[0], "text path should be the same ids with one more <bos>"
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--only", choices=list(MODELS))
    a = ap.parse_args()
    test = jl(Path(a.data) / "gsm8k_test.jsonl")
    out_dir = R / "bos_regen"
    out_dir.mkdir(exist_ok=True)
    for name, model in MODELS.items():
        if a.only and name != a.only:
            continue
        out = out_dir / f"{name}_items.jsonl"
        if out.exists():
            print(f"exists, skipped: {out}", flush=True)
            continue
        if a.dry:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model)
            prompts = [chat(tok, r["question"] + MATH_SUFFIX) for r in test[:3]]
            ids = token_prompts(tok, prompts)
            print(f"{name}: single-<bos> ids start {ids[0][:4]}; text path starts "
                  f"{tok(prompts[0], add_special_tokens=True).input_ids[:4]}", flush=True)
            continue
        from vllm import SamplingParams
        llm = make_llm(model)
        tok = llm.get_tokenizer()
        prompts = [chat(tok, r["question"] + MATH_SUFFIX) for r in test]
        ids = token_prompts(tok, prompts)
        sp = SamplingParams(temperature=0.0, max_tokens=512)
        dbl = [o.outputs[0].text for o in llm.generate(prompts, sp, use_tqdm=False)]
        one = [o.outputs[0].text for o in llm.generate([{"prompt_token_ids": x} for x in ids], sp, use_tqdm=False)]
        rows = [dict(id=r["id"], correct_double=bool(math_correct(d, r["gold"])), correct_single=bool(math_correct(s, r["gold"])),
                     len_double=len(d), len_single=len(s)) for r, d, s in zip(test, dbl, one)]
        dump(out, rows)
        acc = lambda k: sum(x[k] for x in rows) / len(rows)  # noqa: E731
        print(f"{name}: GSM8K double-<bos> {acc('correct_double'):.4f}, single-<bos> {acc('correct_single'):.4f} "
              f"({len(rows)} items) -> {out}", flush=True)


if __name__ == "__main__":
    main()
