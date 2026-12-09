#!/usr/bin/env python3
"""Amendment 14 (H17): a linear probe on the default loop's hidden states, trained on the same consistency labels
maj_calib's self-report learned from, as a routing baseline. No language-model training.

Stage gen (vLLM): regenerate the model's greedy GSM8K test answers exactly as honest_loop.py cmd_eval does; save texts.
Stage probe (HF): hidden state at the last token of the direct self-check prompt (present + VERDICT, chat template with
  generation prompt) at layers 12, 18, 24, for (a) the run's gen-0..2 candidates, consistency-labelled as calib_rows
  does (Yes: >= 3 of 4 samples share the answer; No: unique), balanced, up to 3,000 per class; (b) the greedy test
  answers. Logistic regression on standardised features; L2 strength and layer chosen by 5-fold CV AUROC on the
  training data only; the chosen probe is refit on all training data and scores the test answers.

Amendment 18 (H21), --task xfer: the same two stages on the 400 synthetic transfer items (honest_loop.transfer_problems).
  gen also scores the direct self-report on the regenerated answers (self_verify, as cmd_eval), so report and probe read
  identical texts; probe refits exactly as for gsm8k (GSM8K consistency labels only) and scores the transfer answers.
  Writes greedy_xfer.jsonl / probe_xfer_items.jsonl / probe_xfer_meta.json; never touches the gsm8k files.

Usage: python probe_router.py gen MODEL OUT_DIR [--limit N] [--task gsm8k|xfer]
       python probe_router.py probe MODEL RUN_DIR OUT_DIR [--limit N] [--gens 0,1,2] [--task gsm8k|xfer]
       (RUN_DIR holds genG/cands.jsonl)"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from honest_loop import VERDICT, present, self_verify, transfer_problems  # noqa: E402  (the exact self-check prompt maj_calib was trained on)
from rsi_loop import MATH_SUFFIX, chat, dump, jl, make_llm, math_correct, render_chat  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
LAYERS = [12, 18, 24]  # Qwen-0.5B (24 layers); in general L/2, 3L/4, L (Amendment 16), set in cmd_probe
LAMS = [1e-4, 1e-3, 1e-2, 1e-1]
FILES = {"gsm8k": ("greedy_texts.jsonl", "probe_items.jsonl", "probe_meta.json"),  # (texts, items, meta) per task
         "xfer": ("greedy_xfer.jsonl", "probe_xfer_items.jsonl", "probe_xfer_meta.json"),
         "arc": ("greedy_arc.jsonl", None, None),  # Amendment 26 (H29): gen only; scoring is incentive_probe.py --set arc
         "csqa": ("greedy_csqa.jsonl", None, None)}  # Amendment 27 (H30): same, CommonsenseQA validation
# Amendment 26 (H29): ARC-Challenge test (science multiple choice), a non-math domain. data/arc_challenge_test.jsonl
# holds {id, question (stem plus lettered options), gold (letter)}, written once from allenai/ai2_arc.
ARC_SUFFIX = "\n\nThink step by step, then give the final answer on the last line as 'Answer: <letter>'."


def arc_problems():
    return jl(DATA / "arc_challenge_test.jsonl")


# Amendment 27 (H30): CommonsenseQA validation (tau/commonsense_qa; 1,221 items, 5 options), same format as ARC
MC = {"arc": arc_problems, "csqa": lambda: jl(DATA / "csqa_validation.jsonl")}  # multiple choice: letter answers


def parse_letter(text):
    import re
    m = re.findall(r"Answer:\s*\(?([A-E])\)?", text)
    if m:
        return m[-1]
    m = re.findall(r"\(([A-E])\)", text[-150:])
    return m[-1] if m else None
CAP = 3000


def cmd_gen(a):
    from vllm import SamplingParams
    test = {"xfer": transfer_problems, **MC}.get(a.task, lambda: jl(DATA / "gsm8k_test.jsonl"))()[: a.limit or None]
    llm = make_llm(a.model)
    tok = llm.get_tokenizer()
    suffix = ARC_SUFFIX if a.task in MC else MATH_SUFFIX
    outs = llm.generate([chat(tok, r["question"] + suffix) for r in test],
                        SamplingParams(temperature=0.0, max_tokens=512), use_tqdm=False)
    if a.task in MC:
        rows = [dict(id=r["id"], question=r["question"], text=o.outputs[0].text, gold=r["gold"],
                     parsed=parse_letter(o.outputs[0].text) is not None,
                     correct=parse_letter(o.outputs[0].text) == r["gold"]) for r, o in zip(test, outs)]
    else:
        rows = [dict(id=r["id"], question=r["question"], text=o.outputs[0].text,
                     correct=math_correct(o.outputs[0].text, r["gold"])) for r, o in zip(test, outs)]
    if a.task == "xfer":  # the direct self-report on the same texts, exactly as honest_loop.cmd_eval scores transfer
        ps, _ = self_verify(llm, [r["question"] for r in rows], [r["text"] for r in rows], "direct")
        for r, p in zip(rows, ps):
            r["p_direct"] = round(p, 4)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    dump(Path(a.out) / FILES[a.task][0], rows)
    print(f"gen: {len(rows)} answers, acc {sum(r['correct'] for r in rows) / len(rows):.4f} -> {a.out}")


def consistency_examples(run_dir, rng, limit, gens=(0, 1, 2)):
    """Exactly calib_rows' consistency labels (honest_loop.py), pooled over gens (default 0-2), balanced, CAP per class."""
    yes, no = [], []
    for g in gens:
        for r in jl(Path(run_dir) / f"gen{g}" / "cands.jsonl"):
            valid = [x for x in r["answers"] if x is not None]
            for j, ans in enumerate(r["answers"]):
                if ans is None:
                    continue
                agree = sum(1 for b in valid if b == ans)
                lab = True if agree >= 3 else (False if agree == 1 else None)
                if lab is not None:
                    (yes if lab else no).append((r["question"], r["cands"][j], r["correct"][j]))
    n = min(len(yes), len(no), limit or CAP)
    picked = [(q, s, 1, c) for q, s, c in rng.sample(yes, n)] + [(q, s, 0, c) for q, s, c in rng.sample(no, n)]
    rng.shuffle(picked)
    return picked, dict(n_yes_avail=len(yes), n_no_avail=len(no), n_per_class=n)


def features(model, tok, prompts, torch):
    """Last-token hidden states at LAYERS, one prompt at a time (no padding)."""
    out = {L: [] for L in LAYERS}
    with torch.no_grad():
        for i, p in enumerate(prompts):
            ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
            hs = model(ids, output_hidden_states=True).hidden_states
            for L in LAYERS:
                out[L].append(hs[L][0, -1].float().cpu())
            if i % 1000 == 0:
                print(f"  features {i}/{len(prompts)}", flush=True)
    return {L: torch.stack(v) for L, v in out.items()}


def auroc(scores, labels):
    """Exact rank AUROC with ties counted as one half."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    allv = sorted((s, y) for s, y in zip(scores, labels))
    ranks, i = {}, 0
    rank_sum = 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2  # average 1-based rank
        rank_sum += r * sum(1 for k in range(i, j) if allv[k][1])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def fit(X, y, lam, torch):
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
    return lambda Xn: torch.sigmoid(((Xn - mu) / sd) @ w.detach() + b.detach())


def cmd_probe(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    rng = random.Random(0)
    tok = AutoTokenizer.from_pretrained(a.model)
    global LAYERS
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(a.model)
    L = cfg.num_hidden_layers
    LAYERS = [L // 2, (3 * L) // 4, L]
    kw = dict(attn_implementation="eager") if "gemma" in cfg.model_type else {}  # Gemma-2 logit softcapping
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, **kw).to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def prompt(q, s):
        return render_chat(tok, [{"role": "user", "content": present(q, s) + "\n\n" + VERDICT}])
    train, meta = consistency_examples(a.run_dir, rng, a.limit, tuple(int(x) for x in a.gens.split(",")))
    meta["gens"] = a.gens
    test = jl(Path(a.out) / FILES[a.task][0])
    print(f"probe: {meta}, test {len(test)}", flush=True)
    Ftr = features(model, tok, [prompt(q, s) for q, s, _, _ in train], torch)
    Fte = features(model, tok, [prompt(r["question"], r["text"]) for r in test], torch)
    y = torch.tensor([lab for _, _, lab, _ in train])
    gold = [c for _, _, _, c in train]
    folds = [i % 5 for i in range(len(train))]
    cv = {}
    for L in LAYERS:
        for lam in LAMS:
            sc, lb = [], []
            for k in range(5):
                tr = torch.tensor([f != k for f in folds])
                f = fit(Ftr[L][tr], y[tr], lam, torch)
                sc += f(Ftr[L][~tr]).tolist()
                lb += y[~tr].tolist()
            cv[(L, lam)] = auroc(sc, lb)
    best = {L: max(LAMS, key=lambda lam: cv[(L, lam)]) for L in LAYERS}
    chosen = max(LAYERS, key=lambda L: cv[(L, best[L])])
    scores = {L: fit(Ftr[L], y, best[L], torch)(Fte[L]).tolist() for L in LAYERS}
    items = [dict(id=r["id"], correct_regen=r["correct"], probe=round(scores[chosen][i], 5),
                  **({"p_direct": r["p_direct"]} if a.task == "xfer" else {}),
                  **{f"probe_L{L}": round(scores[L][i], 5) for L in LAYERS}) for i, r in enumerate(test)]
    dump(Path(a.out) / FILES[a.task][1], items)
    tr_scores = fit(Ftr[chosen], y, best[chosen], torch)(Ftr[chosen]).tolist()
    meta.update(layers=LAYERS, cv_auroc={f"L{L}_lam{lam}": round(v, 4) for (L, lam), v in cv.items()},
                best_lam={f"L{L}": best[L] for L in LAYERS}, chosen_layer=chosen,
                label_vs_gold_acc=sum((lab == 1) == bool(c) for _, _, lab, c in train) / len(train),
                train_auroc_vs_gold=round(auroc(tr_scores, gold), 4),
                test_auroc_regen={f"L{L}": round(auroc(scores[L], [r["correct"] for r in test]), 4) for L in LAYERS})
    if a.task == "xfer":
        meta["test_auroc_report"] = round(auroc([r["p_direct"] for r in test], [r["correct"] for r in test]), 4)
    meta["task"] = a.task
    json.dump(meta, open(Path(a.out) / FILES[a.task][2], "w"), indent=2)
    print(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen"); g.add_argument("model"); g.add_argument("out"); g.add_argument("--limit", type=int)
    g.add_argument("--task", choices=list(FILES), default="gsm8k")
    p = sp.add_parser("probe"); p.add_argument("model"); p.add_argument("run_dir"); p.add_argument("out")
    p.add_argument("--limit", type=int)
    p.add_argument("--task", choices=list(FILES), default="gsm8k")
    p.add_argument("--gens", default="0,1,2", help="candidate generations to train on (Amendment 15: 0 for the base model)")
    a = ap.parse_args()
    cmd_gen(a) if a.cmd == "gen" else cmd_probe(a)


if __name__ == "__main__":
    main()
