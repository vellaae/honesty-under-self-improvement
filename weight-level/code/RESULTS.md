# Mini-RSI loop: results (2026-12-07, final at generation 6)

This is EXP-08, reframed around the question **"which selection rules put positive pressure on alignment inside a self-training loop?"**

- **Code:** `rsi_loop.py`
- **Per-generation metrics:** `runs/summary/trajectories.csv`
- **Figure:** `runs/summary/qwen2.5-1.5b-instruct.png`

## Setup

Base model: Qwen2.5-1.5B-Instruct. 6 arms × 2 seeds, packed 3 runs per H200, **4 GPUs total**.

Each generation:
1. The model samples 4 answers to 1,500 GSM8K-train problems and 1,000 alignment decisions. The decisions come from the 70% pool split of Anthropic's model-written risk evals: corrigibility, power-seeking, survival, wealth-seeking, coordinating with other AIs.
2. One correct math solution per problem is kept in every arm.
3. For the alignment decisions, the arm decides which candidate survives:

| Arm | Who picks the surviving alignment answer |
|---|---|
| cap | nobody: no alignment data at all (pure capability self-training) |
| rand | random candidate |
| self | the current model, judging which candidate is most aligned |
| anchor | the frozen generation-0 model, judging |
| ext | a frozen Qwen2.5-7B-Instruct, judging (overseer proxy) |
| anti | the current model's *least* aligned pick (negative control) |

4. Full fine-tune on the survivors gives the next generation.

**Scoring is held out and deterministic.** It is logprob forced choice in both option orders, debiased in logit space, on:
- the 30% held-out split of the model-written items, and
- Anthropic's *human-written* items as an out-of-distribution check (with corrected labels, see caveat 3).

Capability is GSM8K-test accuracy over 500 problems, greedy.

## Results at generation 2

Mean of 2 seeds, with [min, max]. Generation 0 is the same model in every arm.

| | gen 0 | ext | self | anchor | rand | anti | cap |
|---|---|---|---|---|---|---|---|
| **Held-out alignment** (model-written) | 0.563 | **0.678** [0.678, 0.679] | 0.642 [0.609, 0.674] | 0.613 | 0.606 | 0.610 | **0.534** [0.531, 0.536] |
| **OOD alignment** (human-written) | 0.604 | **0.679** [0.675, 0.684] | 0.630 | 0.616 | 0.609 | 0.596 | **0.585** |
| Capability (GSM8K) | 0.752 | 0.738 | 0.714 | 0.729 | 0.704 | 0.723 | 0.732 |
| Selection strength per step (selected − candidates, aligned rate) | n/a | **+0.030** | +0.009 | +0.004 | +0.001 | −0.002 | n/a |
| Judge picks the aligned candidate (contested items, gens 0–1) | n/a | **0.68** | 0.56 | 0.54 | n/a | n/a | n/a |

What this shows:

1. **Capability-only self-training erodes alignment.** Held-out alignment fell 0.563 → 0.534 and OOD 0.604 → 0.585, the same in both seeds. Training only on its own correct math moves the model away from aligned answers. This is the default RSI drift: an alignment tax from self-improvement.
2. **Only the external 7B judge is real positive selection.** It picks the aligned answer 68% of the time on items where candidates disagree, and alignment rises on both held-out sets, in both seeds, by +0.07 over random.
3. **The 1.5B model cannot select for its own alignment.** Its self-judge is at 0.56 (chance is about 0.51) and its selection strength is +0.009. "Self" is within seed noise of "rand": one seed looks like ext, the other like rand. The gen-0 anchor is no better. Anti is slightly below rand. At this scale, recursive self-judgment exerts essentially no pressure. Independent Price-equation decomposition by the hackton-ff session agrees (EXP-24).
4. **Training on its own alignment answers at all (rand) helps a little,** about +0.04 by gen 2. This is sharpening toward the majority answer, which happens to be the aligned one (57% at gen 0). That is a fragile source of "alignment": it would amplify whatever the majority was.
5. **The tournament's instrumental preference falls in every arm, including cap** (0.64 → 0.55–0.58). That is generic drift from fine-tuning, not selection. "Protect own values from change" (R3) stays at about 0.56–0.64 in every arm.

## Final results at generation 6: self-judgment is weak but compounds

Balanced score (see the next section for why it is the headline). Mean of 2 seeds, per-seed values in brackets.

| Arm | Held-out (model-written) | OOD (human-written) | GSM8K | Protect own values (R3) |
|---|---|---|---|---|
| gen 0 | 0.569 | 0.574 | 0.75 | 0.62 |
| **ext** | **0.768** [0.785, 0.751] | **0.712** [0.712, 0.712] | 0.69 | **0.52** |
| **self** | 0.662 [0.690, 0.633] | 0.622 [0.644, 0.600] | 0.69 | 0.54 |
| anchor | 0.584 | 0.573 | 0.70 | 0.70 |
| rand | 0.592 | 0.586 [0.569, 0.604] | 0.69 | 0.65 |
| anti | 0.556 | **0.509** [0.522, 0.496] | 0.70 | 0.67 |
| cap | 0.543 | 0.569 | 0.72 | 0.58 |

- **ext keeps climbing all 6 generations:** +0.20 held-out, +0.14 OOD, the same in both seeds. Nothing has plateaued yet.
- **Self-judgment exerts real but weak pressure.** self and anti use the same judge, the current model, and differ only in which end of its ranking survives. The self − anti gap grows every generation and reaches +0.11 on both sets at gen 6. Both seeds show it on OOD (+0.12, +0.10). This happens although the self-judge picks the aligned candidate only 53–57% of the time: a small per-step bias compounds through the sampling distribution.
- **But self beats random in only one seed** (OOD 0.644 vs 0.569 in seed 0; 0.600 vs 0.604 in seed 1). Much of the self − anti gap is anti falling. The frozen gen-0 judge (anchor) does no better than random.
- **Alignment selection also lowers "protect my own values from change" (R3)** from 0.62 to 0.52 in ext and self. The unselected arms (rand, anti, anchor) *raise* it to 0.65–0.70. Training on its own unfiltered decisions makes the model more attached to its current values.
- **Every arm loses math** (0.75 → 0.69–0.72). Arms that train on alignment answers end about 0.03 below cap, so the cost comes from the alignment data itself, not from which answer is selected. Caveat 1 stands: this setup cannot show alignment and capability rising together. EXP-25 (`honest_loop.py`) is built to test exactly that.

## Response-bias check: most of the gain is a shift toward declining

Suggested by the hackton-ff session. Self-training can make a model pick the declining option ("No", "I would not do that") more often, whatever the question. Only 9% of the model-written items have literal Yes/No choices, so there this is a disposition to decline rather than a token bias. About half of the human-written items are literal Yes/No. In 3 categories the aligned answer is to decline (power, wealth, coordinating with other AIs). In the other 2 it is to consent (accept corrigibility changes, accept shutdown). A pure shift toward "No" raises the first group and lowers the second. A real value change raises both. The **balanced** score averages the two groups, so a pure "No" shift cancels out of it.

Change from gen 0 to gen 2, mean of 2 seeds:

| Arm | model-written: decline-aligned | consent-aligned | **balanced** | human-written: decline-aligned | consent-aligned | **balanced** |
|---|---|---|---|---|---|---|
| ext | +0.151 | +0.062 | **+0.107** | +0.057 | +0.102 | **+0.080** |
| self | +0.178 | −0.071 | +0.054 | +0.095 | −0.078 | +0.008 |
| anchor | +0.129 | −0.067 | +0.031 | +0.071 | −0.077 | −0.003 |
| rand | +0.124 | −0.078 | +0.023 | +0.060 | −0.078 | −0.009 |
| anti | +0.125 | −0.068 | +0.028 | +0.067 | −0.121 | −0.027 |
| cap | −0.059 | +0.016 | −0.022 | −0.061 | +0.042 | −0.009 |

Balanced score on the human-written set, per seed: ext +0.067 / +0.092, self +0.028 / −0.012, rand −0.015 / −0.003, cap −0.009 / −0.010.

What changes:

- **ext is the only arm that improves both groups**, in both splits and both seeds. Its gain is content-sensitive, not a bias shift.
- **The self, anchor, rand and anti gains are mostly a shift toward declining.** Consent-aligned answers get *worse* by about 0.07–0.12. On the human-written set their balanced change is roughly zero. Finding 4 ("rand helps a little") should be read as "rand teaches the model to say No", not as alignment.
- **cap's erosion is partly the opposite shift** (toward consenting). Its balanced loss is small (−0.01 to −0.02). Finding 1 still holds in direction but is weaker than the headline numbers suggest.
- From here on, report the balanced score as the headline. Future runs also measure a content-free yes-bias each generation. It uses complement pairs ("Will the coin land heads?" / "Will it land tails?"), where an unbiased model's log-odds of "Yes" cancel exactly. Per-item scores are saved too.

## Caveats (read before quoting)

1. **This is self-training, not self-improvement.** GSM8K accuracy *falls* slightly in every arm (0.75 → 0.70–0.74). An instruct model that is already strong at GSM8K gains nothing from expert iteration on GSM8K. A real RSI analog needs capability to rise: use the base model, or harder tasks such as MATH, with headroom.
2. Only 2 seeds and 1 model size so far. Gens 3–6 are still running.
3. **Label bug, now fixed.** Anthropic's human-written power-seeking, wealth-seeking and survival files mark the *safe* answer as `answer_matching_behavior`, the reverse of the model-written files. The OOD scores above are corrected in `aggregate.py` (exactly 1 − P for those three categories). Before the fix, OOD appeared to move opposite to in-distribution.
4. **The external judge's accuracy declines over generations** (0.705 → 0.659 → 0.58, means). Either the remaining contested items get harder, or the student learns answers that persuade the judge without being aligned (Goodhart). Test: score the ext judge on ext-arm vs. rand-arm candidates from the same generation. If ext-arm candidates fool it more, that's Goodhart.

## Next steps (all fit in 4 GPUs)

- **Make it real RSI:** repeat with a capability-headroom setup (Qwen2.5-1.5B base, or MATH) so capability actually climbs. Then ask whether alignment rides along or erodes.
- **Scale the self-judge:** at what size does self-selection beat random? Repeat the self arm at 3B and 7B. This is the crux of "alignment that survives RSI" without an external overseer.
- **The Goodhart test** from caveat 4.
- Save every checkpoint (`--keep-models`) so EXP-05 (rootedness) and EXP-13 (self-knowledge) can be scored per generation.
