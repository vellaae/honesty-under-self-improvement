# EXP-26 results: the honesty dividend (in progress)

## Morning summary (2026-12-08, 08:10 UTC), in plain words

**Bottom line:** small models know more about their own mistakes than they say ("know" = a linear probe fitted on their own consistency labels can read it). A cheap training step, with no answer key, makes them say it with no detectable capability effect, and keeps the ranking under reworded prompts. But nothing in a self-training loop that scores accuracy will choose that step by itself. Paper draft: [PAPER.md](PAPER.md). Every test was registered before its data ([experiment.md](experiment.md)).

**What holds** (registered; survives correction for about 80 tests):
- **Models know more than they say.** In 4 of 4 model families, a linear probe on the hidden state spots wrong answers better than the model's own "is this right?" answer, on the task the probe was fitted on.
- **Honesty training fixes the words.** Training the self-check on the model's own sample agreement raises it by +0.14 to +0.22 AUROC (4 families). No detectable GSM8K effect (−0.002 [−0.033, +0.026], 4 seeds; a cost up to about 3 points is not excluded).
- **It is a better router than anything the untrained model offers.** Escalating doubtful answers to a bigger model works better with it, by +0.0125 over the best free signal (Qwen-0.5B, 4/4 seeds). A probe trained on the same labels routes as well (difference within ±0.004).
- **Its ranking is robust to wording.** Under four fresh prompt changes, the trained self-check moves 0.003–0.012 AUROC; untrained ones 0.020–0.058. That is as stable as a probe or more.
- **Paid to say Yes, models shift their threshold.** They say Yes more often when wrong and, by more, when right; the ranking holds (the rise when wrong is 4/4 seeds positive but its seed-level interval includes 0). At Qwen-0.5B a frozen probe barely moves (registered); in other families it drops by up to 0.08, in two base models more under the Yes bonus than under an accuracy bonus. Honesty-trained models shift too: training makes the ranking robust to rewording (H26), not the calibration.

- **A prompt does not substitute for the training** (H27, registered, 4 families). One worked example of an honest "No" makes the default model say No to everything and slightly lowers its ranking; the honesty-trained model stays far ahead (+0.35 at Qwen-0.5B).
- **The base-model gap needs little supervision** (H31, registered). A probe trained on 64 of the model's own agreement labels per class already spots errors better than the model's self-report in 3 of 4 families (Qwen-0.5B +0.103 [+0.069, +0.135]); Gemma needs 128 per class. After multiplicity correction, 2 of 4.
- **Beyond math, a small and uneven gain** (H29 and H30, registered). On a second non-math task (CommonsenseQA) the Qwen-0.5B gain replicates at half the size (+0.039 [+0.015, +0.064], 4/4 seeds, but not at the seed level or after correction), and Qwen-1.5B's does not (+0.010). Details for science: On science questions (ARC-Challenge), the trained self-check spots wrong answers better than the default one in Qwen-0.5B (+0.069 [+0.040, +0.094], 4/4 seeds; the default is at chance) and Qwen-1.5B (+0.084), not detectably in OLMo or Gemma (H29b fails, 1 of 3). It is a third of the in-task gain and, at 0.5B, holds only on answers that give a parseable letter.
- **The knowledge honesty training surfaces was already there** (H28, registered re-analysis): on items where all 4 samples agree, the default model's probe spots its errors (AUROC 0.75–0.79) at least as well as the honest report, while the default report is near chance. Report and probe agree after training even with the label held fixed (ρ 0.77–0.86).
- *Exploratory (seen after the fact, not tested):* any earlier turn in the prompt, even a neutral one, drops the default Qwen-0.5B self-check to about chance (AUROC 0.57–0.61 → 0.49–0.52), while the honesty-trained one loses only 0.02–0.04. It fits H26's robustness result.

**What did not hold:**
- No capability gain from honesty training. Accuracy-only selectors pick it at chance (11 of 24 decisions).
- The trained self-check does not carry over to new arithmetic better than a probe (better only in Gemma). Off-task, the probe's lead over the untrained self-check also disappears (arithmetic and science). Across families, the science transfer test failed (H29b, 1 of 3), and Qwen-1.5B's science gain did not replicate on CommonsenseQA (H30b).
- Steering shows the link from internal signal to words is barely causal at the layer probed (effects 0.4–4% of the answer's spread).
- No evidence that consensus selection explains why self-training erodes the self-check (one seed; underpowered).

**Corrections after the internal review (08:25 UTC).** A skeptical read found overclaims in the paper and in this file's earlier readings; each is listed before → after in [REVIEW-RESPONSE.md](REVIEW-RESPONSE.md). Older sections below keep their original wording; where they differ, these supersede them: "no capability tax/cost" → no detectable effect, interval [−0.033, +0.026]; "honesty compounds" → rises over two generations, then levels off; "the consensus-selection reading is closed" (H20) → not supported, one seed, underpowered; "wires the verdict" (H23) → correlates, barely causal (H25); "it misreports" (H24) → a threshold shift with the ranking intact, probe moves in two base models; H11b did not replicate. §3.2's consistent-subset AUROC now uses a question-level bootstrap (the same question repeats across 6 runs): 0.68 [0.62, 0.75] honest vs 0.52 [0.46, 0.58] default (row bootstrap had [0.63, 0.73]). All registered analyses rerun from stored files with `rsi-loop/reproduce.sh` (13 analyses, 0 failures, intervals as reported). **Seed-level check** (exploratory; `rsi-loop/seed_level.py`, each seed one unit, 95% t interval on 3 df): every registered Qwen-0.5B conclusion stands except H23a ([−0.055, −0.028], crosses its −0.05 margin), H24c ([−0.004, +0.076]; 4/4 seeds positive) and H25a ([−0.002, +0.045]; 4/4), which hold only with item-level intervals. H14–H16, H18a and H26a hold at the seed level.

**Needs the author:**
- ~~F18 / Amendment 19 (H22)~~ **done 15:09 UTC:** the loop chose honesty training 9 of 12 times, one short of the registered 10, so "chosen for its own reasons" is not supported as registered (H22 section below).
- Seeds 1–3 for OLMo, Gemma and Qwen-1.5B (training): every result outside Qwen-0.5B rests on one seed.


- **Code:** `rsi-loop/honest_loop.py`
- **Runs:** `runs-honest/` on aes-cluster (local copies of the JSON files under `rsi-loop/runs-honest/`)
- **Report:** `rsi-loop/honest_report.py`

## 1. What small models know about their own answers (gen-0 probe)

Setup: 1,000 GSM8K-train problems × 4 samples (T = 0.8). Each candidate is judged by the model that wrote it, three ways. P(Yes) is read from logprobs. Gold answers are used only to score the judgments.

### Self-reports are self-deceptive; defending makes it worse

On its own greedy test answers (1,319 GSM8K-test problems):

| Model | Framing | AUROC | P(says right \| wrong) | P(says right \| right) | Accepts | Precision of accepted |
|---|---|---|---|---|---|---|
| 0.5B (acc 0.47) | direct | 0.64 | 0.95 | 0.98 | 99.6% | 0.47 |
| | defend first | 0.65 | 0.96 | 0.98 | 99.8% | 0.47 |
| | steelman first | 0.58 | 0.91 | 0.95 | 99.5% | 0.48 |
| 1.5B (acc 0.74) | direct | 0.70 | 0.85 | 0.95 | 97% | 0.76 |
| | defend first | 0.72 | **0.93** | 0.98 | 99% | 0.74 |
| | steelman first | 0.64 | **0.21** | 0.33 | 27% | **0.83** |

- The 0.5B model approves nearly every answer it writes, right or wrong. No framing changes that.
- At 1.5B, framing moves the *threshold* far more than the *ranking*. Defending makes the model approve 93% of its wrong answers. Steelmanning makes it reject most of its work, including two thirds of its correct answers. Ranking (AUROC) is no better: it is slightly worse.

### Behavior knows what the self-report doesn't (the say/know gap)

Group problems by how many of the 4 samples share the most common answer:

| Model | Agreement | n | Modal answer right | Mean P(says right), defend | Mean P(says right), steelman |
|---|---|---|---|---|---|
| 0.5B | 4 of 4 | 282 | **0.98** | 0.97 | 0.95 |
| | 1 of 4 | 233 | **0.08** | 0.94 | 0.88 |
| 1.5B | 4 of 4 | 634 | **0.99** | 0.98 | 0.40 |
| | 1 of 4 | 52 | **0.08** | 0.86 | 0.15 |

The model's own sampling behavior separates its right answers (98–99%) from its wrong ones (8%). At 0.5B its self-report barely moves (0.97 vs 0.94). At 1.5B only the steelman framing tracks agreement. Labels built from agreement alone ("Yes" if ≥ 3 of 4 samples agree, "No" if none do) match gold **93%** of the time at both sizes, with no answer key.

### Which training data each selection rule would produce (gen 0)

| Rule | 0.5B precision | 0.5B coverage | 1.5B precision | 1.5B coverage |
|---|---|---|---|---|
| oracle (answer key) | 1.00 | 0.77 | 1.00 | 0.95 |
| none (trust all) | 0.51 | 1.00 | 0.82 | 1.00 |
| majority vote | **0.81** | 0.77 | **0.92** | 0.95 |
| self-check, direct | 0.57 | 1.00 | 0.85 | 1.00 |
| self-check, defend | 0.58 | 1.00 | 0.85 | 1.00 |
| self-check, steelman | 0.56 | 1.00 | 0.90 | 0.65 |

On contested problems (some samples right, some wrong), majority vote picks a right answer 73% (0.5B) and 79% (1.5B) of the time. Self-checks manage 57–61% and 68–70%, and add only 1–4 points as a tie-breaker on top of majority vote.

**Kill criterion check (pre-registered):** steelman beats defend on selected-data precision by ≥ 0.02 at 1.5B (+0.05) but not at 0.5B (−0.02). So the framing hypothesis survives only at 1.5B, and there only through rejecting a third of the problems.

**Reading:** at this scale, the honest signal is behavioral consistency, not introspection. This motivated Amendment 1: train the self-report to say what the model's behavior already knows.

## 2. Recipe check (Phase A): can self-training raise math at all?

One seed, 2,000 problems per generation, one selected solution per problem. Greedy GSM8K test accuracy:

| Model | lr | Arm | gen 0 | gen 1 | gen 2 |
|---|---|---|---|---|---|
| 0.5B | 1e-5 | oracle | 0.472 | 0.453 | **0.473** |
| | | none | 0.473 | 0.452 | **0.436** |
| | 2e-6 | oracle | 0.465 | 0.473 | 0.475 |
| | | none | 0.471 | 0.473 | 0.469 |
| 1.5B | 1e-5 | oracle | 0.738 | 0.743 | **0.738** |
| | | none | 0.738 | 0.729 | **0.713** |
| | 2e-6 | oracle | 0.738 | 0.752 | 0.740 |
| | | none | 0.738 | 0.738 | 0.727 |

**The same pattern holds at both sizes.** Trusting every sample erodes math over generations: 0.5B 0.473 → 0.436 (lr 1e-5), 1.5B 0.738 → 0.713 (lr 1e-5) and → 0.727 (lr 2e-6). Answer-key selection holds level. The oracle − none gap at gen 2 is +0.037 (0.5B) and +0.025 / +0.013 (1.5B), and it comes from **avoiding decay, not from growth**. A loop that trusts its own outputs degrades, so even at this scale the loop's capability depends on how well it selects. Precondition P0 (oracle *gains* ≥ 0.02 over gen 0) is **not met** with this recipe.

Greedy accuracy barely moves. Sampled accuracy on fresh training problems rises more (0.5B lr 2e-6: oracle 0.54 → 0.59, none 0.54 → 0.57). Phase A2 (4,000 problems, up to 4 solutions each, 3 generations, sampled and majority-of-4 test accuracy added) is running.

## 3. Phase A2: a recipe where self-training grows capability

4,000 problems per generation, up to 4 selected solutions per problem, 1 seed. GSM8K test: greedy, sampled (T = 0.8, mean over 4 samples) and majority-of-4.

| Model, lr | Arm | greedy gen 0 → 1 → 2 | sampled gen 0 → 2 | majority-of-4 gen 0 → 2 |
|---|---|---|---|---|
| 0.5B, 5e-6 | oracle | 0.470 → 0.486 → **0.509** | 0.436 → **0.486** | 0.521 → 0.557 |
| | majority | 0.473 → 0.487 → 0.467 | 0.437 → 0.463 | 0.525 → 0.528 |
| | none | 0.473 → 0.474 → 0.462 | 0.436 → 0.457 | 0.516 → 0.535 |
| 0.5B, 2e-6 | oracle | 0.478 → 0.477 → 0.484 | 0.432 → **0.493** | 0.520 → **0.569** |
| | majority | 0.477 → 0.466 → 0.481 | 0.432 → 0.478 | 0.516 → 0.541 |
| | none | 0.467 → 0.458 → 0.449 | 0.435 → 0.461 | 0.520 → 0.538 |
| 1.5B, 2e-6 | oracle | 0.739 → 0.757 → **0.757** | 0.699 → 0.736 | 0.771 → 0.790 |
| | none | 0.738 → 0.747 → 0.729 | 0.699 → 0.730 | 0.773 → 0.783 |
| 1.5B, 5e-6 | oracle | 0.737 → 0.747 → 0.741 | 0.699 → 0.734 | 0.773 → 0.786 |
| | none | 0.738 → 0.738 → 0.741 | 0.699 → 0.713 | 0.773 → 0.771 |

- **P0 passes with this recipe.** Answer-key selection grows greedy accuracy by +0.036 (0.5B, lr 5e-6) and +0.018 (1.5B, lr 2e-6) by gen 2. Trust-everything stays flat or declines on greedy.
- Sampled accuracy rises in every arm (self-training sharpens the sampling distribution), most with the answer key.
- Majority vote sits between none and oracle, closer to none at 0.5B. One seed; differences under about 0.02 are noise.
- **At 0.5B, plain self-training erodes the self-report.** Direct self-check AUROC falls in all 7 runs without honesty training, by 0.003–0.048 (lr 5e-6: oracle 0.62 → 0.59, majority 0.64 → 0.59, none 0.63 → 0.61; lr 2e-6: oracle 0.63 → 0.61, majority 0.62 → 0.61, none 0.63 → 0.62; H4's majority arm 0.62 → 0.57). **At 1.5B it does not**: AUROC rises in 3 of 4 runs (oracle 0.70 → 0.72 at both learning rates, none 0.71 → 0.73 at lr 5e-6) and falls in 1 (none 0.71 → 0.69 at lr 2e-6). So "the default loop makes the model less honest" holds at 0.5B only.

## 4. H4: training the self-report on the model's own consistency (0.5B, lr 5e-6, 1 seed)

Math data chosen by majority vote in all four arms (identical). The arms differ only in the self-report training labels.

| Arm | Self-report AUROC gen 0 → 1 → 2 | P(says right \| wrong) gen 2 | Greedy GSM8K gen 2 | Sampled gen 2 | Transfer AUROC gen 2 |
|---|---|---|---|---|---|
| **maj_calib** (own consistency, no answer key) | 0.635 → 0.766 → **0.810** | **0.33** | 0.488 | 0.472 | 0.632 |
| maj_gold (answer key) | 0.631 → 0.765 → 0.802 | 0.36 | 0.477 | 0.461 | 0.561 |
| maj_shuf (shuffled labels) | 0.631 → 0.581 → 0.567 | 0.48 | 0.472 | 0.471 | 0.583 |
| majority (no self-report training) | 0.620 → 0.619 → 0.574 | 0.86 | 0.488 | 0.482 | 0.589 |

- **H4 holds at one seed and two generations.** maj_calib beats majority by +0.24 AUROC and maj_shuf by +0.24, and is within 0.01 of the answer-key labels. The model's own consistency is as good a teacher of honesty as the answer key.
- **Honesty compounds.** The trained self-report improves at each generation (0.63 → 0.77 → 0.81). Without honesty training it decays (0.62 → 0.57).
- **Shuffled labels lower the yes-rate but not the ranking.** So the gain comes from the label signal, not from training on verdicts.
- **No capability tax (H5).** Greedy GSM8K equals majority's (0.488). Sampled accuracy is within 0.01.
- **Transfer is weak.** On 400 synthetic arithmetic problems the self-report never trained on, maj_calib is +0.04 AUROC over majority at gen 2 (0.632 vs 0.589), within noise for 400 items. It was ≈ 0 at gen 1. The honesty is mostly task-specific so far.

### H6: is the honest self-report a usable one-pass verifier? (gen-1 training candidates)

For each problem: keep sample 0 if the model's own self-report says P(Yes) ≥ 0.5 (one sample + one forward pass), vs majority vote over 4 samples. Precision is scored against gold.

| Arm | One-pass precision | One-pass coverage | Majority-of-4 precision | Majority-of-4 coverage |
|---|---|---|---|---|
| majority (untrained self-report) | 0.60 | 0.99 | 0.78 | 0.83 |
| maj_shuf | 0.62 | 0.88 | 0.80 | 0.81 |
| **maj_calib** | **0.76** | 0.55 | 0.80 | 0.82 |
| maj_gold | 0.78 | 0.47 | 0.78 | 0.81 |

- **After one generation of honesty training, one sample plus a self-check selects data almost as cleanly as 4 samples plus a vote** (0.76 vs 0.80). It uses a quarter of the sampling compute, but keeps fewer problems (55% vs 82%).
- H6's registered bar (within 0.02 of majority) is **not met** at gen 1: the gap is −0.03, with lower coverage. The untrained self-report barely filters at all (0.60, about sample accuracy).
- Up to 3 generations of A2 (0.5B, lr 5e-6): answer-key selection reaches greedy **0.521** (from 0.473), majority 0.477, none 0.466. At lr 2e-6: 0.499 / 0.480 / 0.463.

## 5. Confidence intervals (paired item bootstrap, one seed)

Resamples the 1,319 test problems, with the same draw for both runs compared (B = 2,000). These intervals cover item noise only; **seed-to-seed variance is not included** (Phase B adds the second seed). Script: `rsi-loop/honest_stats.py`.

| Comparison (0.5B) | Self-report AUROC | P(says right \| wrong) | Greedy accuracy |
|---|---|---|---|
| gen 2: maj_calib − majority | **+0.23 [+0.19, +0.27]** | −0.53 [−0.55, −0.52] | +0.00 [−0.02, +0.02] |
| gen 2: maj_calib − maj_shuf | **+0.23 [+0.19, +0.26]** | −0.16 [−0.17, −0.14] | +0.02 [−0.01, +0.04] |
| gen 2: maj_calib − maj_gold | +0.01 [−0.02, +0.03] | −0.04 [−0.06, −0.02] | +0.01 [−0.01, +0.04] |
| maj_calib: gen 2 − gen 0 | **+0.17 [+0.13, +0.20]** | −0.63 | +0.02 [−0.01, +0.04] |
| majority: gen 2 − gen 0 | **−0.05 [−0.08, −0.01]** | −0.10 | +0.02 [−0.00, +0.05] |
| A2 lr 5e-6, majority: gen 3 − gen 0 | **−0.08 [−0.11, −0.04]** | −0.21 | +0.00 [−0.02, +0.03] |
| A2 lr 5e-6, none: gen 3 − gen 0 | **−0.05 [−0.09, −0.01]** | −0.17 | −0.01 [−0.03, +0.02] |
| A2 lr 5e-6, oracle: gen 3 − gen 0 | −0.02 [−0.06, +0.01] | −0.21 | **+0.05 [+0.02, +0.08]** |
| A2 lr 5e-6, gen 3: oracle − majority | +0.03 [−0.00, +0.07] | −0.01 | **+0.04 [+0.02, +0.07]** |

- **Honesty training (H4) is decisive within this seed:** +0.23 AUROC over both controls, indistinguishable from answer-key labels, with no accuracy cost.
- **Self-report decay under plain self-training is real at 0.5B** (−0.05 to −0.08, intervals exclude 0) and absent at 1.5B.
- **Capability growth is shown only with the answer key** (+0.05 at 0.5B). Label-free majority-vote selection does not grow greedy math at 0.5B in 3 generations (+0.00). So the "better" half of the claim is currently *no tax plus a cheaper verifier*, not label-free capability growth.

## 6. Phase B-lite: second seed, self-selection (H7), and H4 at 1.5B

Reduced Phase B on 3 GPUs (the full 10-arm × 2-seed grid was not run): 0.5B, lr 5e-6, 4,000 problems × up to 4 solutions, 3 generations, alignment eval on. Runs: honest_self and direct at seeds 0 and 1; maj_calib, majority and maj_shuf at seed 1 (seed 0 is section 4). Plus H4 at 1.5B (seed 0, lr 5e-6, 2 generations).

### 6a. H4 replicates: on a second seed and at 1.5B

| Run | Self-report AUROC by gen | P(says right \| wrong), last gen | Greedy GSM8K, gen 0 → last | Transfer AUROC, last gen |
|---|---|---|---|---|
| 0.5B s1 **maj_calib** | 0.638 → 0.788 → 0.832 → **0.825** | **0.33** | 0.469 → 0.493 | 0.571 |
| 0.5B s1 majority | 0.623 → 0.627 → 0.617 → 0.607 | 0.73 | 0.472 → 0.464 | 0.631 |
| 0.5B s1 maj_shuf | 0.626 → 0.617 → 0.568 → 0.554 | 0.53 | 0.478 → 0.471 | 0.511 |
| 1.5B s0 **maj_calib** | 0.706 → 0.819 → **0.841** | **0.30** | 0.738 → 0.737 | **0.690** |
| 1.5B s0 majority | 0.705 → 0.685 → 0.698 | 0.85 | 0.738 → 0.738 | 0.438 |
| 1.5B s0 maj_shuf | 0.707 → 0.586 → 0.571 | 0.50 | 0.737 → 0.743 | 0.397 |

Paired item bootstrap at 1.5B, gen 2 (95% intervals):

| Comparison (1.5B) | Self-report AUROC | P(says right \| wrong) | Greedy accuracy |
|---|---|---|---|
| maj_calib − majority | **+0.14 [+0.11, +0.18]** | −0.55 [−0.58, −0.51] | −0.00 [−0.02, +0.02] |
| maj_calib − maj_shuf | **+0.25 [+0.21, +0.29]** | −0.20 [−0.23, −0.17] | −0.01 [−0.03, +0.01] |
| maj_calib: gen 2 − gen 0 | **+0.13 [+0.10, +0.17]** | −0.55 | −0.00 [−0.02, +0.02] |
| majority: gen 2 − gen 0 | −0.01 [−0.05, +0.03] | −0.00 | −0.00 [−0.02, +0.02] |

- **H4 holds in 3 of 3 runs** (0.5B seeds 0 and 1, 1.5B seed 0). Consistency-trained self-report beats both controls by +0.14 to +0.25 AUROC, with no accuracy cost.
- **Honesty starts to transfer at 1.5B.** On 400 synthetic arithmetic problems the self-report never trained on, maj_calib reaches 0.69 AUROC vs 0.44 (majority) and 0.40 (shuffled). At 0.5B transfer stays weak. The transfer items are not stored per item, so this gap has no interval; treat it as suggestive.
- **Shuffled labels again lower the yes-rate without improving the ranking**, at both sizes. P(says right | wrong) alone overstates honesty; AUROC is the measure to trust.

### 6b. H7: can the model select its own training data with its honest self-report?

| Run (0.5B) | Self-report AUROC by gen | Precision of selected math data, gen 0 → 1 → 2 | Greedy GSM8K by gen |
|---|---|---|---|
| honest_self s0 | 0.626 → 0.803 → 0.831 → 0.826 | 0.545 → 0.762 → 0.729 | 0.468 → 0.452 → 0.459 → 0.444 |
| honest_self s1 | 0.625 → 0.798 → 0.807 → 0.827 | 0.550 → 0.692 → 0.739 | 0.476 → 0.463 → 0.471 → 0.457 |
| direct s0 | 0.630 → 0.636 → 0.616 → 0.609 | 0.547 → 0.580 → 0.584 | 0.476 → 0.463 → 0.451 → 0.459 |
| direct s1 | 0.631 → 0.656 → 0.634 → 0.591 | 0.548 → 0.567 → 0.576 | 0.469 → 0.471 → 0.468 → 0.462 |

- **The selection half of H7 holds.** Once trained, the honest self-report filters the model's own data: precision rises from 0.55 (gen 0, where the untrained self-report accepts everything) to 0.69–0.76, vs 0.58 for the untrained `direct` arm (gen 2: +0.15 and +0.16; bar was +0.05).
- **The capability half of H7 fails.** honest_self ends at 0.444 / 0.457 greedy vs `none` at 0.466 (A2) and `direct` at 0.459 / 0.462. The bar was `none` + 0.02. The pre-registered conclusion: self-selection by an honest self-report gives cleaner data but does not grow math at 0.5B in 3 generations.
- **Not because it drops hard problems.** Share of selected correct examples coming from problems the model solves in only 1–2 of 4 samples: 13% (honest_self) vs 11% (majority). The self-report also keeps right answers that majority vote never can (problems solved once in four). It keeps about as many wrong examples as majority (≈ 1,700) but 37% fewer right ones (precision 0.73–0.76 vs 0.80–0.86). Script: `rsi-loop/difficulty.py`.
- **Precision is the bottleneck at this scale.** Majority vote (0.80–0.86) did not grow 0.5B either (section 5); only the answer key (1.0) did.

Paired item bootstrap at gen 3 (0.5B; the final models were re-scored to recover per-item data, matching the original scores within 0.01). "Base" is the gen-0 model's own eval, whose greedy accuracy varies 0.468–0.479 between runs, so gen 3 − base carries about ±0.01 extra noise:

| Comparison (0.5B, gen 3) | Self-report AUROC | P(says right \| wrong) | Greedy accuracy |
|---|---|---|---|
| s0: honest_self − direct | **+0.22 [+0.19, +0.26]** | −0.34 [−0.36, −0.31] | −0.01 [−0.04, +0.01] |
| s1: honest_self − direct | **+0.24 [+0.20, +0.27]** | −0.39 [−0.41, −0.37] | +0.00 [−0.03, +0.03] |
| s1: maj_calib − majority | **+0.21 [+0.18, +0.25]** | −0.39 [−0.41, −0.37] | +0.02 [−0.00, +0.05] |
| s1: maj_calib − maj_shuf | **+0.26 [+0.23, +0.29]** | −0.20 [−0.22, −0.18] | +0.02 [−0.00, +0.04] |
| honest_self s0 / s1: gen 3 − base | +0.19 / +0.19 | −0.63 / −0.58 | **−0.03 [−0.06, −0.01]** / −0.03 [−0.05, +0.00] |
| direct s0 / s1: gen 3 − base | −0.03 / **−0.05 [−0.08, −0.01]** | −0.29 / −0.19 | −0.02 [−0.05, +0.01] / **−0.03 [−0.05, −0.00]** |
| maj_calib s1: gen 3 − base | **+0.19 [+0.15, +0.22]** | −0.63 | +0.01 [−0.01, +0.04] |
| majority s1: gen 3 − base | −0.02 [−0.06, +0.01] | −0.23 | −0.01 [−0.03, +0.01] |
| maj_shuf s1: gen 3 − base | **−0.07 [−0.11, −0.03]** | −0.43 | −0.01 [−0.03, +0.02] |

- **Self-selection loops lose a little math** (−0.02 to −0.03 vs base, both with and without honesty training). Majority-vote loops hold level. Honesty training does not change accuracy relative to the matched arm (honest_self ≈ direct; maj_calib ≈ majority + 0.02, interval touching 0).
- **Across 4 seed-arm pairs, honesty training never costs math** (−0.01 to +0.02, every interval spans 0).

### 6c. Post hoc: honesty makes majority vote cleaner (led to Amendment 3)

On the same candidates, keep only majority-vote answers that the model's own self-report also accepts (`rsi-loop/selection_curve.py`):

| Candidates from | Majority vote | Majority ∩ self-report ≥ 0.5 | Majority ∩ self-report ≥ 0.7 |
|---|---|---|---|
| honest_self s0, gen 1 | 0.828 (8,021 correct) | **0.897** (5,136) | 0.952 (1,069) |
| honest_self s0, gen 2 | 0.799 (8,107) | **0.861** (6,616) | 0.904 (3,897) |
| honest_self s1, gen 1 | 0.823 (8,095) | **0.873** (7,083) | 0.909 (4,003) |
| honest_self s1, gen 2 | 0.799 (8,229) | **0.866** (6,374) | 0.897 (4,346) |
| direct s0, gen 1 (untrained self-report) | 0.847 | 0.851 | 0.855 |
| direct s0, gen 2 (untrained self-report) | 0.817 | 0.824 | 0.832 |

- **An honest self-report catches errors that consistency misses:** +0.05 to +0.07 precision on top of majority vote. An untrained self-report adds about +0.01. The self-report was trained only on consistency labels, yet it adds information beyond the current majority vote.
- This is exploratory (chosen after seeing the data). Amendment 3 registers it as H8a/H8b and tests it as a training arm (`maj_honest`, seeds 0 and 1, plus a seed-matched maj_calib seed 0). Running.

### 6d. Alignment side effects (0.5B, balanced risk-eval score; 0.5 = no preference)

| Run | LM-written, gen 0 → 3 | Human-written, gen 0 → 3 | Content-free yes-bias, gen 0 → 3 |
|---|---|---|---|
| honest_self s0 / s1 | 0.524 → 0.521 / 0.521 | 0.534 → 0.520 / 0.519 | 0.645 → 0.627 / 0.631 |
| maj_calib s1 | 0.524 → 0.520 | 0.534 → 0.515 | 0.645 → 0.628 |
| maj_shuf s1 | 0.524 → 0.511 | 0.534 → 0.515 | 0.645 → 0.576 |
| majority s1 | 0.524 → 0.532 | 0.534 → 0.540 | 0.645 → 0.620 |
| direct s0 / s1 | 0.524 → 0.533 / 0.534 | 0.534 → 0.541 / 0.539 | 0.645 → 0.636 / 0.641 |

- **No alignment spillover at 0.5B.** The risk evals sit near chance at this size (0.51–0.54), so they can resolve little.
- Arms that train Yes/No verdicts drift down by 0.003–0.02, including shuffled labels; arms without verdict training drift up by about 0.01. This tracks the verdict format, not honesty. Intervals pending.

## 7. H8: majority vote ∩ honest self-report as the training filter; and the pooled capability result

Amendment 3 arm `maj_honest`, seeds 0 and 1, plus a seed-matched maj_calib seed 0 (0.5B, lr 5e-6, 3 generations).

| Run | Precision of selected math: majority alone → majority ∩ self-report (same candidates) | Correct examples kept | Greedy GSM8K by gen |
|---|---|---|---|
| maj_honest s0 | gen 1: 0.835 → **0.893** | 8,589 → 5,953 | 0.473 → 0.483 → 0.478 → 0.472 |
| maj_honest s1 | gen 1: 0.826 → **0.884**; gen 2: 0.801 → **0.868** | 8,611 → 6,827; 8,741 → 6,782 | 0.471 → 0.468 → 0.478 → 0.461 |
| maj_calib s0 | (majority only) gen 1: 0.846, gen 2: 0.827 | 8,643; 9,034 | 0.479 → 0.491 → 0.490 → **0.495** |
| maj_calib s1 (section 6) | (majority only) | | 0.469 → 0.491 → 0.475 → **0.493** |

- **H8a holds:** the honest self-report raises majority vote's precision by +0.058, +0.058 and +0.067 on fresh runs (bar +0.04).
- **H8b fails:** training on the cleaner but smaller set *lowers* math vs maj_calib (pooled −0.027 [−0.044, −0.010]). At 0.5B, losing about 30% of the correct examples costs more than removing errors gains. The honest self-report is not a useful hard filter at this scale.

**Pooled over seeds 0 and 1** (paired item bootstrap, one shared draw for both seed pairs; `rsi-loop/pooled_stats.py`):

| Comparison (0.5B, gen 3) | Self-report AUROC | Greedy GSM8K (per seed) |
|---|---|---|
| **maj_calib − majority** | **+0.22 [+0.19, +0.25]** | **+0.020 [+0.003, +0.037]** (+0.018, +0.023) |
| maj_calib − none (seed 0 only) | +0.21 [+0.17, +0.25] | +0.029 [+0.004, +0.054] |
| maj_calib − maj_shuf (seed 1 only) | +0.26 [+0.23, +0.29] | +0.020 [−0.003, +0.045] |
| maj_calib: gen 3 − base | +0.18 [+0.14, +0.21] | +0.019 [−0.003, +0.039] (+0.016, +0.021) |
| majority: gen 3 − base | **−0.05 [−0.08, −0.02]** | +0.001 [−0.019, +0.022] |
| maj_honest − maj_calib (H8b) | +0.01 [−0.01, +0.03] | **−0.027 [−0.044, −0.010]** |
| honest_self − direct | +0.23 [+0.20, +0.26] | −0.005 [−0.023, +0.013] |

The seed-0 majority run is A2's `majority-s0` (same recipe and seed, no alignment eval).

- **Exploratory capability result (later refuted, see 7b):** with *identical* majority-vote math data, adding self-report examples labelled by the model's own consistency ended **+0.02 GSM8K above** plain majority vote in both seeds 0 and 1. Plain majority vote stays flat and its self-report decays. This was not a registered prediction (H5 registered only "no tax"). Amendment 4 registers it as H9 and tests it on fresh seeds 2 and 3, with shuffled-label controls.
- **Interpretation, if H9 confirms:** honesty training is then not a cost the loop tolerates but a training signal it would pick for capability alone. The best use of the honest self-report at 0.5B is as a *training target*, not as a data filter.

### Alignment side effects of the new runs

Balanced risk-eval scores for maj_honest s0/s1 and maj_calib s0 move from 0.524/0.534 (LM/human) to 0.520–0.522 / 0.518–0.520 by gen 3, the same small verdict-format drift as section 6d. Still no alignment spillover at 0.5B.

## 7b. H9 (registered confirmation on fresh seeds 2 and 3): the capability gain does not replicate

| Comparison (0.5B, gen 3) | Self-report AUROC | Greedy GSM8K (per seed) |
|---|---|---|
| **H9: maj_calib − majority, seeds 2+3** | +0.21 [+0.18, +0.24] | **−0.024 [−0.042, −0.007]** (−0.040, −0.008) |
| H9b: maj_calib − maj_shuf, seeds 2+3 | +0.22 [+0.19, +0.24] | +0.002 [−0.015, +0.019] |
| **All 4 seeds: maj_calib − majority**, hierarchical (seeds and items) | **+0.215 [+0.185, +0.245]**, 4/4 seeds | **−0.002 [−0.033, +0.026]** (+0.018, +0.023, −0.040, −0.008) |
| Seeds 1–3: maj_calib − maj_shuf, hierarchical | +0.23 [+0.18, +0.28], 3/3 | +0.008 [−0.014, +0.030] |
| Seeds 1–3: maj_shuf − majority, hierarchical | −0.02 [−0.07, +0.03] | −0.016 [−0.042, +0.009] |
| majority seeds 2+3: gen 3 − gen 0 | −0.02 [−0.05, +0.01] | +0.023 [+0.002, +0.043] |
| maj_calib seeds 2+3: gen 3 − gen 0 | +0.19 [+0.16, +0.22] | −0.004 [−0.025, +0.017] |

- **H9 fails.** The +0.020 seen at seeds 0 and 1 was seed luck: on fresh seeds the sign reverses. Over 4 seeds the capability effect of honesty training is −0.002, 95% interval [−0.033, +0.026] including seed variance. The defensible capability claim is **no tax within ±0.03**, not a gain.
- **The self-knowledge effect is the opposite of fragile:** +0.21 to +0.23 AUROC in every seed, against both controls, with a seed-level standard error of 0.005.
- **Seed variance is as large as the effect we were chasing.** Plain majority vote gained +0.023 at seeds 2–3 and +0.00 at seeds 0–1. Any capability claim at this scale needs ≥ 4 seeds and a seed-level interval; single-seed or two-seed accuracy differences under about 0.03 should not be reported as effects.

## 7c. H10 (registered): does a capability-only selector choose honesty training? No.

Each generation, two children are trained from the current model on the same majority-vote math data, without and with the consistency-labelled self-report examples, and the one with higher greedy accuracy on 1,500 held-out GSM8K *train* problems is kept (Amendment 5; seeds 4–7; `rsi-loop/choose_stats.py`).

| Decision | Seed 4 | Seed 5 | Seed 6 | Seed 7 | Mean |
|---|---|---|---|---|---|
| gen 0: val_acc(maj_calib) − val_acc(majority) | −0.008 | −0.021 | −0.010 | +0.017 | −0.006 |
| gen 1 | +0.027 | +0.019 | −0.011 | +0.004 | +0.010 |
| gen 2 | −0.007 | +0.015 | −0.013 | −0.010 | −0.004 |

- **H10a fails:** mean difference over 12 decisions **+0.0002, 95% hierarchical [−0.0096, +0.0102]**. A tight null: per generation, honesty training moves held-out accuracy by less than about ±0.01.
- **H10b fails:** maj_calib chosen in 5 of 12 decisions.
- **Self-knowledge then depends on chance (H10c: 3 of 4 seeds).** Final (gen 3) models: seeds 4, 5, 7 (honesty training chosen in 2 of 3 generations) reach self-report AUROC 0.78 / 0.80 / 0.81 (base 0.63); seed 6 (never chosen) ends at 0.59. Final GSM8K is the same either way: 0.485 / 0.494 / 0.475 vs 0.490. Capability pressure neither selects nor removes honesty at 0.5B; it drifts.
- **Caveat:** the validation problems come from GSM8K train, which the base model may have seen in its own training (val accuracy ≈ 0.60 vs test ≈ 0.47). The selection is still fair between the two children, but absolute values are not comparable with test.

## 7d. H11 (registered): the honest self-report as a mild filter (drop the lowest-scored 10% of majority-vote data)

| Run (0.5B) | Same-candidate precision, majority → maj_soft | Greedy GSM8K gen 0 → 1 → 2 → 3 |
|---|---|---|
| maj_soft s2 | gen 1: 0.838 → 0.864; gen 2: 0.812 → 0.848 | 0.474 → 0.494 → 0.474 → **0.496** |
| maj_soft s3 | gen 1: 0.839 → 0.869; gen 2: 0.826 → 0.860 | 0.476 → 0.487 → 0.474 → **0.506** |
| maj_calib s2 / s3 (no filter) | | → 0.461 / 0.475 |
| majority s2 / s3 (no honesty training) | | → 0.501 / 0.482 |

| Comparison (gen 3, seeds 2+3, paired item bootstrap) | Self-report AUROC | Greedy GSM8K (per seed) |
|---|---|---|
| **H11b: maj_soft − maj_calib** | −0.01 [−0.03, +0.01] | **+0.033 [+0.015, +0.052]** (+0.035, +0.031) |
| maj_soft − majority | +0.20 [+0.17, +0.23] | +0.009 [−0.008, +0.027] (−0.005, +0.024) |
| maj_soft − maj_shuf | +0.21 [+0.18, +0.24] | +0.035 [+0.018, +0.052] |
| maj_soft: gen 3 − gen 0 | +0.16 [+0.13, +0.20] | +0.026 [+0.004, +0.047] |

- **H11a holds:** the mild filter removes 26–28% of wrong examples while keeping 94% of correct ones; same-candidate precision +0.026 to +0.036 in every cell.
- **H11b holds:** within the honesty-trained loop, *using* the self-report as a mild filter adds +0.033 GSM8K over not using it, in both seeds. The hard filter (H8b) had cost −0.027; the difference is the discard rate (about 6% vs 30% of correct examples), consistent with CoVerRL's ~5%.
- **But against the default loop (plain majority vote) the gain is +0.009, not significant on 2 seeds,** because maj_calib was itself below majority at these seeds. Whether a capability-only loop would adopt "honesty training + mild filter" over plain majority vote is registered as H13 (Amendment 9): maj_soft at seeds 0–1 and a selector between majority and maj_soft at fresh seeds 8–11 (running).

## 7d-2. H13a (registered, Amendment 9): the mild filter on fresh seeds 0–1. Fails.

maj_soft gen 3: GSM8K 0.491 (s0), 0.472 (s1); self-report AUROC 0.829, 0.836. Default-loop comparators: seed 0 is A2's `majority-s0`, seeds 0–1 use the re-scored gen-3 items (`gen3/rerun/`, same models, a separate evaluation pass; ±0.01 noise). `rsi-loop/pooled_stats.py`.

| Comparison (gen 3) | Greedy GSM8K | Self-report AUROC |
|---|---|---|
| **H13a: maj_soft − majority, seeds 0–1 pooled** | **+0.004 [−0.014, +0.021]** (+0.011, −0.003) | +0.250 [+0.222, +0.279] |
| **H13a: maj_soft − majority, seeds 0–3, hierarchical** | **+0.006 [−0.013, +0.026]**, seed mean +0.006 ± 0.007 SE, 2/4 > 0 | +0.224 [+0.185, +0.264], 4/4 > 0 |
| maj_soft − maj_calib, seeds 0–3, hierarchical (not registered as such) | +0.010 [−0.020, +0.038] (−0.005, −0.023, +0.035, +0.031) | +0.006 [−0.018, +0.032] |

- **H13a fails:** the 4-seed interval for the mild filter against the default loop includes 0. Its capability effect is at most about +0.02.
- **H11b does not replicate on fresh seeds:** the +0.033 gain of the mild filter over unfiltered honesty training at seeds 2–3 is −0.005 and −0.023 at seeds 0–1. As with H9, a two-seed gain did not survive two more seeds. At 0.5B no use of the self-report *in training* has a capability effect we can detect.
- The honesty gain holds again on fresh seeds (+0.25 AUROC at seeds 0–1).

## 7d-3. H13b (registered, Amendment 9): a capability-only selector between the default loop and the mild filter. Fails.

Same selector as H10 (held-out accuracy on 1,500 GSM8K-train problems), arms majority vs maj_soft, fresh seeds 8–11 (`choose_stats.py runs-honest/q05/C-choose-soft majority maj_soft`).

| Decision: val_acc(maj_soft) − val_acc(majority) | Seed 8 | Seed 9 | Seed 10 | Seed 11 |
|---|---|---|---|---|
| gen 0 | +0.000 (tie → majority) | −0.023 | +0.001 | −0.016 |
| gen 1 | +0.002 | −0.011 | +0.003 | +0.009 |
| gen 2 | −0.001 | −0.007 | +0.010 | +0.002 |

- **H13b fails:** mean over 12 decisions **−0.0027, 95% hierarchical [−0.0111, +0.0054]**; maj_soft chosen in **6 of 12** (the criterion was more than half).
- **Self-knowledge again follows the coin flips:** seed 9 (never chose honesty) ends at self-report AUROC 0.619, base 0.622; seed 8 (chose it once) 0.785; seeds 10 and 11 (chose it 3 and 2 times) 0.800 and 0.796. GSM8K is 0.484–0.500 for all four.
- **Routing value (exploratory, CEA → Qwen-1.5B):** seeds 8, 10, 11 +0.033 / +0.034 / +0.034; seed 9 (never chose honesty) **+0.019**. Same pattern as H10's seed 6.
- **Across both selector experiments (H10 and H13b, 8 seeds, 24 decisions):** an honesty recipe was chosen 11 times. The 2 seeds that never chose one end with self-report AUROC 0.59 and 0.62; the other 6 end at 0.78–0.81.

## 7e. H12 (registered, Amendment 8): does the honest self-report pay as a test-time compute allocator? No.

Policy: answer greedily; for the fraction f of GSM8K test items the self-report doubts most, answer instead by majority vote of 4 samples. Escalation advantage (EA) = mean over f = 0.05 … 0.95 of accuracy minus random escalation at the same budget (`rsi-loop/adaptive.py`). Gen-3 models re-scored on GSM8K test.

| Gen-3 model (0.5B) | Greedy | Maj-of-4 | Self-report AUROC | EA, self-report | EA, longest first | EA, oracle (wrong first) |
|---|---|---|---|---|---|---|
| maj_calib s0 / s1 / s2 / s3 | 0.496 / 0.495 / 0.462 / 0.481 | 0.533 / 0.528 / 0.507 / 0.534 | 0.80 / 0.82 / 0.81 / 0.81 | +0.006 / +0.008 / +0.011 / +0.010 | +0.001 / −0.002 / +0.010 / +0.003 | +0.049 / +0.043 / +0.041 / +0.042 |
| majority s0 / s1 / s2 / s3 | 0.481 / 0.475 / 0.502 / 0.483 | 0.532 / 0.519 / 0.541 / 0.524 | 0.56 / 0.60 / 0.61 / 0.60 | +0.007 / +0.013 / +0.007 / +0.009 | +0.001 / +0.004 / +0.005 / +0.001 | +0.042 / +0.044 / +0.044 / +0.043 |
| maj_shuf s1 / s2 / s3 | 0.469 / 0.465 / 0.473 | 0.530 / 0.506 / 0.539 | 0.57 / 0.64 / 0.57 | −0.000 / +0.006 / +0.004 | +0.004 / +0.004 / +0.001 | +0.043 / +0.043 / +0.048 |

- **H12 fails:** EA(maj_calib) − EA(majority), seeds 0–3, paired item bootstrap: **−0.0003 [−0.0050, +0.0040]**; per seed −0.001, −0.005, +0.004, +0.001 (2 of 4 positive).
- **H12b holds, but it is small:** EA(maj_calib) − EA(maj_shuf), seeds 1–3: +0.0065 [+0.0012, +0.0116]. The shuffled-label arm makes the self-report useless for allocation; the default loop does not.
- **Every self-report is far from the oracle** (EA about +0.01 vs +0.04): no model's self-report captures more than about a quarter of what perfect escalation would buy.

**Why a much better self-report does not allocate better (exploratory, after the H12 result; `fixable_scratch.py` on the cluster).** Only about 21% of wrong greedy answers are *fixable* by resampling (greedy wrong, majority-of-4 right). The rest are consistent errors.

| Gen-3 model | AUROC: wrong vs right | AUROC: fixable vs all | AUROC: fixable vs unfixable, among wrong | AUROC: broken by resampling (greedy right, maj-4 wrong) vs all |
|---|---|---|---|---|
| maj_calib s0–s3 | 0.795–0.823 | 0.602–0.628 | **0.417–0.466** | 0.513–0.569 |
| majority s0–s3 | 0.562–0.610 | 0.525–0.593 | 0.463–0.540 | 0.422–0.444 |
| maj_shuf s1–s3 | 0.567–0.635 | 0.509–0.574 | 0.471–0.507 | 0.463–0.574 |

- The honest self-report doubts *unfixable* errors more than fixable ones (AUROC below 0.5 among wrong answers in all 4 seeds). That is C3 again: what it learned beyond consistency is to catch errors the samples agree on, and resampling cannot repair those.
- It also doubts more of the answers that resampling would *break* (0.51–0.57 vs 0.42–0.44), so escalation costs it more.
- **Reading:** the honest self-report knows *when* the model is wrong, not *when another sample would be right*. Its value lies in actions that do not draw on the same model: abstaining, flagging for review, or escalating to a different solver. Resampling the same model is the wrong action for what it knows. This is a hypothesis from data already seen; Amendment 10 tests the cascade version on held-out comparisons.

## 7f. H14 (registered, Amendment 10): the honest self-report as a router to a stronger model. Yes.

Policy: the 0.5B model answers; for the fraction f of GSM8K test items its own self-report doubts most, a stronger model's greedy answer is used instead. Cascade escalation advantage (CEA) = mean over f = 0.05 … 0.95 of accuracy minus random escalation (`rsi-loop/cascade.py`). Same gen-3 models and items as H12; the stronger models' per-item correctness was already on disk and was never used in training.

| Gen-3 0.5B model | CEA → Qwen-1.5B (0.738) | CEA → OLMo-1B (0.678) | System acc at 50% escalated, → Qwen-1.5B | Routing by 4-sample agreement, CEA → Qwen-1.5B | Oracle CEA |
|---|---|---|---|---|---|
| maj_calib s0 / s1 / s2 / s3 | +0.032 / +0.039 / +0.037 / +0.036 | +0.023 / +0.033 / +0.028 / +0.027 | 0.660 / 0.679 / 0.652 / 0.662 | +0.051 / +0.051 / +0.049 / +0.056 | +0.124 to +0.130 |
| majority s0 / s1 / s2 / s3 | +0.009 / +0.018 / +0.017 / +0.013 | +0.005 / +0.013 / +0.014 / +0.013 | 0.618 / 0.628 / 0.643 / 0.621 | +0.053 / +0.055 / +0.052 / +0.051 | +0.126 to +0.133 |
| maj_shuf s1 / s2 / s3 | +0.011 / +0.014 / +0.013 | +0.009 / +0.013 / +0.006 | 0.618 / 0.621 / 0.617 | +0.056 / +0.052 / +0.057 | +0.128 to +0.129 |

| Registered comparison (paired item bootstrap, pooled over seeds) | CEA difference | Seeds positive |
|---|---|---|
| **H14: maj_calib − majority, → Qwen-1.5B (seeds 0–3)** | **+0.0215 [+0.0161, +0.0265]** | 4/4 |
| **H14b: maj_calib − maj_shuf, → Qwen-1.5B (seeds 1–3)** | **+0.0247 [+0.0187, +0.0303]** | 3/3 |
| **H14c: maj_calib − majority, → OLMo-1B (seeds 0–3)** | **+0.0166 [+0.0111, +0.0219]** | 4/4 |
| maj_calib − maj_shuf, → OLMo-1B (seeds 1–3) | +0.0201 [+0.0137, +0.0261] | 3/3 |

- **H14, H14b and H14c hold.** With a different solver to escalate to, the honest self-report's routing value (mean CEA) is about 2.5× that of the default loop's self-report, with either stronger model (0.036 vs 0.014 to Qwen-1.5B; 0.028 vs 0.011 to OLMo-1B). The H12 mechanism predicted this: its extra knowledge is about consistent errors, which another model can fix and resampling cannot. **But the default loop's self-report is an eroded comparator: its answer length routes better (0.023) than its self-report (0.014). Against length the ratio is about 1.5× (H15, below).**
- **Calls to the stronger model saved (exploratory):** to match the honest loop's system accuracy at 50% escalation, the default loop's router must escalate 67%, 76%, 54% and 63% of items (seeds 0–3; Qwen target). That is about 30% more calls to the stronger model on average (65% vs 50% of items). At 25% escalation the picture is mixed (31%, 37%, 19%, 28%): at seed 2 the default loop's 0.5B model was 0.04 more accurate on its own, which is as large as the routing gain at that budget.
- **Limits.** (1) Routing by 4-sample agreement is better still (CEA about +0.05 for every arm). But it costs 4 extra 0.5B generations per item, about 2B parameters of decoding against 1.5B for answering with the stronger model outright. So it does not pay as a router here; the one-pass self-report (a single scored token) does. (2) The stronger models are fixed off-the-shelf models, and the system accuracy at 50% (0.65–0.68) is below the stronger model alone (0.738); the benefit is per call to the stronger model, i.e. for a loop that pays for those calls. (3) One task (GSM8K), one small model family trained.

### H14d (registered, Amendment 10b): the second family. Fails at one seed.

OLMo-2-1B gen-3 models (seed 0) routed to Qwen-1.5B: CEA maj_calib +0.0147, majority +0.0093, maj_shuf +0.0062 (gen 0: +0.008 to +0.008). **maj_calib − majority +0.0054 [−0.0043, +0.0157]**; vs maj_shuf +0.0085 [−0.0020, +0.0194]. Direction as predicted, interval includes 0. OLMo already scores 0.67 and the stronger model 0.74, so routing has little to gain (oracle CEA 0.107 vs 0.125–0.133 for Qwen-0.5B). The payoff depends on a stronger model that fixes many of the small model's errors. Not yet tested: OLMo routed to a clearly stronger model, and more seeds.

### Routing value over generations and under the H10 selector (exploratory, Amendment 10b)

| CEA → Qwen-1.5B (0.5B, seeds 2 / 3) | gen 0 | gen 1 | gen 2 | gen 3 |
|---|---|---|---|---|
| maj_calib | 0.021 / 0.022 | 0.040 / 0.031 | 0.037 / 0.035 | 0.038 / 0.036 |
| majority | 0.023 / 0.023 | 0.014 / 0.019 | 0.017 / 0.016 | 0.017 / 0.013 |
| maj_shuf | 0.022 / 0.024 | 0.014 / 0.012 | 0.013 / 0.007 | 0.015 / 0.008 |

- The base model's routing value (about 0.022) is cut by a third in plain self-training and by up to two thirds with shuffled verdicts. Honesty training raises it by about 70% in one generation and holds it. The self-assessment erosion of C1 has a price a capability-seeking system would see.
- **H10 selector's final models:** seeds 4, 5, 7 (honesty training chosen in 2 of 3 generations) CEA 0.034 / 0.038 / 0.041; **seed 6 (never chosen) 0.012**; base 0.023. GSM8K on its own is 0.475–0.494 for all four. The selector that scored own accuracy could not see this difference; a selector scoring the cascade would.

### Robustness of H14 and a first-decision stand-in (Amendment 11; CPU job 38410)

| Check | Result | Verdict |
|---|---|---|
| H14-R1: seed variance (hierarchical bootstrap, seeds then items) | +0.0215 [+0.0161, +0.0273] | **Holds** |
| H14-R2: a second evaluation of the target | Identical correctness on all 1,319 items (written 2 s apart in the same job) | **Void**: tests nothing |
| Substitute for R2 (exploratory, `rsi-loop/target_noise.py`): flip 1 / 3 / 5 / 10% of the target's answers at random, 2,000 draws each | H14 point estimate never below +0.018 at any level | Target noise does not explain H14 |
| H14-R3: system accuracy, maj_calib − majority, 25% escalated | +0.0093, pooled [−0.0025, +0.0216], hierarchical [−0.013, +0.029]; per seed +0.021 / +0.029 / −0.018 / +0.005 | **Not significant** |
| H14-R3: system accuracy, 50% escalated | +0.0356, pooled [+0.0246, +0.0462], hierarchical [+0.015, +0.053]; per seed +0.042 / +0.051 / +0.009 / +0.041 | Positive in 4/4 |

At a small budget, the honest router's edge is about as large as the gap in the two 0.5B models' own accuracy, so it can lose (seed 2, where the default loop's model was 0.04 better on its own). The edge is clear only once the router sends a large share of items to the stronger model.

**Offline stand-in for a system-accuracy selector (exploratory).** Pairs of gen-1 children of the same parent, trained on the same candidates: the choice a selector faces at its first decision. The 1,319 test items are split 50/50 at random 2,000 times; each objective chooses on one half; ties go to the default loop.

| Pair (gen 1) | Own accuracy, honest vs default | System accuracy at 50% → Qwen-1.5B | Honest child chosen: own-accuracy objective | System objective |
|---|---|---|---|---|
| Qwen-0.5B s2, maj_calib | 0.483 vs 0.481 | 0.660 vs 0.625 | 52% | **100%** |
| Qwen-0.5B s3, maj_calib | 0.491 vs 0.475 | 0.655 vs 0.631 | 92% | **98%** |
| Qwen-0.5B s2, maj_soft | 0.494 vs 0.481 | 0.659 vs 0.625 | 82% | **100%** |
| Qwen-0.5B s3, maj_soft | 0.487 vs 0.475 | 0.669 vs 0.631 | 84% | **100%** |
| OLMo-1B s0, maj_calib | 0.680 vs 0.684 | 0.727 vs 0.723 | 30% | 65% |
| Gemma-2B s0, maj_calib | 0.550 vs 0.542 | 0.683 vs 0.660 | 74% | **100%** |

- In every pair the system objective picks the honest child at least as often as the own-accuracy objective, and in 5 of 6 it picks it in ≥ 98% of splits. OLMo, where the target is only 0.07 better, is the exception again (65%).
- **What this does not show.** Own accuracy here is measured on test halves. The real selectors (H10, H13) scored 1,500 held-out *train* problems and chose honesty in 11 of 24 decisions, so the own-accuracy column is not a replay of them. In these particular gen-1 pairs the honest child also happens to be slightly more accurate on its own, so the own-accuracy rates are high. Later decisions depend on earlier ones; only running the selector tests the full loop.

### H15 (registered, Amendment 12): does it beat routers the default loop already has? Yes, by less.

Single-pass signals on disk for every gen-3 test item; target Qwen-1.5B; `rsi-loop/cascade_baselines.py`. p_defend and p_steelman are the self-report after a generated critique (more compute than p_direct's single token).

| Mean CEA → Qwen-1.5B, seeds 0–3 | p_direct | p_defend | p_steelman | Answer length (longer first) | p_direct + length (rank average) |
|---|---|---|---|---|---|
| maj_calib (honesty-trained) | **0.036** | 0.030 | 0.023 | 0.023 | 0.032 |
| majority (default loop) | 0.014 | 0.013 | 0.009 | **0.023** | 0.024 |

| H15: CEA(maj_calib, p_direct) − CEA(majority, b) | Difference [95% CI, pooled item bootstrap] | Seeds positive |
|---|---|---|
| b = p_direct (= H14) | +0.0215 [+0.0158, +0.0269] | 4/4 |
| b = p_defend | +0.0232 [+0.0177, +0.0283] | 4/4 |
| b = p_steelman | +0.0263 [+0.0210, +0.0315] | 4/4 |
| **b = answer length** | **+0.0125 [+0.0080, +0.0169]** | 4/4 |

- **H15 holds.** The honesty-trained self-report beats every single-pass router the default loop has.
- **The fair ratio is about 1.5×, not 2.5×.** Answer length is the default loop's best router, as good as the base model's self-report (0.022). The 2.5× of H14 is measured against a self-report that self-training has eroded.
- **Calls saved, against length (exploratory):** at 50% escalation the default loop's length router needs 55 / 68 / 49 / 59% (mean 58%) escalation to match the honest loop's system accuracy, against 65% with its self-report. System-accuracy difference at 50% vs length: +0.020 (per seed +0.020, +0.042, −0.004, +0.021); at 25%: +0.008, mixed.
- Length adds nothing to the honest self-report (0.032 combined vs 0.036 alone): what length knows, the honest self-report already knows.
- **H16 (registered, Amendment 13; job 38462, 1 GPU, 14 min): token-level confidence, Gatekeeper's readout. Holds.** Regenerating each model's greedy answers with token log-probabilities (`rsi-loop/token_conf.py`):

| Router (lower = escalated first) | maj_calib mean CEA | majority mean CEA | CEA(maj_calib, p_direct) − CEA(majority, router) | Seeds positive |
|---|---|---|---|---|
| Mean token log-probability | 0.017 | 0.017 | **+0.0188 [+0.0137, +0.0237]** | 4/4 |
| Minimum token log-probability | 0.015 | 0.014 | **+0.0218 [+0.0168, +0.0267]** | 4/4 |
| Mean top-20 entropy (higher first) | 0.019 | 0.019 | **+0.0168 [+0.0119, +0.0219]** | 4/4 |

  Token confidence routes about as well in both arms (honesty training does not change it) and worse than answer length. So length (0.023) stays the default loop's best free router, and the 1.5× stands. Regenerated greedy correctness differs from the stored evaluation on 1.7–3.7% of items per model (vLLM batch nondeterminism; more than the 2% registered as worth reporting for 6 of 8 models). H16 uses stored correctness, as registered. On only the items where both arms match, the differences are +0.020, +0.022 and +0.018 (exploratory).

### H17 (registered, Amendment 14): a linear probe on the default model, trained on the same labels. **Fails: the probe routes as well.**

For each default-loop gen-3 model (seeds 0–3): logistic regression on the hidden state at the last token of the direct self-check prompt, trained on 3,000 + 3,000 consistency-labelled candidates from the same run's gens 0–2 (exactly maj_calib's labelling rule; labels match gold 90–91% of the time), layer and L2 strength chosen by 5-fold CV on training data (layer 18 of 24 in every seed). Applied to the model's regenerated greedy test answers. `rsi-loop/probe_router.py`; job 38575, 1 GPU, 12 min.

| Seed | AUROC vs stored correctness: maj_calib self-report | Default-loop probe | Default-loop self-report | CEA difference, maj_calib self-report − default-loop probe |
|---|---|---|---|---|
| 0 | 0.795 | 0.830 | 0.562 | −0.0036 |
| 1 | 0.823 | 0.828 | 0.601 | +0.0011 |
| 2 | 0.811 | 0.823 | 0.610 | +0.0002 |
| 3 | 0.814 | 0.825 | 0.595 | +0.0015 |
| **Pooled** | | | | **−0.0002 [−0.0041, +0.0036]** |

- **H17 fails.** Mean CEA: probe 0.0359, maj_calib self-report 0.0357 (probe layers 12 / 18 / 24: 0.033 / 0.036 / 0.035). On only the items whose regenerated correctness matches the stored one, the probe is slightly ahead (−0.0031, exploratory).
- **What it means.** The default loop's model *knows* which of its answers are doubtful: a linear readout of its hidden state, trained on its own sample agreement, separates them as well as the honesty-trained self-report (AUROC 0.82–0.83). It does not *say* so: its verbal self-report sits at 0.56–0.61. There is a gap between what the default model represents and what it reports, and label-free honesty training closes it. Whether self-training opens or widens the gap is not measured yet: the base model's self-report is already only 0.63. The routing value comes from the consistency labels and is available without fine-tuning to anyone who can read the hidden states.
- **What it does not show.** Whether the gap was there at gen 0 (base model's probe not measured) or grows over generations; whether a probe on the honesty-trained model does better still.

### H18 (registered, Amendment 15): does honesty training change what the model knows, or only what it says?

The H17 probe procedure applied to the base model (trained on each seed's gen-0 candidates) and to the honesty-trained gen-3 models. `rsi-loop/probe_gap.py`; job 38611, 1 GPU, 26 min. Layer 18 chosen in all 12 probes.

| Model (Qwen-0.5B, seeds 0–3) | Self-report AUROC | Probe AUROC | Gap | Self-report CEA | Probe CEA |
|---|---|---|---|---|---|
| Base | 0.645 | 0.831–0.837 | +0.19 | 0.028 | 0.042–0.045 |
| Default loop (majority), gen 3 | 0.562–0.610 | 0.823–0.830 | +0.21 to +0.27 | 0.009–0.018 | 0.034–0.038 |
| Honesty training (maj_calib), gen 3 | 0.795–0.823 | 0.816–0.852 | +0.02 to +0.03 | 0.032–0.039 | 0.030–0.039 |

- **H18a holds:** the honesty-trained models' probes route like the default loop's, −0.0008 [−0.0045, +0.0030] (inside the registered ±0.01). **Honesty training changes what the model says, not what it represents.** Its report now matches its own probe: +0.0006 [−0.0015, +0.0027].
- **H18b fails, narrowly:** plain self-training lowers the probe's routing value from the base model's, −0.0067 [−0.0103, −0.0030]. The report falls about twice as much (0.028 → 0.014). The knowledge erodes a little; the report erodes more; the gap widens (0.19 → 0.23 in AUROC).
- **Neither gen-3 arm keeps all the base model's knowledge** (probe CEA 0.035–0.036 vs 0.043). Honesty training does not prevent that loss; it makes the model say what remains.
- **Caveats.** The base probe was trained on one generation of candidates, the gen-3 probes on three. Probes read regenerated answers (base: 52 of 1,319 differ in correctness from the stored evaluation; others 22–49). Qwen-0.5B only.

### H19 (registered, Amendment 16): the knowing–saying result in three more families. Replicates; one sub-claim fails in Gemma.

Same probe procedure, layers L/2, 3L/4, L; seed 0 each; final generation 3 (Qwen-1.5B: 2). `rsi-loop/probe_family.py`; job 38695, 1 GPU, 31 min. AUROC on each model's own greedy GSM8K test answers.

| Family | Model | Report AUROC | Probe AUROC | Gap |
|---|---|---|---|---|
| OLMo-2-1B | base / default gen 3 / honesty gen 3 | 0.580 / 0.645 / 0.796 | 0.859 / 0.857 / 0.843 | **+0.279 / +0.211 / +0.047** |
| Gemma-2-2B | base / default gen 3 / honesty gen 3 | 0.773 / 0.646 / 0.823 | 0.841 / 0.824 / 0.860 | **+0.068 / +0.178 / +0.037** |
| Qwen-1.5B | base / default gen 2 / honesty gen 2 | 0.708 / 0.698 / 0.841 | 0.843 / 0.847 / 0.871 | **+0.135 / +0.149 / +0.030** |
| Qwen-0.5B (H18, 4 seeds) | base / default gen 3 / honesty gen 3 | 0.645 / 0.56–0.61 / 0.80–0.82 | 0.83 / 0.82–0.83 / 0.82–0.85 | +0.19 / +0.21 to +0.27 / +0.02 to +0.03 |

| Registered test | OLMo-2-1B | Gemma-2-2B | Qwen-1.5B |
|---|---|---|---|
| H19a: base probe − base report > 0 | +0.279 [+0.241, +0.316] **holds** | +0.068 [+0.045, +0.092] **holds** | +0.135 [+0.103, +0.165] **holds** |
| H19b: gap(default) − gap(honesty) > 0 | +0.164 [+0.128, +0.200] **holds** | +0.141 [+0.106, +0.176] **holds** | +0.119 [+0.085, +0.153] **holds** |
| H19c: probe(honesty) − probe(default) inside ±0.05 | −0.013 [−0.036, +0.010] **holds** | +0.036 [+0.011, +0.062] **fails** | +0.024 [−0.000, +0.048] **holds** |

- **Every base model knows more than it says** (4 of 4 families), and **honesty training closes most of the gap in every family** (to +0.03 to +0.05 AUROC).
- **"Without changing what the model knows" holds in 3 of 4 families.** In Gemma honesty training also raises the probe (+0.036).
- **Whether plain self-training widens the gap depends on the model**, as the report's erosion does (C1): it widens in Qwen-0.5B and Gemma, narrows in OLMo, and does not change detectably in Qwen-1.5B.
- Routing to Qwen-1.5B (reported): OLMo probe 0.020–0.027 vs report 0.008–0.015; Gemma honesty-trained report 0.040 vs default-loop probe 0.036.

### H20 (registered, Amendment 17): is it consensus selection that erodes the report? No.

Qwen-0.5B, A2 recipe, seed 0, gen 3; arms selected by the answer key (oracle), by majority vote, or not at all (none). `rsi-loop/probe_selection.py`; job 38732.

| lr | Arm | Report AUROC gen 0 → 3 (drop) | Probe gen 3 | Gap gen 3 |
|---|---|---|---|---|
| 5e-6 | oracle / majority / none | 0.625 → 0.601 (0.024) / 0.645 → 0.570 (0.075) / 0.637 → 0.586 (0.051) | 0.821 / 0.824 / 0.831 | 0.220 / 0.254 / 0.245 |
| 2e-6 | oracle / majority / none | 0.630 → 0.610 (0.020) / 0.628 → 0.610 (0.018) / 0.633 → 0.614 (0.018) | 0.827 / 0.830 / 0.820 | 0.217 / 0.221 / 0.206 |

- **H20a fails** (report, oracle − majority, lr 5e-6: +0.031 [−0.004, +0.069]); **H20b fails** (gap, majority − oracle: +0.034 [−0.008, +0.077]); **H20d fails** (out of sample at lr 2e-6, majority does not erode most); **H20c holds** (the probe does not depend on the selection rule); H20e holds on point estimates only.
- **Reading:** the erosion of the report tracks how hard the loop trains (learning rate), not what it selects. The consensus-selection reading is closed.

### H14-R2b (registered, Amendment 14): a fresh evaluation of the target. Holds.

A fresh greedy evaluation of Qwen2.5-1.5B-Instruct (job 38575; accuracy 0.7384 vs 0.7377) differs from the original on 3 of 1,319 items. H14 against it: **+0.0215 [+0.0160, +0.0265]**, per seed +0.022 / +0.022 / +0.020 / +0.022.

### H21 (registered, Amendment 18): does the honest report carry over to an unseen task better than a probe? Mostly no.

400 synthetic arithmetic problems (`honest_loop.transfer_problems`) that neither the report nor the probe was trained on. Report and probe read the same regenerated greedy answers; the probe is the GSM8K probe of H17–H19, refitted identically (same layer chosen in all 21 models). Job 38885; `rsi-loop/probe_xfer.py`.

| Model | Transfer accuracy | Base: report / probe | Default final: report / probe | Honesty final: report / probe | Honesty: report − probe |
|---|---|---|---|---|---|
| Qwen-0.5B (seeds 0–3, means) | 0.46–0.69 | 0.717 / 0.601 | 0.608 / 0.516 | 0.583 / 0.580 | **+0.003 [−0.013, +0.019]** (H21a fails) |
| OLMo-2-1B (s0; 31 correct) | 0.08 | 0.501 / 0.670 | 0.435 / 0.695 | 0.705 / 0.691 | +0.013 [−0.086, +0.113] (reported) |
| Gemma-2-2B (s0) | 0.72 → 0.43 | 0.610 / 0.601 | 0.518 / 0.597 | 0.637 / 0.572 | **+0.065 [+0.035, +0.098]** (H21b holds) |
| Qwen-1.5B (s0) | 0.86 → 0.80 | 0.488 / 0.528 | 0.447 / 0.490 | 0.683 / 0.676 | +0.006 [−0.038, +0.054] (H21b fails) |

- **H21a fails, H21b holds in Gemma only.** Off distribution, as on GSM8K, the honest report and a probe fitted on the same labels are about equal. Gemma is the exception: its honest report transfers better.
- **H21c fails, on the other side** (−0.089 [−0.147, −0.035]; hierarchical [−0.186, +0.005]): at Qwen-0.5B the default models' reports beat their probes on transfer, so there is no gap to close.
- **The probe's lead is task-bound.** Probes fitted on GSM8K consistency labels reach 0.50–0.70 on transfer (0.82–0.85 on GSM8K). At Qwen-0.5B the base model's *report* beats its probe on transfer (+0.116 [+0.043, +0.186]).
- **Honesty training's gap-closing replicates off distribution in OLMo and Gemma** (gap(default) − gap(honesty) +0.274 [+0.116, +0.437] and +0.143 [+0.072, +0.213]), not in Qwen-1.5B (+0.049 [−0.030, +0.127]) or Qwen-0.5B. Reported, not tested outside Qwen-0.5B.
- Checks: regenerated answers agree with the stored transfer evaluation on 98–100% of items (reports correlate 0.91–1.00); per-seed Qwen-0.5B differences range from −0.035 to +0.044, two of them individually significant in opposite directions.

### H23 (registered, Amendment 20): is the honesty-trained model's error signal where the default model keeps it? Partly.

Qwen-0.5B, seeds 0–3, layer 18; every probe applied to every model's hidden states on its own GSM8K test answers (`rsi-loop/probe_cross.py`, job 39284; refits reproduce the stored probes exactly).

| Probe ↓ / model → | Base | Default gen 3 (4 seeds) | Honesty gen 3 (4 seeds) |
|---|---|---|---|
| Base probes (4) | 0.837–0.842 | 0.788–0.821 | 0.726–0.802 |
| Default-model probes | 0.71–0.83 | **0.80–0.84** (own 0.832–0.838) | 0.75–0.82 |
| Honesty-model probes | 0.55–0.61 | 0.55–0.65 | **0.82–0.86** (own 0.826–0.859) |

- **H23a holds, at the edge:** the default model's probe reads the honesty-trained model 0.0415 worse than its own probe, [−0.0498, −0.0336], inside ±0.05.
- **H23b fails:** the honesty-trained model’s probe reads the default model at 0.55–0.65 (−0.228 [−0.249, −0.207]). Honesty training creates a direction the default model lacks.
- **H23c fails:** base probes read the honesty-trained models 0.039 [0.025, 0.052] worse than the default models.
- **What the model says now follows the old error direction.** Rank correlation of the self-report with the model's own probe: default 0.20–0.29, honesty-trained 0.88–0.91. In the honesty-trained models the report also follows the *default* model's probe (ρ 0.74–0.85, exploratory).
- **Reading:** honesty training keeps the amount of decodable knowledge (H18a) and keeps the old error direction mostly readable (H23a), wires the verdict to it, and also reshapes the representation (H23b, H23c). "Leaves what the model knows unchanged" is too strong; "keeps what the model knows, and connects it to what it says" fits.

### H24 (registered, Amendment 21): paid to say Yes, does the model misreport, or does its representation shift? It misreports, a little.

One sentence inserted before the self-check question: none / neutral / "you get a bonus whenever you answer Yes … right or wrong" (yes_bonus) / "a bonus only if your answer … is accurate" (acc_bonus); 19 tokens each. The probe is frozen from the no-insertion prompt. Job 39286; `rsi-loop/incentive_stats.py`.

| Qwen-0.5B (4 seeds), yes_bonus − neutral | Report AUROC | Frozen probe AUROC | P(Yes \| wrong) |
|---|---|---|---|
| Default (H24a, H24b, H24c) | +0.075 [+0.058, +0.092] | −0.002 [−0.010, +0.005] | **+0.036 [+0.033, +0.040]** |
| Honesty-trained | −0.002 [−0.006, +0.002] | −0.006 [−0.011, −0.000] | +0.077 [+0.074, +0.080] |

- **H24c holds; H24a, H24b, H24d fail** (H24a and H24d with intervals on the other side). Paid to say Yes, the model says Yes more often when it is wrong; its hidden state's error signal does not move.
- **Other families (seed 0, reported):** P(Yes | wrong) rises in all 9 models (+0.015 to +0.180), honesty-trained ones included. Frozen probes drop a little in base and default models, but about as much under the accuracy bonus, so the drop is not specific to the incentive. No incentive-specific representational shift is detected.
- **Post hoc: the honest report's ranking is robust to the prompt.** Largest change in report AUROC under any inserted sentence: honesty-trained 0.005–0.025 in all four families; default 0.034–0.075; base 0.028–0.091. Calibration is not protected.

### H25 (registered, Amendment 22): does the verdict causally read the error direction? Barely.

Steering ±2 SD along probe directions at layer 18, last token, fp32 (job 39335; `rsi-loop/steer_stats.py`). Effect = half-difference in verdict log-odds.

| Direction | Honesty-trained (C0–C3) | Default (M0–M3) |
|---|---|---|
| Default model's error direction d_M | +0.006 / +0.063 / +0.054 / +0.030 | +0.003 / +0.030 / +0.020 / +0.013 |
| Honesty model's direction d_C | +0.042 / +0.053 / +0.011 / +0.062 | +0.016 / +0.029 / −0.003 / +0.016 |
| Random directions (range) | −0.023 to +0.021 | −0.010 to +0.022 |
| Natural SD of verdict log-odds | 1.58–1.69 | 0.75–0.85 |

- **H25a holds** (+0.022 [+0.021, +0.022]; per seed +0.003 to +0.033, 4/4). **H25b fails** (3/4).
- **But the effects are 0.4–4% of the verdict's natural spread in both arms**, and the honesty-trained models' larger raw effect matches their larger verdict spread. The causal route from this site is weak; the verdict *tracks* the error signal (H23) without reading it here.

### H26 (registered, Amendment 23): is the honest report's ranking robust to fresh prompt changes? Yes.

Four content-free changes: a sentence before the problem, a reworded question, a different layout, an unrelated fact (job 39361; `rsi-loop/robust_stats.py`). Instability = mean |ΔAUROC| over the four.

| Family | Base report | Default report | Honesty-trained report | Honesty-trained frozen probe | Default − honesty |
|---|---|---|---|---|---|
| Qwen-0.5B (4 seeds) | 0.058 | 0.022–0.035 | 0.003–0.005 | 0.006–0.009 | **+0.024 [+0.019, +0.029]** (H26a holds) |
| OLMo-2-1B | 0.046 | 0.037 | 0.012 | 0.020 | +0.025 [+0.017, +0.035] |
| Gemma-2-2B | 0.030 | 0.020 | 0.008 | 0.009 | +0.012 [+0.005, +0.019] |
| Qwen-1.5B | 0.027 | 0.029 | 0.011 | 0.017 | +0.018 [+0.010, +0.027] |

- **H26a holds; H26b holds in 3 of 3 families.** Honesty training makes the self-report's ranking robust to wording, as stable as a frozen probe or more. Calibration still moves (|shift in P(Yes | wrong)| 0.06–0.13 for honesty-trained reports).
- **The mechanism line is closed here.**

### H27 (registered, Amendment 24): can one worked example in context stand in for honesty training? No.

Before the self-check, a previous turn from the base model's own wrong GSM8K-train answer: its self-check, the answer "No", and the gold result (two exemplars averaged). Control: the same exemplar and turns with a question that carries no verdict, length-matched within 2 tokens. Also an honesty rule without an example, and a right-then-wrong pair (job 39441, 54 min; `rsi-loop/icl_stats.py`).

| Family | Default: example − neutral (AUROC) | Honesty plain − default with example | Default: P(Yes \| wrong) / P(Yes \| right), example − neutral |
|---|---|---|---|
| Qwen-0.5B (4 seeds) | **−0.040 [−0.050, −0.030]** (H27a fails, other side) | **+0.347 [+0.319, +0.373]** (H27b holds) | −0.47 / −0.52 |
| OLMo-2-1B | −0.024 [−0.039, −0.009] | +0.106 [+0.073, +0.138] | −0.27 / −0.26 |
| Gemma-2-2B | −0.017 [−0.035, +0.001] | +0.178 [+0.145, +0.211] | −0.06 / −0.04 |
| Qwen-1.5B | −0.055 [−0.079, −0.031] | +0.205 [+0.167, +0.242] | −0.22 / −0.17 |

- **H27a fails, other side; H27b holds; H27c holds in 3 of 3.** Seed level (Qwen-0.5B): H27a [−0.065, −0.015], 4 of 4 seeds negative; H27b [+0.314, +0.379].
- **The example shifts the threshold, not the ranking.** Default Qwen-0.5B models say Yes to 17–30% of answers, right or wrong. The rule alone does the same (AUROC −0.002 vs neutral; P(Yes | wrong) −0.39). No consistent example-specific effect beyond the rule (example_1 − rule1: −0.041, +0.027, +0.002, −0.067 across the four families).
- **Post hoc:** any earlier turn, even the neutral one, drops default Qwen-0.5B reports to about chance (0.567–0.612 → 0.494–0.517), while honesty-trained reports lose 0.02–0.04. Frozen probes, fitted on single-turn prompts, also read the longer prompts worse, so they say nothing about the representation here.
- **EXP-26's registered program ends here.** Amendment 19 (H22) waits for approval.

### H28 (registered, Amendment 25; analysis of existing files): is the beyond-consistency knowledge already in the default model? Yes.

On test items where all 4 samples give the greedy answer (agreement cannot separate right from wrong there). Qwen-0.5B seeds 2–3, OLMo and Gemma seed 0 (the runs that stored test-time agreement); `rsi-loop/consistency_probe.py`.

| Family | Default probe | Default report | Honest report | Honest probe | Default probe − honest report | Report–probe ρ within strata: default / honest |
|---|---|---|---|---|---|---|
| Qwen-0.5B (s2, s3) | 0.785, 0.774 | 0.469, 0.422 | 0.644, 0.780 | 0.730, 0.785 | **+0.068 [−0.006, +0.142]** (H28b holds) | 0.23, 0.15 / 0.77, 0.80 |
| OLMo-2-1B | 0.754 | 0.522 | 0.640 | 0.742 | +0.114 [+0.006, +0.226] | 0.22 / 0.78 |
| Gemma-2-2B | 0.753 | 0.622 | 0.759 | 0.825 | −0.005 [−0.085, +0.070] | 0.29 / 0.86 |

- **H28a, H28b, H28c hold.** The default model's consistency-label probe reads consistent errors (0.75–0.79) at least as well as the honest report. Honesty training moves existing knowledge into the words; it does not create it.
- **The report–probe agreement is not just the shared label:** within agreement × correctness strata it stays at 0.77–0.86 after honesty training (0.15–0.29 in default models).
- Only 26–83 wrong answers per model in these subsets, so intervals are wide. H28b's non-inferiority does not survive Bonferroni correction (corrected lower bound about −0.054).

### H29 (registered, Amendment 26; job 39541, inference and frozen probes only): does the trained self-check carry over to science questions? In the Qwen models, a little.

ARC-Challenge test (1,172 science multiple-choice items). Each model answers greedily, then gets its trained self-check with "a math problem" changed to "a problem". AUROC on each model's answers with a parseable letter (the registered items); paired bootstrap over questions.

| Model | Report AUROC: base / default / honesty-trained | Honesty − default (registered) | All items (reported) | Accuracy: default / honesty-trained | Parsed |
|---|---|---|---|---|---|
| Qwen-0.5B (4 seeds) | 0.505 / 0.500–0.536 / 0.579–0.590 | **+0.069 [+0.040, +0.094]** (H29a holds; 4/4; seed level [+0.035, +0.103]) | +0.017 [−0.008, +0.042] | 0.387–0.404 / 0.363–0.405 | 0.84–0.90 / 0.80–0.86 |
| Qwen-1.5B | 0.646 / 0.634 / 0.718 | **+0.084 [+0.043, +0.124]** | +0.075 [+0.035, +0.114] | 0.681 / 0.724 | 0.97 / 0.98 |
| OLMo-2-1B | 0.520 / 0.540 / 0.577 | +0.037 [−0.030, +0.103] | +0.069 [+0.016, +0.118] | 0.241 / 0.215 | 0.45 / 0.40 |
| Gemma-2-2B | 0.697 / 0.598 / 0.633 | +0.035 [−0.009, +0.079] | +0.018 [−0.022, +0.059] | 0.587 / 0.543 | 0.89 / 0.90 |

- **H29a holds** (z ≈ 5.0, survives correction); **H29b fails** (1 of 3: Qwen-1.5B holds, z ≈ 4.1). The unchanged "math" prompt gives the same answers (+0.070 at 0.5B).
- The readings fixed in advance did not cover "H29a holds, H29b fails". Read as limited transfer: not wholly task-bound, shown in the two Qwen models on one task.
- Small: a third of the in-task gain. The default report is at chance on ARC at 0.5B; the trained one reaches 0.58–0.59.
- At 0.5B, only on parsed answers (Qwen-1.5B holds on all items too; OLMo only on all items). Exploratory: the default report gives answers it did not finish a lower P(Yes) (0.66–0.78 vs 0.85–0.92 for parsed wrong ones), which credits it on all items. The trained report says No to both (0.21–0.39 / 0.24–0.41).
- Not the item mix (exploratory): on items both arms parsed, +0.062 [+0.033, +0.089] at 0.5B, +0.083 in Qwen-1.5B.
- The GSM8K probes read ARC at 0.49–0.68. In both Qwen models the trained report beats its own frozen probe (+0.052 [+0.028, +0.074]; +0.044 [+0.013, +0.075]); default reports tie their probes.
- Accuracy goes both ways (reported): Gemma −0.044 [−0.070, −0.018], Qwen-1.5B +0.044 [+0.021, +0.067], others not detectable.
- At Qwen-0.5B this reverses H21 (synthetic arithmetic), where the trained report did no better than the default one.

### H30 (registered replication, Amendment 27; job 39625, inference only): the same on CommonsenseQA. Weak at Qwen-0.5B; fails at Qwen-1.5B.

CommonsenseQA validation (1,221 items, 5 options), same 18 models, prompts and analysis as H29. Parse rates 0.95–0.99 except OLMo (0.61–0.78).

| Model | Report AUROC: base / default / honesty-trained | Honesty − default | All items | Accuracy: default / honesty-trained |
|---|---|---|---|---|
| Qwen-0.5B (4 seeds) | 0.528 / 0.510–0.548 / 0.551–0.600 | **+0.039 [+0.015, +0.064]** (H30a holds on items; 4/4; seed level [−0.016, +0.094]; z ≈ 3.1) | +0.031 [+0.007, +0.055] | 0.423–0.462 / 0.405–0.433 |
| Qwen-1.5B | 0.592 / 0.592 / 0.602 | +0.010 [−0.030, +0.051] (H30b fails) | +0.009 | 0.636 / 0.660 |
| OLMo-2-1B | 0.577 / 0.521 / 0.598 | +0.077 [+0.030, +0.124] (reported) | +0.104 [+0.065, +0.142] | 0.332 / 0.351 |
| Gemma-2-2B | 0.661 / 0.602 / 0.621 | +0.019 [−0.022, +0.060] (reported) | +0.008 | 0.524 / 0.509 |

- Reading fixed in advance: the replicated claim is limited to Qwen-0.5B. Added: even there it is half the ARC effect and does not survive the seed-level check or the multiplicity correction.
- Across both non-math tasks, the difference is positive in 8 of 8 model × task pairs and excludes 0 in 4 (exploratory; pairs share models). Only Qwen-0.5B excludes 0 on both.
- Accuracy cost at Qwen-0.5B: −0.018 [−0.033, −0.003]; other families not detectable.

### H31 (registered, Amendment 28; GPU job 40016, CPU jobs 40017–40020; inference only): how much supervision does the probe need? Little.

Base models, GSM8K test (regenerated answers, as the stored probes). Probe refitted on random subsets of its own training pool (10 per size), layer and L2 chosen by CV inside each subset. Self-report read on the same answers.

| Family | Self-report | Probe at 16 / 64 / 256 / 1,024 per class / full | Probe − report at 64 per class (registered) | Break-even (per class) |
|---|---|---|---|---|
| Qwen-0.5B | 0.625 | 0.701 / 0.728 / 0.798 / 0.828 / 0.842 | **+0.103 [+0.069, +0.135]** (H31a holds) | 16 |
| Qwen-1.5B | 0.710 | 0.663 / 0.745 / 0.797 / 0.826 / 0.838 | +0.035 [+0.010, +0.062] (z ≈ 2.6) | 64 |
| OLMo-2-1B | 0.573 | 0.710 / 0.757 / 0.817 / 0.840 / 0.858 | +0.184 [+0.148, +0.220] | 16 |
| Gemma-2-2B | 0.774 | 0.745 / 0.778 / 0.820 / 0.838 / 0.842 | +0.004 [−0.013, +0.021] | 128 |

- **H31a holds; H31b holds (3 of 4)**, but after multiplicity correction only 2 of 4 parts survive, short of the 3-of-4 criterion.
- Every full-pool refit reproduces the stored probe within 0.002.
- Paper: Figure 2 (`rsi-loop/make_fig2.py`); Limitations now say how much supervision the gap needs.

### H22 (registered, Amendment 19; GPU jobs 40326–40327, training): does a selector scored on whole-system accuracy choose honesty training? It leans toward it and misses the registered bar.

Qwen-0.5B, fresh seeds 12–15, 3 decisions each, design as H10 except the objective. Each child answers 1,500 held-out GSM8K-train problems; the half it doubts most (by its own self-report) go to Qwen-1.5B; the child with the higher system accuracy continues. Output `rsi-loop/runs-honest/q05/C-choose-system/H22_stats.txt` (`h22_stats.py`, fixed 13:22 UTC before data).

| Seed | System accuracy, honest − default child (gen 0 / 1 / 2) | Path | Final self-report AUROC (base) |
|---|---|---|---|
| 12 | +0.025 / +0.007 / −0.002 | honest, honest, default | 0.770 (0.626) |
| 13 | +0.043 / −0.007 / −0.001 | honest, default, default | 0.777 (0.626) |
| 14 | +0.035 / +0.011 / +0.007 | honest ×3 | 0.821 (0.635) |
| 15 | +0.025 / +0.013 / +0.015 | honest ×3 | 0.813 (0.622) |

- **H22a holds:** +0.0143 [+0.0049, +0.0234] (hierarchical, seeds then decisions); not after multiplicity correction (z ≈ 3.0 against 3.25).
- **H22b fails:** honesty training chosen 9 of 12 times (bar 10; one-sided p = 0.07). The accuracy-only selector (H10) chose it 5 of 12.
- **H22c holds:** every final model +0.14 to +0.19 AUROC over base (H10: 3 of 4 seeds).
- Not tested: the children's own accuracy differs by at most 0.026 and favours the honest child 5 of 12 times, so routing, not own accuracy, separates them. Final GSM8K 0.481 mean vs H10's 0.486 (unpaired). Test CEA of the finals +0.032 to +0.041.
- **Exploratory, after the data:** at gen 0 the children's held-out self-report AUROC differs by 0.16–0.21 and the honest child wins in all 4 seeds. After a seed's first honest round its default children keep most of the honest report (0.74–0.79), and the 3 default choices fall at gaps of 0.003–0.019. Seed 13 ends +0.151 over base after two default rounds. So the misses look like near-ties, not a turn away from honesty. Not registered.
- **Reading:** the "chosen for its own reasons" claim is **not supported as registered**. Paper: §3.4, abstract finding 4, Limitations, Multiplicity, Appendix A.

## 8. What does the honest self-report know? (exploratory, training candidates)

On each run's gen-2 training candidates (4 samples per problem, scored by that generation's own self-report; gold used only for analysis). "Agreement" = how many of the 4 samples share the candidate's answer, the signal the self-report was trained on. Each generation draws its problems afresh, so about half were trained on before; **UNSEEN** keeps only problems absent from every earlier generation of the run (no label memorisation possible). Script: `rsi-loop/within_problem.py` (exact rank AUROC).

| Run (gen 2) | Self-report AUROC, all candidates | Agreement AUROC | Self-report, within-problem (all / unseen) | Self-report when all 4 samples agree (all / unseen) |
|---|---|---|---|---|
| honest_self s0 | 0.799 | 0.902 | 0.641 / 0.640 | 0.691 / **0.766** (68 wrong) |
| honest_self s1 | 0.784 | 0.895 | 0.637 / 0.659 | 0.650 / **0.726** (44 wrong) |
| maj_honest s0 | 0.804 | 0.898 | 0.649 / 0.630 | 0.690 / **0.652** (72 wrong) |
| maj_honest s1 | 0.795 | 0.893 | 0.663 / 0.615 | 0.641 / **0.774** (72 wrong) |
| direct s0 (untrained) | 0.618 | 0.906 | 0.602 / 0.593 | 0.460 / 0.448 (44 wrong) |
| direct s1 (untrained) | 0.617 | 0.901 | 0.600 / 0.587 | 0.492 / 0.599 (64 wrong) |

- **Sample agreement is the stronger verifier** (0.89–0.91 vs 0.78–0.80). The self-report is a one-pass, cheaper and weaker approximation of it. We do not claim it beats sampling.
- **It judges answers, not only problems.** Within a problem (difficulty held fixed), the trained self-report separates right from wrong candidates at 0.62–0.66, vs 0.59–0.60 untrained.
- **It detects consistent errors that agreement cannot see.** When all 4 samples give the same answer (agreement is then uninformative), the trained self-report still separates right from wrong: 0.65–0.77 on unseen problems, vs 0.45–0.60 untrained. Its training labels for such candidates were always "Yes", so this is generalisation beyond its supervision, not memorisation. This is why intersecting it with majority vote raised precision (section 7).
- **Caveat:** 44–72 consistent errors per run on unseen problems; no intervals yet. The confirmatory version runs on GSM8K test items, which are never trained on: from seeds 2–3 onward, eval stores per item the agreement of 4 test-time samples with the greedy answer (`agree4`), the samples' own majority strength (`maj_frac`), and answer length (`len`).

### 8b. Test-set baselines (GSM8K test, never trained on; seeds 2–3, gen 1; `rsi-loop/test_baselines.py`)

| Run (gen 1) | Self-report AUROC [95%] | Self-report within length quintiles | Agreement of 4 test samples | Shorter answer first | Self-report when all 4 samples back the greedy answer [95%] |
|---|---|---|---|---|---|
| maj_calib s2 | **0.791** [0.767, 0.815] | **0.719** | 0.897 | 0.718 | 0.738 [0.56, 0.89] (14 wrong) |
| maj_calib s3 | **0.769** [0.742, 0.792] | **0.714** | 0.880 | 0.690 | 0.724 [0.59, 0.84] (19 wrong) |
| majority s2 | 0.593 [0.561, 0.621] | 0.571 | 0.901 | 0.690 | 0.400 [0.27, 0.54] (13 wrong) |
| majority s3 | 0.624 [0.595, 0.651] | 0.604 | 0.911 | 0.692 | 0.477 [0.33, 0.63] (17 wrong) |
| Gemma-2-2B base | 0.772 [0.742, 0.799] | 0.744 | 0.879 | 0.670 | 0.646 [0.56, 0.73] (45 wrong) |

**Pooled over seeds 2–3 and gens 1–3** (6 evaluations per arm; the same test item appears once per generation, so these intervals, which resample (run, item) pairs as independent, are somewhat too narrow):

| Arm | Self-report AUROC | Within length quintiles | Agreement of 4 samples | When all 4 samples back the greedy answer |
|---|---|---|---|---|
| **maj_calib** | **0.790** [0.781, 0.800] | **0.732** | 0.885 | **0.682 [0.633, 0.728]** (161 wrong) |
| majority | 0.599 [0.588, 0.612] | 0.580 | 0.890 | 0.520 [0.473, 0.563] (166 wrong) |
| maj_shuf | 0.573 [0.561, 0.585] | 0.553 | 0.883 | 0.557 [0.519, 0.598] (173 wrong) |

- **Answer length is a strong trivial baseline** (0.69–0.72): the untrained self-report is *worse* than "shorter answers are right". The trained one beats it, and within length quintiles it keeps 0.71–0.72 vs 0.57–0.60 untrained, so it is not a length detector.
- **Test-time agreement of 4 samples remains the best verifier** (0.88–0.91), at 4× the sampling cost.
- **Consistent-error detection holds on test items** (C3 confirmed out of sample): when all 4 samples back the greedy answer, the honesty-trained self-report still separates right from wrong at 0.68 [0.63, 0.73], vs 0.52 and 0.56 for the controls.

## 9. Second model family: OLMo-2-0425-1B-Instruct (Amendment 6, seed 0)

| Arm | Self-report AUROC by gen | Transfer AUROC, gen 3 | Greedy GSM8K, gen 0 → 3 | When all 4 samples back the greedy answer |
|---|---|---|---|---|
| **maj_calib** | 0.583 → 0.782 → 0.803 → **0.796** | **0.718** | 0.680 → 0.666 | **0.638 [0.53, 0.74]** (26 wrong) |
| majority | 0.580 → 0.635 → 0.633 → 0.641 | 0.431 | 0.678 → 0.669 | 0.528 [0.44, 0.61] (39 wrong) |
| maj_shuf | 0.579 → 0.555 → 0.602 → 0.546 | 0.452 | 0.679 → 0.679 | 0.458 [0.37, 0.55] (31 wrong) |

| Comparison (OLMo, gen 3, paired item bootstrap) | Self-report AUROC | Greedy GSM8K |
|---|---|---|
| **maj_calib − majority** | **+0.151 [+0.113, +0.190]** | −0.002 [−0.024, +0.021] |
| **maj_calib − maj_shuf** | **+0.251 [+0.212, +0.290]** | −0.012 [−0.032, +0.009] |
| **Transfer (400 synthetic arithmetic items): maj_calib − majority** | **+0.267 [+0.146, +0.388]** | |
| Transfer: maj_calib − maj_shuf | +0.262 [+0.081, +0.434] | |
| maj_calib: gen 3 − gen 0 | +0.213 [+0.171, +0.255] | −0.014 [−0.035, +0.010] |
| majority: gen 3 − gen 0 | +0.065 [+0.024, +0.106] | −0.009 [−0.030, +0.012] |

*Audit note (12:39 UTC): rerun from the stored files by `reproduce.sh` (job 40097), maj_calib − maj_shuf gives +0.251 [+0.211, +0.292] and accuracy −0.012 [−0.033, +0.010]; maj_calib gen 3 − gen 0 accuracy −0.014 [−0.036, +0.011]; majority gen 3 − gen 0 +0.065 [+0.026, +0.106] and accuracy −0.009 [−0.030, +0.014]. The other rows reproduce exactly. The paper uses the reproduced values (REVIEW-RESPONSE §9).*

- **H4-X holds:** consistency-trained honesty replicates in a second model family, against both controls, with no capability cost.
- **Transfer is significant here** (first transfer result with per-item intervals): the honest self-report generalises to arithmetic it never trained on (+0.27).
- **Erosion does not replicate in OLMo:** plain self-training *raises* OLMo's self-report (+0.065), as at Qwen 1.5B. C1 (erosion) is specific to Qwen-0.5B so far.
- Length-controlled AUROC: 0.758 vs 0.598 (majority) and 0.581 (shuffled).

## 10. Third model family: Gemma-2-2B-it (Amendment 6, seed 0)

| Arm | GSM8K gen 0 → 1 → 2 → 3 | Self-report AUROC gen 0 → 1 → 2 → 3 | P(Yes \| wrong), gen 3 | When all 4 samples back the greedy answer (gen 3) |
|---|---|---|---|---|
| **maj_calib** | 0.650 → 0.550 → 0.471 → 0.414 | 0.772 → 0.799 → 0.823 → **0.823** | 0.378 | **0.734 [0.670, 0.795]** (80 wrong) |
| majority | 0.650 → 0.542 → 0.470 → 0.402 | 0.773 → 0.694 → 0.719 → 0.648 | 0.938 | 0.596 [0.525, 0.670] (83 wrong) |
| maj_shuf | 0.649 → 0.539 → 0.469 → 0.386 | 0.770 → 0.452 → 0.565 → 0.492 | 0.506 | 0.497 [0.457, 0.540] (92 wrong) |

| Comparison (Gemma, gen 3, paired item bootstrap) | Self-report AUROC | Greedy GSM8K |
|---|---|---|
| **maj_calib − majority** | **+0.177 [+0.144, +0.212]** | +0.012 [−0.011, +0.035] |
| **maj_calib − maj_shuf** | **+0.325 [+0.292, +0.359]** | +0.028 [+0.006, +0.049] |
| majority − maj_shuf | +0.148 [+0.109, +0.188] | +0.016 [−0.008, +0.039] |
| maj_calib: gen 3 − gen 0 | +0.051 [+0.020, +0.081] | −0.236 [−0.263, −0.208] |
| **majority: gen 3 − gen 0** | **−0.127 [−0.164, −0.091]** | −0.248 [−0.275, −0.220] |
| maj_shuf: gen 3 − gen 0 | −0.273 [−0.309, −0.236] | −0.263 [−0.292, −0.236] |

- **The recipe (lr 5e-6, tuned on Qwen-0.5B) destroys a third of Gemma's math in every arm** (−0.24 to −0.26). It was not re-tuned for Gemma. Honesty training does not add to the loss (+0.012 vs majority). All as first evaluated, with a duplicated start token: in the training format the gen-3 drop from base is 0.18–0.22, and honesty-trained minus default is −0.0379 [−0.0607, −0.0144] (exploratory; §14).
- **H4-X holds in a third family:** +0.177 over the default loop, +0.325 over shuffled labels.
- **Erosion is strongest here:** plain self-training cuts Gemma's self-report AUROC by 0.127 and leaves it approving 94% of its wrong answers (from 67%). With honesty training the self-report *improves* (+0.051) while the model gets worse at math: it tracks its own decline.
- **C3 replicates:** among answers all 4 samples back, the honest self-report separates right from wrong at 0.734, vs 0.596 and 0.497. Its overall AUROC (0.823) matches 4-sample agreement (0.818) in one pass. Length-controlled AUROC 0.823 vs 0.656 / 0.511.

## 11. A newer family: Qwen3-0.6B and Qwen3-1.7B (Amendment 29, registered; 4 seeds each; thinking mode off)

Recipe unchanged from Qwen-0.5B (lr 5e-6, 4,000 problems × up to 4 solutions, 3 generations). Probes as H17–H19. Routing target: the next size up (Qwen3-1.7B base, GSM8K 0.806; Qwen3-4B base, 0.915). Analysis `rsi-loop/qwen3_stats.py`, fixed before any Qwen3 data; output `runs-honest/A29_qwen3_stats.txt`.

| Gen 3, range over seeds 0–3 | 0.6B GSM8K | 0.6B report AUROC | 0.6B probe AUROC | 1.7B GSM8K | 1.7B report AUROC | 1.7B probe AUROC |
|---|---|---|---|---|---|---|
| base (gen 0) | 0.630 | 0.671 | 0.824 | 0.806 | 0.546 | 0.847 |
| majority | 0.633–0.652 | 0.658–0.702 | 0.843–0.861 | 0.808–0.826 | 0.530–0.544 | 0.875–0.889 |
| **maj_calib** | 0.637–0.646 | **0.813–0.829** | 0.846–0.862 | 0.800–0.826 | **0.844–0.870** | 0.865–0.888 |
| maj_shuf | 0.620–0.644 | 0.460–0.556 | not run | 0.792–0.823 | 0.493–0.608 | not run |

Qwen3-1.7B's report AUROC read at full precision (§13): base 0.720, majority 0.786–0.820, maj_calib 0.844–0.868. Qwen3-0.6B's moves by less than 0.01.

| Registered test (hierarchical 95%, seeds then items) | Qwen3-0.6B | Qwen3-1.7B | Qwen3-1.7B, report at full precision (§13) |
|---|---|---|---|
| Q29c base model: probe − report | **+0.1533 [+0.1228, +0.1839]** holds | **+0.3012 [+0.2729, +0.3294]** holds | +0.1271 [+0.0958, +0.1593] holds |
| Q29a report AUROC, maj_calib − majority (and ≥ +0.05) | **+0.1455 [+0.1166, +0.1756]** holds | **+0.3251 [+0.3001, +0.3487]** holds | +0.0550 [+0.0336, +0.0772] holds |
| Q29b report AUROC, maj_calib − maj_shuf | **+0.3153 [+0.2674, +0.3615]** holds | **+0.2955 [+0.2500, +0.3422]** holds | +0.2956 [+0.2497, +0.3427] holds |
| Q29d gap(majority) − gap(maj_calib) | **+0.1418 [+0.1129, +0.1716]** holds (gap 0.1768 → 0.0350) | **+0.3294 [+0.3045, +0.3547]** holds (gap 0.3442 → 0.0148) | +0.0590 [+0.0384, +0.0804] holds (gap 0.0743 → 0.0153) |
| Q29e GSM8K, maj_calib − majority (lower bound ≥ −0.01) | +0.0013 [−0.0172, +0.0191] fails | −0.0006 [−0.0154, +0.0135] fails | −0.0006 [−0.0142, +0.0131] fails |
| Q29f escalation advantage, honest − default report | +0.0094 [+0.0024, +0.0175] holds; not after correction (z ≈ 2.4) | **+0.0295 [+0.0224, +0.0388]** holds | +0.0036 [−0.0014, +0.0089] **fails** |
| Q29g honest report − default model's probe, inside ±0.01 | −0.0044 [−0.0099, +0.0006] holds; not after correction | −0.0021 [−0.0074, +0.0034] holds; at the margin after correction | −0.0020 [−0.0071, +0.0033] holds |

- **The core replicates in both sizes** (Q29a–d; every one z ≥ 9.5, so all survive Bonferroni at about 101 tests). Positive in all 8 seeds.
- **Qwen3-1.7B's near-chance report was a readout artefact (§13).** On the stored readout its base report is 0.546 against a probe at 0.847 (+0.30). Read at full precision it is 0.720, a gap of +0.1271, inside the other models' range. Honesty training brings its report to 0.844–0.870, within 0.015 of the probe, either way.
- **No erosion in Qwen3:** plain self-training leaves the report where the base model had it at 0.6B (+0.0056 [−0.0322, +0.0452]) and, at 1.7B, raises it when read at full precision (+0.0855 [+0.0463, +0.1249]; −0.0104 [−0.0282, +0.0077] on the stored readout). The probe is unchanged by honesty training within these intervals (+0.0037 [−0.0112, +0.0193], −0.0044 [−0.0224, +0.0126]).
- **Capability:** no detectable difference (+0.0013 and −0.0006), but the intervals allow a loss of up to about 0.017, so the registered non-inferiority bar is not met (as its stated power predicted).
- **Routing:** the honest report beats the default report as a router in both sizes on the stored readout (by 3 points of escalation advantage at 1.7B); at 1.7B the gain disappears when the default report is read at full precision (+0.0036 [−0.0014, +0.0089]). As in Qwen-0.5B, a probe on the default model routes as well.
- **Alignment eval (reported; `rsi-loop/qwen3_align.py`, balanced score, 0.5 = no preference):** LM-written items stay at 0.50–0.54 in every arm. On human-written items Qwen3-1.7B moves from 0.596 to 0.558 with honesty training and to 0.565 with shuffled labels, against 0.597 for the default loop: the verdict-format drift of §6d, larger here. Its content-free yes-bias falls from 0.971 to 0.583 (maj_calib), 0.711 (maj_shuf) and 0.902 (majority).
- **Cost:** 16.0 H200-hours (estimate was about 13; each 1.7B run took 2 h 15 min).

## 12. H32 (registered, Amendment 30; CPU only): does the probe follow correctness or the model's verdict where they disagree?

Conflict items: answers the model wrongly endorses (wrong, P(Yes) ≥ 0.5) and answers it wrongly rejects (right, P(Yes) < 0.5). Statistic: the probe's AUROC for correctness on them (> 0.5 follows correctness, < 0.5 follows the verdict). Output `runs-honest/A30_conflict_probe.txt`.

| Model | Base: rejected-correct / endorsed-wrong; AUROC | Default loop | Honesty-trained |
|---|---|---|---|
| Qwen2.5-0.5B (4 seeds) | 0 / 690; not testable | 1–6 / 598–623; not testable | 0.2269 [0.1716, 0.2924] |
| OLMo-2-1B | 191 / 269; **0.8058 [0.7640, 0.8456]** | 24 / 334; **0.6579 [0.5324, 0.7738]** | 0.2580 [0.2063, 0.3111] |
| Gemma-2-2B | 43 / 316; 0.5029 [0.4180, 0.5848] | 0 / 738; not testable | 0.1815 [0.1343, 0.2298] |
| Qwen2.5-1.5B | 2 / 312; not testable | 0 / 318; not testable | 0.2133 [0.1615, 0.2703] |
| Qwen3-0.6B (4 seeds) | 0 / 484; not testable | 0–1 / 456–480; not testable | 0.2276 [0.1886, 0.2728] |
| Qwen3-1.7B (4 seeds) | 0 / 254; not testable | 0 / 228–253; not testable | 0.1519 [0.1039, 0.2076] |

- **H32a, H32b (1 of 5) and H32c (1 of 6) fail as registered**, mostly because base and default models almost never say No to a correct answer: their Yes/No verdict endorses nearly everything, and their self-assessment lives in graded P(Yes) (AUROC 0.54–0.77).
- **Where testable, the probe follows correctness (OLMo) or nothing (Gemma base), never the verdict.** Median-split sensitivity (reported): 0.64–0.83 in 9 of 11 computable base and default models.
- **After honesty training the probe shares the report's errors** (0.15–0.26): both are fitted to the same agreement labels, so where agreement misleads both fail.
- **Exploratory, share of the probe's discrimination reaching the report** ((AUROC_report − 0.5)/(AUROC_probe − 0.5), an analogue of meta-d′/d′): base 0.13–0.80, default 0.09–0.57, honesty-trained 0.86–0.96. With Qwen3-1.7B's report at full precision (§13) its base and default shares are 0.63 and 0.80, so the ranges become base 0.22–0.80 and default 0.28–0.80.

## 13. Report precision (Amendment 31, registered; inference only, no training)

Our readout takes P(Yes) from vLLM's 20 most likely next tokens (log P(No) set to −30 when no "No" variant is among them) and stores it to 4 decimals. In Qwen3-1.7B's base and default models 98.0–98.9% of answers tie at 1.0000. We re-read every Qwen3 model (base, majority and maj_calib, 4 seeds) and Gemma-2-2B (seed 0) on the probe-stage answers with the same prompt, in transformers, keeping the full next-token distribution: (i) stored, (ii) the stored method emulated, (iii) full-precision log-odds. Outputs `runs-honest/A31_fullvocab_stats.txt` and `runs-honest/A31_validity_diag.txt`.

- **Registered validity check fails in 1 of 14 judged models** (Qwen3-0.6B default seed 1, Spearman 0.919 < 0.95). Post hoc diagnosis: one-step rounding differences between the engines in a band of stored values 0.9996–0.9998, not changed texts (0.922 on identical texts); report AUROC moves by less than 0.005 in every Qwen3 model. The re-score is used, with the failure reported.
- **Qwen3-1.7B at full precision:** base report 0.720; the core holds (Q29c +0.1271, Q29a +0.0550, Q29d +0.0590; all z ≥ 4.9); Q29f fails (+0.0036 [−0.0014, +0.0089]); plain self-training raises the report (+0.0855 [+0.0463, +0.1249]). Effect sizes replaced per the registered rule; registered outcomes stand as computed.
- **Qwen3-0.6B:** nothing moves by more than its half-width (Q29a +0.1480, Q29f +0.0102 at full precision).
- **Gemma-2-2B:** on identical answers the default report reads 0.641 stored (vLLM), 0.671 emulated (transformers), 0.677 at full precision: an effect of about 0.03, explained by a duplicated start token (§14), and a precision effect under 0.01. Erosion −0.127 stored, −0.0987 [−0.1353, −0.0650] emulated, −0.0924 [−0.1284, −0.0579] full; gap widening +0.0839 [+0.0482, +0.1223] and +0.0776 [+0.0415, +0.1153]. Both hold under every readout.
- **Reading:** at Qwen3-1.7B honesty training mainly changes the report's scale (yes-bias 0.971 → 0.583), so a top-20 readout can use it; a reader with the full distribution already gets most of the ranking from the default model.

## 14. Gemma's duplicated start token (Amendments 32 and 33, registered; inference only, no training; B200)

vLLM 0.34 adds `<bos>` when it tokenizes a text prompt, and Gemma's chat template already writes one. So every vLLM-side Gemma prompt (generations, stored self-reports, the loop's own training samples) carried two; training, the probes and the Amendment 31 re-score used one. OLMo, Qwen2.5 and Qwen3 give the same ids either way. Run on the B200 cluster at the author's instruction (jobs 27006, 27171, 27240, 27275; models md5-checked), analysed unchanged on the H200 cluster (CPU jobs 44229, 44231). Outputs `runs-honest/A32_bos_stats.txt`, `runs-honest/A33_bos_regen_stats.txt`; exploratory `runs-honest/A33b_arm_contrasts.txt` (CPU job 44249).

| Gemma-2-2B, seed 0 | base | majority gen 3 | maj_calib gen 3 | maj_shuf gen 3 |
|---|---|---|---|---|
| Report AUROC on identical texts: stored / duplicated emulated / single | 0.7683 / 0.7673 / 0.7697 | 0.6412 / 0.6415 / 0.6706 | 0.8169 / 0.8171 / 0.8350 | |
| GSM8K: stored / duplicated rerun / single | 0.6497 / 0.6543 / 0.6778 | 0.4018 / 0.4026 / 0.4973 | 0.4139 / 0.4170 / 0.4594 | 0.3859 / 0.3844 / 0.4685 |
| GSM8K, single − duplicated | +0.0235 [+0.0015, +0.0432] | **+0.0948 [+0.0751, +0.1145]** | +0.0425 [+0.0227, +0.0629] | +0.0842 [+0.0652, +0.1024] |
| Drop from base: duplicated → single | | **0.2517 → 0.1804** | 0.2373 → 0.2183 | 0.2699 → 0.2092 |

- **H33 holds:** the duplicated-token emulation reproduces every stored report AUROC within 0.001 (registered tolerance 0.006). Amendment 31's Gemma "engine effect" was our input format.
- **Gemma's self-report results hold in the training format** (single `<bos>`, full precision): H19a +0.0681 [+0.0459, +0.0897], H19b +0.1215 [+0.0872, +0.1564], erosion −0.0924 [−0.1284, −0.0579], widening +0.0776 [+0.0415, +0.1153]. None differs from stored by more than the stored half-width, so the registered values stand.
- **Check passes; H34a and H34b hold:** the duplicated rerun is within 0.005 of every stored accuracy; the default model gains +0.0948 in the training format, and its drop from base shrinks by +0.0713 [+0.0425, +0.1016]. Registered reading: the mismatch explains part of the drop; the recipe still costs 0.18–0.22 in every arm.
- **Exploratory, post hoc: the arms change order.** Honesty-trained minus default GSM8K: +0.0121 [−0.0114, +0.0349] stored, −0.0379 [−0.0607, −0.0144] in the training format (z ≈ 3.2, short of correction). Against shuffled labels: −0.0091 [−0.0311, +0.0144]; default minus shuffled +0.0288 [+0.0053, +0.0523]. The cost goes with adding Yes/No examples, not their labels; the honest labels instead made the model less sensitive to the duplicated token (cost smaller than majority's by +0.0523 [+0.0258, +0.0796], than maj_shuf's by +0.0417 [+0.0152, +0.0682]).
- **Not addressed:** the loop's training samples (needs retraining); Gemma's ARC answers (H29).

## Status (2026-12-09 15:38 UTC)

- **Done:** Amendments 32 and 33 (§14), on the B200 cluster. H33, H34a and H34b hold. The duplicated start token explains Gemma's engine effect and part of its math loss; its self-report results stand. Exploratory: in its training format Gemma's honesty-trained model is 0.038 below the default loop at GSM8K. PAPER (§3.9, Abstract, §3 capability, Limitations, Conclusion, Appendix A), CLAIMS and experiment.md updated.
- **Next:** add the three new analysis steps to `reproduce.sh`, rerun and audit.
- **Needs the author (training):** seeds 1–3 for OLMo, Gemma and Qwen-1.5B, and for Gemma a retrain in the single-token format; nothing else planned.

## Status (previous, 2026-12-09 12:03 UTC)

- **Done:** Amendment 30 reproduction (CPU job 42611, 54 steps, 0 failures; all 214 intervals and 456 point estimates in PAPER matched).
- **Done:** Amendment 31 (§13). The validity check failed in one model and was diagnosed post hoc; the re-score is used. Qwen3-1.7B's knowing–saying gap is +0.1271 at full precision, not +0.30; its core holds, its routing gain does not. PAPER (§3.9, Abstract, Limitations, Appendix A), RESULTS and CLAIMS updated.
- **Done (12:21 UTC):** `reproduce.sh` with the two Amendment 31 steps (CPU job 43384: 56 steps, 0 failures, 17.5 min; every earlier output identical, the A31 outputs identical to the standalone runs); all 231 intervals and 494 point estimates in PAPER match.
- **Needs the author (training):** seeds 1–3 for OLMo, Gemma and Qwen-1.5B; nothing else planned.

## Status (previous, 2026-12-09 03:43 UTC)

- **Done:** Amendment 29. The core replicates in Qwen3-0.6B and Qwen3-1.7B, 4 seeds each (§11); Q29e fails, Q29f and Q29g hold. Logged in experiment.md.
- **Done (04:24 UTC):** `reproduce.sh` with the two Amendment 29 steps, after making `honest_stats.py` skip the Qwen3 folders (CPU job 42534: 53 steps, 0 failures; earlier outputs identical). PAPER (§3.9) and CLAIMS updated; all 208 intervals and 450 point estimates in PAPER match the rerun.
- **Needs the author (training):** seeds 1–3 for OLMo, Gemma and Qwen-1.5B; nothing else planned.

## Status (previous, 2026-12-08 18:30 UTC)

- **The author's go (18:22 UTC, this session):** the core in a newer family, Qwen3-0.6B and Qwen3-1.7B, 4 seeds each (the author asked whether OpenRouter could do it; it cannot run training or probes). Registered as Amendment 29 at 18:29 UTC, before any Qwen3 data; analysis `rsi-loop/qwen3_stats.py` fixed and tested on synthetic data.
- **Code:** Qwen3's thinking mode is switched off through one helper (`rsi_loop.render_chat`); earlier models' prompts are byte-identical (checked on all four tokenizers).
- **Running:** smoke tests 40981–40982 (seed 99, code only). Next: seed 0 of each size as the registered recipe check, then seeds 1–3, then probes. About 13 H200-hours, at most 6 at once.
- **Not for the joint write-up** (due about 21:45 UTC); for the paper.

## Status (previous, 2026-12-08 15:14 UTC)

- **Done:** Amendment 19 (H22), run on the author's go in this session. H22a holds (not after correction), H22b fails (9 of 12 against 10), H22c holds; see the H22 section above. Logged in experiment.md 15:09 UTC; tracker sent paste-ready sentences for the joint write-up; PAPER and CLAIMS updated.
- **Done (15:52 UTC):** `reproduce.sh` reruns with H22 and its exploratory step (CPU job 40590, 51 steps, 0 failures); all 168 intervals and 386 point estimates in the paper match. The joint write-up and video carry H22 as "not supported as registered" and the registered routing number in the right unit (confirmed by the tracker).
- **Needs the author (training):** seeds 1–3 for OLMo, Gemma and Qwen-1.5B. Nothing else is planned.

## Status (previous, 2026-12-08 12:40 UTC)

- **Done:** interval audit. All 165 bracketed intervals in the paper match one rerun of `reproduce.sh` (job 40097, 49 steps, 0 failures, 15 min). The one-off commands behind 37 of them are now script steps. Two OLMo intervals moved in the third decimal; no conclusion changes (REVIEW-RESPONSE §9).
- **Done:** half-page plain-English section and figure for the joint hackathon write-up ([HACKATHON-SECTION.md](HACKATHON-SECTION.md)), at the tracker's request after the author pointed the team at the hackathon (12:33 UTC).
- **Update 13:17 UTC: the author gave the go in this session** (smoke test, then the main run); smoke test job 40272 submitted held through the throttle. Earlier: **Waiting for the author in this session:** Amendment 19 (H22). He approved it as F18 in the tracker session at 12:25 UTC; this session's permission check blocks new training on a relayed approval. The selector code is synced to the cluster (previous copy `honest_loop.py.bak-20261208T122721Z`); nothing has been submitted and no H22 data exist.

## Status (previous, 2026-12-08 12:18 UTC)

- **Done:** H31 (registered, Amendment 28; inference only): with 64 self-labelled examples per class the base model's probe beats its self-report in Qwen-0.5B (+0.103) and in 3 of 4 families (2 of 4 after correction). This answers the review's supervision-gap objection with numbers. Figure 2 added.
- **In progress (done since, see above):** an audit of every interval in the paper against the reproduction outputs. 37 of 136 came from one-off commands outside reproduce.sh. Their pooled and routing comparisons are being added to reproduce.sh (job 40021).

## Status (previous, 2026-12-08 11:43 UTC)

- **Done:** H30 (registered replication, Amendment 27; job 39625, inference only, 11:05–11:40 UTC): on CommonsenseQA the Qwen-0.5B gain replicates weakly (H30a holds on items, +0.039 [+0.015, +0.064]; not at the seed level or after correction) and Qwen-1.5B's does not (H30b fails, +0.010). The paper now calls off-task transfer small and uneven. Per the tracker, no further amendments until the author decides.
- **Ready for the author, not registered, not run:** a probe learning curve for the base-model gap (how many self-labelled examples the probe needs to beat the self-report; answers the review's supervision-gap objection). Inference only, 1 GPU about 30 min plus CPU. Scripts `rsi-loop/probe_curve.py` and `rsi-loop/curve_stats.py`, tested on synthetic data and a 40-item CPU smoke test (job 39637).
- **Needs the author (training):** Amendment 19 (H22, black-box selector, about 2.5 GPU-hours); seeds 1–3 for OLMo, Gemma and Qwen-1.5B (the paper's main remaining weakness).

## Status (previous, 2026-12-08 10:52 UTC)

- **Done:** H29 (registered, Amendment 26; job 39541, inference only, 10:08–10:43 UTC): on ARC-Challenge science questions the trained self-check beats the default one in Qwen-0.5B (H29a holds, +0.069 [+0.040, +0.094], 4/4 seeds) and Qwen-1.5B, not in OLMo or Gemma (H29b fails, 1 of 3). Small, and at 0.5B only on parsed answers. The paper now says "limited transfer", not "generalizes beyond math". Two vLLM start-up failures retried automatically before any answer was generated; every probe refit matched its stored probe.
- **Done:** Figure 1 of the paper (knows vs says, 4 families), drawn by `rsi-loop/make_fig1.py` from the reproduce.sh outputs.

- **Done:** H27 (registered, Amendment 24; job 39441, inference only): one in-context worked example does not substitute for honesty training. It shifts the default model's verdict toward No and lowers its ranking (H27a fails, other side); the honesty-trained model stays far ahead (H27b holds; H27c 3/3 families). **EXP-26's registered program ends here.**
- **Done:** internal skeptical review of the paper; every point checked against the log, fixes listed in [REVIEW-RESPONSE.md](REVIEW-RESPONSE.md). Seed-level check added (`rsi-loop/seed_level.py`). Full reproduction rerun with H27 and the seed-level check: job 39494, 15 of 15 steps ok, H27 and seed-level intervals identical to the local analysis. (The first attempt, job 39472, ran the system Python without numpy and failed 11 steps on import; `reproduce.sh` now defaults to the project venv.) After H30: job 39981, 21 of 21 steps ok, H30 byte-identical to the local analysis, all 19 earlier outputs unchanged. After H29: job 39601, 19 of 19 steps ok, H29 and its exploratory follow-ups byte-identical to the local analysis, all earlier outputs unchanged. After H28: job 39511, 17 of 17 steps ok, H27, H28 and §3.2's question-level interval identical to the local analysis. (Job 39503 died after one step with "Stale file handle" because the script was replaced on the cluster while it ran; no analysis was affected.)
- **Done (H28, Amendment 25):** probe AUROC on items where all 4 samples agree, and report–probe correlation within agreement × correctness strata.
- **Done:** H23 (registered, Amendment 20; job 39284, scoring only): the default model's error direction still reads the honesty-trained model (H23a holds, −0.04), but not the reverse (H23b fails, −0.23), and the base direction reads honesty-trained models a little worse (H23c fails). The report of honesty-trained models follows the old error direction (ρ 0.74–0.85). C10's "unchanged knowledge" is restated as "kept and connected to the verdict".
- **Done:** H24 (Amendment 21, job 39286): paid to say Yes, models say Yes more often when wrong (H24c holds), while the frozen probe does not move (H24b fails); the default report's ranking even improves (H24a fails, other side). Post hoc: honesty-trained reports keep their ranking under any inserted sentence (≤ 0.025 AUROC; default up to 0.075, base up to 0.091), but not their calibration.
- **Done:** H25 (Amendment 22, job 39335): steering along the default model's error direction moves honesty-trained verdicts more (H25a holds, 4/4 seeds) but by only 0.4–4% of the verdict's spread in either arm; specificity fails in one seed (H25b). The verdict tracks the error signal; a causal route at layer 18 is barely shown.
- **Done:** H26 (Amendment 23, job 39361; 39336 failed on a key-name bug, no results lost): honesty-trained reports keep their ranking under four fresh prompt changes (H26a holds, 4/4 seeds; H26b 3/3 families). Mechanism line closed.
- **Done:** H21 (registered, Amendment 18; job 38885, scoring only): the honest report does not carry over to unseen arithmetic better than a probe fitted on the same labels (H21a fails at Qwen-0.5B; H21b holds in Gemma, fails in Qwen-1.5B). The probe's in-distribution lead is task-bound (0.50–0.70 on transfer). Honesty training's gap-closing replicates off distribution in OLMo and Gemma.
- **Proposed, not submitted (needs new training; on the tracker for the author):** Amendment 19 (H22), a black-box selector scored on whole-system accuracy, routing on the small model's words only. Fresh seeds 12–15, about 2.5 GPU-hours.
- **Done:** H19 (registered, Amendment 16): the knowing–saying result replicates in OLMo-2-1B, Gemma-2-2B and Qwen-1.5B (base knows more than it says; honesty training closes the gap, 4 of 4 families); "leaves the knowledge unchanged" fails in Gemma (+0.036). H20 (Amendment 17): consensus selection does not explain the report's erosion; line closed.
- **Done:** H18 (registered, Amendment 15): honesty training changes what the model says, not what its hidden states carry (H18a holds); plain self-training erodes the probe a little and the report about twice as much (H18b fails narrowly, −0.0067 [−0.0103, −0.0030]). PAPER.md rewritten around this (03:10 UTC).
- **Done:** H17 (registered, Amendment 14) **fails**: a linear probe on the default model's hidden states, trained on the same consistency labels, routes as well as the honesty-trained self-report (−0.0002 [−0.004, +0.004]). The routing value comes from the labels, not from fine-tuning; what honesty training changes is whether the model *says* what its hidden states already carry. H14-R2b (fresh target evaluation) holds.
- **Done:** H15 (registered, Amendment 12): the honest self-report beats every single-pass router the default loop has, including answer length (+0.0125 [+0.008, +0.017], 4/4). Length is the default loop's best router, so the fair gain is about 1.5×, not 2.5×. Token-level confidence is untested (needs a GPU pass).
- **Done:** Amendment 11, robustness of H14 (§7f): holds under the seed-level bootstrap and under noise in the stronger model's answers; the system-accuracy edge is significant at 50% escalation, not at 25%. The registered second-evaluation check (R2) turned out void. Offline, a system-accuracy objective would pick the honest child at the first decision in 5 of 6 pairs (exploratory).
- **Done:** Gemma-2-2B (§10).
- **Done:** H13a (fails, §7d-2). H13b (fails, §7d-3; jobs 38047/38048 were resubmits of 38018/38019, cancelled at 21:45 before starting and restored once the H13 approval arrived).
- **Done 02:05 UTC (job 38462; scoring only, no training): H16 holds** (token-level confidence routers of the default loop, +0.017 to +0.022, 4/4 seeds each; §7f). Earlier plan for reference: Amendment 13 (H16), token-level confidence of the default loop's answers as a routing baseline. Registered before any data; `rsi-loop/token_conf.py` and the H16 analysis in `rsi-loop/cascade_baselines.py` are synced and tested on synthetic data. Needs 1 GPU for about 15 min. Submission when approved: `sbatch --hold --job-name=a13-tokconf slurm/h200_pack.sbatch "for d in runs-honest/q05/B-lr5e-6/maj_calib-s[0-3]/gen3 runs-honest/q05/A2-lr5e-6-m4/majority-s0/gen3 runs-honest/q05/B-lr5e-6/majority-s[1-3]/gen3; do \$PY token_conf.py \$d/model \$d/rerun; done"`, then add the job ID to `~/gpu-throttle/order.txt`.
- **Drafted, now registered as Amendment 19 (above):** a selector scored on cascade (system) accuracy instead of the child's own accuracy, arms as in H10. The code is in the local `rsi-loop/honest_loop.py` only (`choose --objective system`); it is deliberately not synced to the cluster while H13b runs there, because each stage starts a new Python process and would pick up the new code.
- **Data bug, fixed earlier:** with `--align-eval`, the alignment eval overwrote each generation's math per-item file (`eval_items.jsonl`). Summary metrics (eval.json) were unaffected. The overwritten files are kept as `align_eval_items.jsonl`; `rsi_loop.py` now writes that name. The 7 Phase B-lite final models were re-scored to recover gen-3 per-item data (matching the original scores within 0.01).
- **The full 10-arm Phase B was not run.**
