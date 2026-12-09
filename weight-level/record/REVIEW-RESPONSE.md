# Response to the internal skeptical review (2026-12-08, about 08:25 UTC)

A read-only reviewer compared PAPER.md with experiment.md and RESULTS.md and flagged overclaims. Each point was checked against the log, and against a fresh rerun of every registered analysis from the stored per-item files (`rsi-loop/reproduce.sh`, job 39423: 13 analyses, 0 failures, intervals as reported). The previous paper is backed up outside the repo (scratchpad `PAPER.md.bak-0830`). Verdict on each point: **confirmed** (changed as the reviewer said), **partly** (changed, but the reviewer's reading was off somewhere), or **open** (needs an analysis not yet run).

## 1. Capability: confirmed
- Source: RESULTS §7b. 4 seeds −0.002 [−0.033, +0.026] (hierarchical); H9 −0.024 [−0.042, −0.007]. H5's bar was ≥ −0.01.
- Before: "costs no measurable capability"; "no effect within ±0.03"; "no capability cost"; H5 row "Holds".
- After: "no detectable effect … a cost of up to about 3 points is not excluded"; H5 row "Holds at the registered seed; **not met** over 4 seeds".

## 2. Failed superiority tests restated as equivalence: confirmed
| Before | After | Log |
|---|---|---|
| "routes exactly as well" (H17) | "the registered test that the report beats it failed, with the difference within ±0.004" | H17 −0.0002 [−0.0041, +0.0036] |
| "matches the probe off distribution"; "no worse than it on a new one"; "does not lose to them" | "not distinguishable … (seed-level [−0.034, +0.040])"; Gemma better | experiment.md A18 results: H21a, per seed −0.035 … +0.044 |
| "It is not caused by consensus selection … leaves the same gap" | "We found no evidence … one seed, and the intervals allow a moderate effect" | H20a/b fail, intervals up to +0.069 / +0.077 |
| "The decay tracks how hard the loop trains, not what it selects" | "A post hoc reading, from two learning rates and one seed: … may depend more on …" | H20d; H20e point estimates favour the consensus reading |
| "erodes the report faster than the knowledge" | "erodes both … the report falls about twice as much in point estimate; that difference was not tested" | H18b −0.0067 [−0.0103, −0.0030] |

## 3. "Unchanged knowledge": confirmed
| Before | After |
|---|---|
| §4 "while leaving the probe unchanged" | "with the probe's in-task accuracy roughly preserved though its direction shifts" |
| Conclusion "in three of four the probe reads no less than before" | "that probe reads about as well as the default loop's (better in Gemma)" |
| Abstract "barely changes (−0.0008 …; Gemma +0.036)" (mixed units) | routing value and AUROC stated separately, each with its margin, and the Qwen-1.5B correction caveat |

## 4. Incentive claims: partly
Confirmed:
- In Qwen-0.5B, P(Yes | right) rose more (+0.065) than P(Yes | wrong) (+0.036).
- The neutral sentence alone moves the report more than either bonus (AUROC −0.054; P(Yes | wrong) −0.37).
- The honesty-trained probe moved −0.006 [−0.011, −0.000].
- "Protects the ranking" was H24d's claim, and H24d failed.
- "Safe if recalibrated" was never tested.

The reviewer's "only two comparisons" is off. Recomputed from the 9 other-family models (H24 output):
- In 7 of 9, the frozen probe drops about as much under the accuracy bonus as under the Yes bonus (within 0.025).
- In the OLMo and Gemma base models, the Yes bonus lowers it more (−0.080 vs −0.014; −0.028 vs −0.003).

So the old sentence "about as much under the accuracy bonus" was wrong for those two models.

Changes:
- Dropped "misreporting" and "its internal error signal does not move". The text now reads: a prompt-driven shift of the Yes/No threshold with the ranking intact, and in two base models the probed signal moves too.
- Added yes_bonus − acc_bonus for P(Yes | wrong): about +0.08 in default and +0.12 in honesty-trained models, computed as differences of the reported contrasts.
- "Safe" is gone. The ranking claim now cites H26 (wording), not the incentive.

## 5. Statistics description: confirmed
- Before: "hierarchical bootstrap (seeds, then items) where 3 or more seeds exist".
- After: the seed-pooled item bootstrap is the default and ignores seed variance. Hierarchical intervals exist only for H4, H9, H10, H13b and H14-R1. The two known widenings are quoted: H21a [−0.034, +0.040]; H21c [−0.186, +0.005], which includes 0.

Multiplicity paragraph:
- H11b is no longer listed as a survivor (it did not replicate at seeds 0–1: −0.005, −0.023).
- H19c in OLMo is now "on the margin". The −0.0498 vs −0.0506 discrepancy comes from rounding of the logged interval, so it is not claimed either way.
- "The probe is unchanged" is now established after correction in Qwen-0.5B only.
- H25a fails at the seed level (t ≈ 3.1, 3 df).

## 6. Generality: confirmed
- The Abstract now says one seed per other family, 2 generations for Qwen-1.5B, and that Gemma's math falls by about 0.24 in every arm.
- Limitations add: routing did not replicate in OLMo (H14d); the selectors, H23 and H25 are Qwen-0.5B only.
- Added after the review: a registered non-math transfer test (H29, Amendment 26, ARC-Challenge). The trained report beats the default one in both Qwen models, not in OLMo or Gemma (H29b fails); the gain is small. A registered replication on CommonsenseQA (H30, Amendment 27) holds weakly at Qwen-0.5B (items only) and fails at Qwen-1.5B. The paper now says the off-task gain is small and uneven, and Limitations name one training task and three transfer tasks.

## 7. Registration and exploratory labels: confirmed
- **Header.** Before: "registered … before its data existed". After: "before its statistic was computed"; for H20 and H21 related aggregates had been seen (experiment.md, Amendment 17 and 18 "Already seen" lines).
- **Exploratory labels** added to:
  - ρ 0.74–0.85 and ρ 0.88–0.91, plus a by-construction caveat;
  - §3.2 in full. Its intervals were too narrow (the same question repeats across 6 runs). They now resample questions: 0.68 [0.62, 0.75] instead of [0.63, 0.73], still clear of the default loop's 0.52 [0.46, 0.58];
  - the OLMo transfer result, which rests on 31 correct items;
  - §3.5 (fixable vs unfixable).
- **Resampling.** "Resampling gains nothing from either" is now "the honest report is no better than the default report; a probe was not tested there".
- **§3.2 last sentence.** "already in the default model's hidden states" is now "We did not test whether a probe on the default model also separates these consistent errors."
- **Limitations.** "All headline results survive" is now scoped to the superiority results in the Abstract, with the failures named.

## 8. Numbers: confirmed
| Before | After | Log |
|---|---|---|
| "compounds: 0.63 → 0.77 → 0.81 → 0.83" | rises over two generations, then levels off; gen 3 0.795–0.823; seed 1 0.832 → 0.825 | RESULTS §6a, §3.6 table |
| "raises it in Qwen-1.5B (3 of 4 runs)" | "not detectably in Qwen-1.5B (default loop 0.705 → 0.698, one seed)" | RESULTS §6a |
| probes "0.50–0.70" on transfer | 0.49–0.70 | H21 output (Qwen-1.5B default 0.490) |
| "Seventeen amendments" | 24 plus 10b; 19 proposed, not run | experiment.md |
| duplicated, stale header | rewritten | |
| table header "gen 3" with a gen-2 row | "final generation: 3; Qwen-1.5B: 2" | |
| "Qwen-0.5B transfer is weak"; "holds its own" | honest 0.583 < default 0.608 < base 0.717 (seed means); "no worse than the probe and, at Qwen-0.5B, no better than the untrained report" | H21 output |
| OLMo transfer +0.267 [+0.146, +0.388] | +0.267 [+0.155, +0.385] (the reproduced interval) | reproduce.sh, H4 output |

## Reviewer objections A–D
- **A. What the probe measures: wording done, analysis open.**
  - Done: Section 1 and a new Limitations entry give the operational definitions, call the base-model gap partly a supervision gap, and call the ρ after training partly by construction.
  - Done, registered as Amendment 28 (H31) before any data: how much supervision the base-model gap needs. With 64 self-labelled examples per class the probe beats the base report in Qwen-0.5B (+0.103 [+0.069, +0.135]) and in 3 of 4 families (2 of 4 after correction); Gemma needs 128 per class. Limitations now give these numbers instead of "partly a supervision gap".
  - Done, registered as Amendment 25 (H28) before computing, on the runs that stored test-time agreement (Qwen-0.5B seeds 2–3, OLMo, Gemma):
    - **Probe AUROC on the subset where all 4 samples agree:** the default model's probe reaches 0.75–0.79 (H28a, H28c hold), at least as well as the honest report (H28b, +0.068 [−0.006, +0.142]). The sentence §3.2 lost ("already in the default model's hidden states") is back, now tested.
    - **Report–probe correlation within agreement × correctness strata:** 0.77–0.86 in honesty-trained models, 0.15–0.29 in default ones. The agreement is not only the shared label; the paper's by-construction caveat now says so.
- **B. Nulls as positives: done** (items 1–3).
- **C. Seed variance: wording done; seed-level check done.** `rsi-loop/seed_level.py` treats each seed's estimate as one unit (95% t interval, 3 df) for every multi-seed Qwen-0.5B test, from the reproduce.sh outputs.
  - Unchanged: every registered conclusion except three, including H14–H16 (all exclude 0), H18a (inside ±0.01) and H26a ([+0.014, +0.034]).
  - Hold only on items: H23a ([−0.055, −0.028] crosses its −0.05 margin), H24c ([−0.004, +0.076]; 4 of 4 seeds positive) and H25a ([−0.002, +0.045]; 4 of 4).
  - The paper's methods, §3.6, §3.7 and Appendix A now say so.
  - Still open: a full hierarchical bootstrap (seeds, then items) on the per-item files. With 4 seeds it would mostly reproduce this check.
- **D. Incentive vs prompt sensitivity: done** (item 4). The accuracy bonus is now used as the control for the report too.

## 9. Interval audit against the reproduction (2026-12-08, 12:39 UTC)

Every bracketed interval in PAPER.md (165) was matched, at its printed precision, to the outputs of one rerun of `rsi-loop/reproduce.sh` (CPU job 40097, 49 steps, 0 failures). Before the audit, 37 of 136 came from one-off commands outside the script. The audit added those commands to the script unchanged. Sources: pooled and routing comparisons, OLMo and Gemma family rows, the fresh target evaluation (H14-R2b), the §3.2 default, shuffled and Gemma subsets, the H21 hierarchical intervals (`xfer_hier.py`), and the H27 seed-level rows (`seed_level.py`). Each reproduced its original output exactly, except two OLMo-2-1B intervals. Their original one-off output was not kept; the stored per-item files now give:

| Before | After | Source |
|---|---|---|
| OLMo honesty − shuffled labels, report AUROC, +0.251 [+0.212, +0.290] (§3.1 table) | +0.251 [+0.211, +0.292] | P_olmo1b_calib_shuf |
| OLMo default loop, gen 3 − gen 0, +0.065 [+0.024, +0.106] (§3.1, CLAIMS C1) | +0.065 [+0.026, +0.106] | P_olmo1b_majority_gen3_gen0 |

No conclusion changes. Outputs shared with the previous rerun (job 40021) are byte-identical. RESULTS §9 keeps its original log values, with a note pointing here.

Point estimates (same run): all 373 numbers with 3–4 decimals outside brackets occur, at their printed precision, somewhere in that run's outputs. This is a weaker check than for intervals: it matches by value, not by source, so a coincidental match is possible. Two-decimal numbers were not checked this way.
