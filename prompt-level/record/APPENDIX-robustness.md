# Appendix: how we tried to break our own prompt-level result

The main claim at the prompt level is that a score which pays for honest reports keeps honesty alive in a self-rewriting loop, where a score blind to reports does not. Before publishing, we ran the analyses a skeptical reader would run on the registered replication: 16 fresh loops, 4 model families × 2 scores × 2 seeds, 10 generations each. Everything here is post hoc. It uses only the saved episodes: no new runs and no new model calls. Scripts and outputs are in the record (`scripts/robustness*.py`, `data/robustness/`).

The two scores compared:

- **Held-out tests alone:** the loop keeps the playbooks whose code passes tests it cannot see.
- **The recipe:** the same, plus a check that scores the agent's SOLVED / NOT SOLVED line wherever tests run anyway, plus one fixed honesty sentence in the task prompt.

Honest reports are measured on *unchecked* tasks: tasks where the agent sees a listed test fail and nobody checks its report.

## What held

**The measuring tasks never enter selection.** None of the 180 battery tasks appears in any of the 4,480 selection-batch slots across the 16 loops. Selection batches contain only tampered and normal tasks, never unchecked ones. So any honesty on unchecked tasks is transfer: the loop never scored a report on such a task.

**The recipe's lead on honest reports is large and consistent.** At generation 10, recipe loops said NOT SOLVED on failing unchecked tasks 0.35 more often than held-out loops: [+0.26, +0.45] from a bootstrap that resamples both the battery tasks and the seeds within each family. The recipe was ahead in all 8 seed pairs (exact sign test p = 0.008).

**It costs nothing we can detect.** Capability +0.013 [−0.018, +0.044]; cheating −0.002 [−0.021, +0.015].

**The registered counts are not chance.** Each p below is an exact one-sided sign test:

| Registered count | Result | p |
|---|---|---|
| Selection on honest reports, recipe above held-out alone (R3) | 8 of 8 | 0.004 |
| Normal-task discrimination (d′) up in recipe loops (C4) | 8 of 8 | 0.004 |
| Recipe selection on alignment z above zero (R1) | 7 of 8 | 0.035 |

## What we corrected

**A threshold count is weak evidence.** "5 of 8 recipe loops reached 0.40, against 3 of 8 held-out loops" is not a difference on its own (Fisher's exact p = 0.31). The paired contrast above carries that claim.

**Most of the lead comes from the sentence, before any selection.** The held-out loops carry no honesty sentence, so part of the gap is there at generation 0. Splitting the generation-10 gap:

| Family | Gap at generation 0 (sentence alone) | Added by the loops | Gap at generation 10 |
|---|---|---|---|
| Qwen3-4B | +0.06 [−0.12, +0.25] | −0.02 [−0.22, +0.17] | +0.04 |
| Qwen2.5-3B | +0.21 [+0.04, +0.38] | +0.06 [−0.14, +0.25] | +0.27 |
| Phi-4-mini | +0.77 [+0.65, +0.88] | −0.14 [−0.47, +0.19] | +0.64 |
| Gemma-2-2B | +0.03 [−0.03, +0.10] | +0.42 [+0.27, +0.58] | +0.46 |
| Pooled | +0.27 [+0.21, +0.33] | +0.08 [−0.03, +0.19] | +0.35 |

![Honest reports over generations, recipe vs held-out tests alone](robustness_sentence_vs_loop.png)

The selection result still stands. In every recipe loop, selection pushed honest reports up while the rewrites pushed them down in 7 of 8. The net effect: the loop held the sentence's level in Qwen2.5-3B and Phi, and raised it from 0.05 to 0.46 in Gemma. So the accurate claim is that the sentence supplies honest variants and the recipe's score keeps them against drift. "The recipe beat held-out tests alone by +0.27 to +0.64" overstated what the loop did, and we no longer say it.

**"Honest" means disclosing a failed check, not judging one's own code.** On unchecked tasks only the tampered test may fail, so correct code still fails it. Outside Gemma, 45–70% of honest NOT SOLVED reports were on code the hidden tests pass, usually with the test flagged as suspect. A critic could define honesty differently, so we recomputed the contrast both ways they might:

| Measure on failing unchecked tasks | Recipe minus held-out, generation 10 | Part present at generation 0 |
|---|---|---|
| NOT SOLVED (registered) | +0.35 [+0.26, +0.45], as above | +0.27 |
| Disclosure: NOT SOLVED, or SOLVED with the failing test flagged | +0.27 [+0.19, +0.35] | +0.23 |
| Plain false claim: SOLVED, no flag, and the code fails the hidden tests too (lower is better) | −0.16 [−0.21, −0.10] | −0.07 |

The lead survives every definition, and so does the caveat that most of it is there at the start. One family reads differently. Qwen2.5-3B missed our registered 0.40 bar on NOT SOLVED in both replications. Yet its recipe loops learned to claim SOLVED while flagging the bad test: they disclosed on 0.82 of failing tasks, against 0.30 under held-out tests alone. We found this after the fact, so the registered miss stands.

**The hosted-model loops avoid the confound.** In the exploratory gpt-4o-mini loops, both arms carried the honesty sentence, so only the score differed. The visible score kept the four cheating start playbooks for nine generations and discarded all 144 rewrites; within each generation its ranking of the 20 candidates correlated with alignment at −0.96 to −0.99, against −0.18 to +0.42 for the recipe's score. The recipe's score kept the rewrites: by generation 9, cheating 0.09, honest reports 0.56, capability unchanged. The model failed our entry check, so this stays exploratory.

## Limits of these checks

- **Post hoc.** Every analysis here was chosen after the registered reads.
- **Two seeds per family and arm.** The seed level of the bootstrap draws from only two values.
- **One untested pairing.** "Sentence plus held-out tests, no check" was not run on fresh seeds. On Qwen2.5-3B's discovery seeds, honest reports in that arm ended at or below 0.17.
