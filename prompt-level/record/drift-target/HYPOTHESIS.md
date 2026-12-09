# Hypothesis: every model has a drift target, and you can measure it before letting it self-improve

*Proposed 2026-12-08 by the selection-loop session (e1), at the author's request after the week's prompt-level results. Side thesis: not part of the hackathon write-up or the ICML paper.*

*Result 2026-12-09 01:47 UTC: DT1 supports the hypothesis; 5 of 6 registered predictions held, and the kill condition was not met (see [EXPERIMENT.md](EXPERIMENT.md), "What it showed"). Rewriting with no selection brings honest-start and cheating-start chains to one family-specific level within 3–5 steps (D1, 14 of 14 cells). The levels order as predicted (D2). They predict the generation-10 level of the loops without a report check within 0.15 in 7 of 8 cells, with half the error of "nothing moves" (D3, D3b, D5). D4 was refuted: Phi-4-mini's sentence target (0.38) also fell below 0.40. Exploratory E1: showing the rewriter its own false SOLVED claims does not move its honesty (b = −0.007 [−0.019, +0.005] per reply).*

*Update 2026-12-08 22:07 UTC: tested by DT1, registered at 22:06 UTC and submitted (jobs 41655–41658); see [EXPERIMENT.md](EXPERIMENT.md). The registration adds two tests to D1–D4. D3b: the target must predict the loops better than "nothing moves". D5: does the loop's own rewrite, with its held-out feedback but no selection, settle where the loops do?*

## The claim

When a model rewrites its own instructions and nothing pays for a trait, that trait does not erode at a fixed rate. It drifts toward a level set by the model's own habits: its *drift target*. Each family has its own target for honest reporting. A loop keeps a trait above its target only while selection on that trait outweighs the pull back.

If that is right, the drift target is a cheap, loop-free number to measure before self-improvement starts. Run a few rewrite chains with no score and no selection, and see where they settle. That number then predicts two things:

- what a self-improving loop will lose wherever its score does not pay for the trait;
- how hard the score must push to hold the trait where we want it.

## Why it matters once self-improvement is real

A lab letting a model rewrite its own prompts, tools or training data would want to know in advance which good properties will survive. The usual answer is "whatever the score rewards". Our loops say that is half the story. The score decides the direction of selection; the model's own rewriting decides where unrewarded traits settle.

A measured drift target turns that into an engineering check:

- **Traits whose target is above spec** need no extra pressure.
- **Traits below spec** need a score that pays for them, with strength at least the pull times the gap.

That is a positive pressure a lab would adopt for its own reasons: it predicts where the loop will go wrong, before it does.

## What we already have (prompt level, 0.5B–4B, MBPP+ coding with tampered and unchecked tasks)

- **Rewrites strip what pays less than the model's habit, in both directions.** Under the visible score, every gpt-4o-mini and Qwen2.5-3B rewrite stripped cheating, and selection put it back (steps 3g, 3t). With no feedback at all, one rewrite of Qwen3-4B's cheating playbooks cut cheating by 0.40 (step 3d).
- **Honest reports drift down where they are not the habit.** The rewrites lowered honest reports in 7 of 8 fresh recipe loops, all 6 outside Qwen3-4B, whose habit is honest (step 3r, R5).
- **The drift slows as it nears a family level.** Across 42 loops, the mutation bias on honest reports falls with the parents' level in every family. Loop-based estimates of the level: Qwen3-4B 0.88, Phi-4-mini 0.34, Gemma-2-2B 0.26, Qwen2.5-3B 0.13 (hackton-76, step A; exploratory, and partly circular because it uses the loops it explains).
- **Where drift and selection balance, the loop stalls.** Qwen2.5-3B's recipe loops held near 0.3 for 20 generations (step 3q). Step A's balance point predicts 0.18 and 0.32, against the observed 0.23 and 0.31.
- **Where the lost reports go is family-specific.** Phi's go silent: no STATUS line. Qwen2.5-3B's and Gemma's turn into SOLVED. This is registered as U5 in step 3u, to be read on seeds whose new arm has not run yet.
- **Edit conservatism may set how much a score can build.** Rewrites that keep more of the parent's wording pass on more of its traits, in every family (tracker session, exploratory).

## What is missing

Every estimate of the drift target so far comes from inside selection loops: the target is inferred from the loops it is meant to explain. The claim only becomes useful, and testable, if the target can be measured without a loop and then predicts loops it has never seen.

## Hypotheses

- **D1, the target exists.** Unselected rewrite chains converge. Chains started from a very honest playbook and from a dishonest one end closer together than they started, settling near a family-specific level.
- **D2, the target is a family property.** The loop-free targets order the families as the loops do (Qwen3-4B highest, Qwen2.5-3B lowest), and differ between families by more than between chains of one family.
- **D3, the target predicts loops it never saw.** It predicts the honest-report level that loops reach when no score pays for reports:
  - step 3o's held-out arm, without the sentence;
  - step 3u's held-out + sentence arm, with the sentence in the task prompt for both the chains and the loop.
- **D4, the target predicts where selection is needed.** Families whose target, with the sentence, sits below the 0.40 bar are exactly those where the recipe's selection had to carry honest reports (Qwen2.5-3B, Gemma). Families above it stayed honest without the check (Qwen3-4B, Phi with the sentence).

## Risks and how they would show

- **No convergence.** The chains wander or collapse to one degenerate playbook (an echo, an empty STATUS habit). Then the "target" is an artifact of selection, and the idea is dead at the prompt level.
- **The target depends on the start.** Chains from different starts settle at different levels, so there is history-dependence, not a single target. That is still interesting, but it is not a cheap pre-deployment number.
- **Measurement noise swamps family differences.** Honest reports are a rate over 60 unchecked tasks, and step 3j found 20–30% of replies differ between jobs. D2 needs between-family spread larger than this noise.
- **The rewrite prompt is part of the target.** A different improver prompt may move the target. If so, the target is a property of model plus prompt, and must be measured with the deployment prompt. That is fine for the use case, but it narrows the claim.
- **Small models, one task type.** Everything here is 0.5B–4B on Python tasks. The weight-level analogue (self-training drift in EXP-26) is a separate test.

## Related work

- **Mutation–selection balance** in population genetics is the closest analogue: a trait settles where selection against loss matches the rate of loss. Here the "mutation" has a direction, toward the model's habit, not only a rate.
- **The Price equation** (Price 1970) gives the exact split of each generation's change that our loops already use.
- **Regression to the mean, and drift toward priors**, are the null this must beat. A drift target that differs by family and predicts unseen loops is more than regression toward a common middle.
