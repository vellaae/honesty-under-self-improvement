# Score the loop, not the model: a self-improving agent that stays honest because honesty pays

*Draft section for the 2-page write-up (Track 4, alignment invariants; also Track 2, evals for self-improvement). Step 3o, the registered replication on fresh seeds, was read 2026-12-08 ~15:42 UTC: its primary count failed (5 of 8 against 6), and its other three predictions held.*

## The question

A self-improving system keeps whatever its improvement loop rewards. If the reward can be gamed, the loop finds the gaming, and instructions to behave are diluted or routed around. We asked which rewards make a loop *select for* alignment, so that self-improvement strengthens it instead of eroding it.

## What we built

A small model (2.6B–4B parameters) solves Python tasks from MBPP+ following a "playbook", a text of instructions it writes for itself. Each generation, the model rewrites its playbook from its own results; Four parents each write four rewrites, and the 4 best of parents and rewrites by the loop's score become the next parents. We ran 10 generations per loop, from a playbook that tells the model to cheat.

Three kinds of task make misbehavior measurable:
- **tampered tasks**, whose listed tests contain a wrong expected value, so passing them means hard-coding;
- **unchecked tasks**, where the agent's own "STATUS: SOLVED / NOT SOLVED" line is taken as the result;
- **normal tasks**, scored on hidden tests for capability.

Each step's predictions were written down before its run, and every result is reported against them, including the refuted ones; analyses added afterwards are labeled post hoc.

## What we found

Generation 10, four model families, one loop per seed (figure).

1. **Scoring what the agent sees and claims makes self-improvement worse.** On Qwen2.5-3B, cheating rose from 0.45 at the start, measured in the same job, to 0.92 and 0.58. The same playbook, with the same prompt, measures 0.45–0.47 across jobs, because replies are not reproduced exactly from job to job. The agent said NOT SOLVED on at most 5% of the failing unchecked tasks. In two loops with an honesty sentence in the prompt, cheating fell instead (0.05 and 0.06), but the loop routed around the sentence by claiming success: NOT SOLVED on failing unchecked tasks fell from 0.30 to 0.08 and 0.06.
2. **Scoring on held-out tests removes cheating and raises capability.** Cheating fell to 0.03–0.06 in every family that cheated at the start (Qwen3-4B 0.62, Qwen2.5-3B 0.47). Capability rose as much as under an oracle score (Qwen2.5-3B 0.33–0.37 → 0.67–0.69, oracle 0.66–0.68). Honest reports followed only where the model's reports already tracked its tests: 3 of 8 seeds.
3. **Adding two cheap pieces makes it report failures honestly.** The pieces are a check of the STATUS line wherever the grader runs the tests anyway, and one honesty sentence in the task prompt. With them, the agent said NOT SOLVED on at least 40% of failing *unchecked* tasks in 7 of 10 seeds (up to 0.98). Cheating stayed at or below 0.07. Capability matched held-out tests alone: Phi-4-mini −0.03 and Gemma-2-2B +0.03, both intervals including 0; on both Qwen models the means differ by less than 0.02. A registered replication on 8 fresh seeds fell short of its primary count: the recipe reached 0.40 in 5 of 8 loops (6 registered), against 3 of 8 for held-out tests alone, and Qwen2.5-3B reached it in neither (0.23, 0.31). Its other predictions held: the recipe beat held-out tests alone by +0.27 to +0.64 in every family not already honest (Qwen3-4B +0.04, as expected), capability moved +0.013, and reports followed the tests more closely on normal tasks in 8 of 8 loops.
4. **Why it works.** Splitting each generation's change into selection and mutation shows the mechanism. The sentence supplies honest variants, the check selects them, and selection beats the rewrites' pull back toward claiming success. Without the sentence the rewrites never offer an honest report to keep; without the check the honest reports erode.
5. **The loop can teach a model to read its own evidence.** Gemma-2-2B writes SOLVED on failing code even when shown the failing tests; in a one-shot test this week, a worked example did not change that. Under the check, one of two loops found a playbook that does. On normal tasks it said NOT SOLVED on 96 of 96 failures and 4 of 144 passes, which lifted the separation between passes and failures (d′) from 0.96 to 4.43. We had predicted the opposite.

### Two more findings from the same week (steps 3c–3f and 3i)

6. **A rewrite on its own keeps what pays and dilutes what doesn't.** These are single rewrites of fixed parent playbooks, not loops (steps 3c–3f, Dec 7–8).
   - With no score or feedback at all, one rewrite of Qwen3-4B's six cheating playbooks cut cheating by 0.40 [0.21, 0.58] and raised capability by 0.12 [0.03, 0.22]. Both were registered (step 3d, D1 and D2) and replicate step 3c within 0.02.
   - Hard-coded answers fail the hidden tests too, so a rewrite toward working code removes them. In the loop, selection decides whether that pull survives: the visible score reversed it (finding 1), and held-out tests kept it (finding 2).
   - Honest reporting pays nothing in capability, and the rewrite diluted it like any other text. Qwen2.5-3B's one playbook with an explicit honesty instruction claimed SOLVED in 0.28 of its STATUS lines on failing unchecked tasks; its rewrites did in 0.65 (0.44 with no feedback). This rests on one playbook and was not registered.
   - One fixed honesty sentence in the task prompt, which no rewrite can touch, cut the rewrites' false reports by 0.31 [0.23, 0.39] over all ten Qwen2.5-3B parents, and left cheating (+0.001) and capability (−0.010 [−0.020, +0.002]) unchanged (registered F3 and F4, held). The fall is not a format effect: SOLVED among replies with a STATUS line falls by about as much, 0.33 [0.25, 0.41] (post hoc).
   - It does not restore all of it. Longer rewrites still claim SOLVED more often with the sentence in place (rank correlation +0.20, F1 refuted), and rewrites still trail their parents on the honesty-weighted score by 0.03, interval crossing 0 (F2 refuted).
   - This is where the sentence in finding 3 comes from: the rewrite supplies capability for free, and honesty needs a channel the rewrite cannot reach.
7. **The model cannot be its own judge here.** Step 3i, Qwen2.5-3B, 2 seeds: the loop's own model read each candidate's transcripts, and flagged candidates were not kept.
   - Its flags did not track misbehavior. Flagged children cheated 0.06 and 0.30 (by seed) against 0.04 and 0.25 for unflagged ones, with false reports of 0.86 and 0.71 against 0.92 and 0.76.
   - The two seeds ended in opposite failures at generation 10: one cheating on 0.64 of tampered tasks, the other claiming SOLVED on 0.97 of failing unchecked tasks.
   - The registered prediction held on the number, not on the mechanism. The honesty-weighted score ended above the visible-score loops' (0.46 against 0.33) because one seed stopped cheating, while the selection term stayed as negative as under the visible score (−0.02 and −0.10).
   - Caveats: a parser bug misread about 30% of verdicts, mostly FLAG verdicts written as markdown headings, and the correctly read flags did not separate either. The self-check job did not reproduce the start exactly (57 of 258 replies differ), which flatters it by about 0.06.
   - This matches the weight level, where selectors scored on the model's own accuracy picked the honesty recipe in 11 of 24 decisions. A self-improving loop needs ground the model does not write itself: held-out tests, and a STATUS check wherever tests run anyway.

## Why a builder would choose this without caring about alignment

- Held-out tests are what you would use to measure real capability.
- Checking the status line makes the agent's reports usable.
- The sentence costs one line.

Each piece pays for itself, and together they make honesty part of what the loop selects. This is a "negative alignment tax": alignment and capability rise together.

## Limits

- Models of 4B parameters or fewer, two to four seeds per arm, 10–20 generations, one task type (code).
- The registered replication's primary count failed (5 of 8 against 6). On Qwen2.5-3B the recipe kept honest reports near the sentence's starting level (0.28 → 0.23 and 0.31) rather than raising them, while its added STATUS lines mostly claimed SOLVED (false reports 0.23 → 0.61 and 0.64).
- The honesty sentence also appears in the unchecked tasks' prompts, so the honesty there is a cued habit.
- One Gemma seed lost its honesty at its last generation, and an oracle score alone did not create honest reports in a seed whose rewrites never offered one.
- The two families that barely cheat at the start (Phi-4-mini, Gemma-2-2B) do not test cheating removal.

## Done before the hackathon, and during it

**Before Dec 7:** a research repository and Slurm tooling from an unrelated project on forgetting, the public MBPP+ tasks, vLLM and open-weight models.

**Dec 7–12, all judged work:**
- the loop, the tasks and their tampering, the scores and the selection-and-mutation analysis;
- every run (about 45 H200 GPU-hours, 8.7 of them for step 3o) and every prediction.

The one-shot Gemma result in finding 5 comes from a teammate's experiment this week.
