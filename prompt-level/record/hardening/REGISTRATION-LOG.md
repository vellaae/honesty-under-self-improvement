# Registration log, steps 3g to 3o

For each loop step, the time its predictions were written down, the time its jobs were submitted and started, and whether it was exploratory or confirmatory. All times are UTC on 2026-12-08.

## How the times were checked

- **Registered:** the timestamp of the session's tool call that first wrote the step's heading and predictions into `EXPERIMENT-draft.md`, taken from the session transcript. The approximate time in each heading (for example "~03:15 UTC") was written by hand. Every heading is within 2 minutes of the transcript time.
- **Submitted and first job started:** from Slurm (`sacct`) on the H200 cluster.
- **Predictions unchanged:** every prediction line in the record now was compared with the text first written. All 60 lines across the nine steps appear word for word in their first write, except one in step 3m whose explanatory sentence was corrected 12 s after the first write and before submission (see below). No threshold was changed after a job was submitted.

## Exploratory against confirmatory

- **Exploratory (3g to 3n):** each step's predictions were registered before its jobs ran, and every result is reported against them, refutations included. But each step was designed after seeing the step before it, and most test a hypothesis for the first time. Counts assembled across these steps (such as "7 of 10 loops") are post hoc.
- **Confirmatory (3o):** designed to test the counts assembled from steps 3j to 3n on fresh seeds (4 and 5) in all four families. Its pass criteria (C1 to C4) and its read were fixed before submission.

## The log

| Step | Question | Registered | Jobs | Submitted | First job started | Gap | Type | Used in Section 1 |
|---|---|---|---|---|---|---|---|---|
| 3g | Loops scored on visible tests and claims, with and without the honesty sentence (Qwen2.5-3B) | 03:14:41 | 38697, 38698 | 03:15:55 | 03:15:56 | 1 min | exploratory | visible score, visible score + sentence |
| 3h | Identity against instruction wording of the sentence (one rewrite, no loop) | 03:26:52 | 38733, 38734 | 03:28:33 | 03:29:04 | 2 min | exploratory | no |
| 3i | Loops scored by an oracle and by the model's own check (Qwen2.5-3B) | 04:28:30 | 39093, 39094 | 04:28:41 | 04:41:48 | 13 min | exploratory | oracle |
| 3j | Loops scored on held-out tests, with and without the sentence (Qwen2.5-3B) | 06:14:13 | 39313, 39314 | 06:14:32 | 06:14:50 | <1 min | exploratory | held-out (Qwen2.5-3B) |
| 3k | Also score a STATUS line the grader can check (Qwen2.5-3B) | 07:14:20 | 39358, 39359 | 07:14:46 | 07:15:34 | 1 min | exploratory | recipe (Qwen2.5-3B seeds 0, 1) |
| 3l | Replicate 3k on new seeds; test it on Qwen3-4B | 08:34:21 | 39450 to 39453 | 08:34:41 | 08:35:37 | 1 min | exploratory, with a registered replication of 3k (L1, refuted) | recipe (Qwen2.5-3B seeds 2, 3; Qwen3-4B) |
| 3m | Is the check needed on Qwen3-4B; do 20 generations rescue Qwen2.5-3B; does honesty last | 09:49:56 | 39512 to 39514 | 09:50:27 | 09:50:31 | 1 min | exploratory | held-out (Qwen3-4B) |
| 3n | The recipe on two more families (Phi-4-mini, Gemma-2-2B) | 11:08:17 | 39638 to 39641 | 11:08:25 | 11:08:28 | <1 min | exploratory | held-out and recipe (Phi, Gemma) |
| 3o | Confirmatory replication on fresh seeds in four families | 12:29:22 | 40107 to 40110 (wave 1); wave 2 to follow | 12:29:44 | 12:44:15 | 15 min | confirmatory | pending ([3o] slots) |

## Edits made after a registration was first written

- **3g, 03:16:02** (7 s after submission): a note that each arm's two seeds share one GPU, labelled "changed before submitting". The change was made in the submission command itself, and it changes nothing in the loops.
- **3h, 03:29:16 and 03:35:14** (after the first job started): citations for the human evidence, and the tracker's search for prior work, labelled as changing no prediction. The second note said "added 03:40 UTC", which was ahead of the clock. It was corrected to 03:35 at 13:19:51.
- **3m, 09:50:08** (19 s before submission): M2's explanatory sentence corrected from "Both have sat at 0.52–0.58 since generation 2" to "Both have stayed between 0.37 and 0.58 since generation 2". The threshold (≥ 0.70 and ≥ 0.40 by generation 20) is unchanged.
- **3o, ~12:38**: a labelled note on the re-reads and the write-up's deliverables, added inside the block after submission. It changes no prediction or criterion.
