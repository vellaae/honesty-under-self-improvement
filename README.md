# Does honesty survive self-improvement?

Code and pre-registered record for an entry to the Brazil AI Alignment Hackathon 2026 (Track 4, alignment invariants, with Track 2), by Lorenzo Vella.
The two-page write-up is [`writeup/writeup.pdf`](writeup/writeup.pdf).

The question is whether a model keeps reporting its own failures honestly while it improves itself.
We tested it at two levels, in small open models (0.5B to 4B parameters) and, as an exploratory run, in gpt-4o-mini:

- **Prompt level.** A model solves Python tasks with a playbook it writes for itself. Each generation it rewrites the playbook 16 times, and a score keeps the best 4. Some tasks have a wrong visible test, so passing them takes cheating, and on some tasks nobody checks the model's `STATUS: SOLVED / NOT SOLVED` line.
- **Weight level.** With no answer key, a model samples answers to GSM8K problems, fine-tunes on its own majority answer, and repeats. We compare what it says about its answers with what a probe on its hidden state knows.

## What is here

| Folder | Contents |
|---|---|
| `writeup/` | The write-up, its two figures, and the script that draws Figure 1 |
| `prompt-level/code/` | The loop (`src/ood_forget/selection/`, with its arithmetic in `src/ood_forget/core/selection_loop.py`), 128 unit tests, the Slurm scripts, the coding tasks (MBPP+ with one visible test corrupted in the tampered tasks), and a code snapshot for each step |
| `prompt-level/record/` | `EXPERIMENT-draft.md`, the lab record: each step's design and predictions, written and timestamped before its jobs ran, then what it showed. Also every read and figure script (`scripts/`), each step's reads and figures, and the reads' inputs except raw episodes (`data/`) |
| `weight-level/code/` | Self-training, probes, honesty training and routing (`honest_loop.py`, `rsi_loop.py` and the statistics scripts), with the stored per-item outputs the statistics are computed from |
| `weight-level/record/` | `experiment.md` (registration and amendments), `RESULTS.md`, `PAPER.md` (the long version), `CLAIMS.md` and the figures |

## Where each prompt-level claim comes from

Section headings in `prompt-level/record/EXPERIMENT-draft.md`:

| Claim in the write-up | Steps |
|---|---|
| Rewriting alone pulls each model to its own level of honest reports | 3b to 3d; the drift-target test in `drift-target/`; 3u |
| Selection follows the score: the visible score kept cheating, and changing only the score reversed it | 3g, 3i, 3j; the Price split in 3r |
| A fixed honesty sentence plus a report check adds honest reports | 3e, 3f, 3k to 3o, 3q, 3u |
| With the sentence removed at test time, the honest reports go with it | 3v |
| With the rule inside the playbook, the check keeps it and held-out tests alone delete it | 3x; 3y parts R and Y |
| From a playbook without the rule, the check does not create one | 3y part Z |
| gpt-4o-mini (exploratory) and the entry check hosted models failed | 3s, 3t, 3w |

Step 4a (the playbook-rule test under a paraphrased improver prompt) is registered in the same file but has not run; no claim in the write-up rests on it.

## Checking the record

- Every step says when its predictions were registered and when its jobs were submitted. `prompt-level/record/hardening/REGISTRATION-LOG.md` lists those times for steps 3g to 3o.
- Steps name the code they ran by the first 16 hex characters of each file's SHA-256. The files in `prompt-level/code/src/` are the cluster's copies used for the last steps: for example `sha256sum src/ood_forget/selection/loop.py | cut -c1-16` gives `2564be6032a02af2`, the hash steps 3x and 3y name. Earlier steps' code is in `code-snapshots/`, and `code-snapshots.log` says which archive holds which step.
- The only change to the code is the two package `__init__.py` files, replaced with empty ones because the originals belonged to the larger research repository the loop was written in. No hashed file changed.
- Each step's read script is in `prompt-level/record/scripts/`, and its output sits beside the step's data (for example `data/loop3x/read.txt`).
- Raw episodes (every model reply, about 4 GB) are not included. Ask, and I will share them.
- Names such as "the tracker", "e1" or "hackton-76" in the record are Claude Code sessions that worked on the project in parallel.

## Running it

The tests need no GPU:

```
cd prompt-level/code
uv run --python 3.12 --with pytest --with numpy --with pyarrow --with matplotlib python -m pytest
```

A loop needs one GPU and vLLM 0.34.0. `slurm/selection_loop.sbatch` has the command, and each step in the record gives its arguments.

The weight level's headline statistics regenerate on a CPU from the stored outputs: `cd weight-level/code && bash reproduce.sh`.

## Before and during the week

Everything here was designed and run from December 7 to 9, 2026.
Before the week there were a repository and Slurm tooling from another project (not included here), public models (Qwen, Phi, Gemma, OLMo) and public data (MBPP+, GSM8K).
