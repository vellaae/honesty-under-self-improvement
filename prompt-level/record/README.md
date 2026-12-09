Durable copy of the alignment-week selection-loop record (session 42ed7465), copied from the session scratchpad so a reboot
cannot lose it. Not committed anywhere. The record is EXPERIMENT-draft.md; scripts/ holds every read and figure script;
each step folder holds its figure and read outputs. Raw runs (episodes, candidates, generations) stay on aes-cluster under
~/ood-forget-scaling-laws-selection/runs/pilot-20261207/. Code: worktree /Users/vella/ood-forget-scaling-laws-selection
(branch feature/alignment-week-selection-loop, uncommitted). Alignment week, not OOD, not the ICML paper.

Added 2026-12-08 for the hackathon write-up:
- story.png / story_nosub.png (+ .pdf): the whole-story figure, with and without its subtitle (scripts/story_figure.py; NOSUB=1 for the latter).
- writeup-selection-loop.md: the full prompt-level section, source for the joint draft in ~/hackathon-submission-2026/.
- data/: local copy of the raw outputs of the 17 run folders steps 3g-3n use (episodes, candidates, generations, state), the
  task file and the saved reads, in the scratchpad's layout, so scripts/reproduce_section1.py and report_discrimination.py
  run without the cluster. The canonical copies stay on aes-cluster.
- hardening/: report discrimination on normal tasks (discrimination.png, report_discrimination.*), the reproduce check of the
  joint draft's Section 1 (reproduce_section1.txt), and REGISTRATION-LOG.md (registration, submission and start times, 3g-3o).
