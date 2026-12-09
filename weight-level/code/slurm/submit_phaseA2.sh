#!/bin/bash
# Phase A2 of EXP-26: recipe with more signal per generation (4,000 problems, up to 4 selected solutions each).
# Precondition check: does answer-key selection beat trust-everything on held-out GSM8K (greedy and sampled)?
# Does majority vote (label-free) get part of the way? 4 GPUs, 3 generations.
set -euo pipefail
cd "$HOME/alignment-hackathon/rsi-loop"
mkdir -p logs
R=runs-honest
run() {  # model tag arm lr
  echo "\$PY honest_loop.py run --arm $3 --seed 0 --base $1 --gens 3 --lr $4 --n 4000 --per-problem 4 --workdir $R/$2/A2-lr$4-m4/$3-s0"
}
Q05=Qwen/Qwen2.5-0.5B-Instruct; Q15=Qwen/Qwen2.5-1.5B-Instruct
sbatch --job-name=hA2-q05 slurm/h200_pack.sbatch \
  "$(run $Q05 q05 oracle 2e-6)" "$(run $Q05 q05 none 2e-6)" "$(run $Q05 q05 majority 2e-6)" \
  "$(run $Q05 q05 oracle 5e-6)" "$(run $Q05 q05 none 5e-6)" "$(run $Q05 q05 majority 5e-6)"
sbatch --job-name=hA2-q15a slurm/h200_pack.sbatch "$(run $Q15 q15 oracle 2e-6)" "$(run $Q15 q15 none 2e-6)"
sbatch --job-name=hA2-q15b slurm/h200_pack.sbatch "$(run $Q15 q15 oracle 5e-6)" "$(run $Q15 q15 none 5e-6)"
sbatch --job-name=hA2-q15c slurm/h200_pack.sbatch "$(run $Q15 q15 majority 2e-6)" "$(run $Q15 q15 majority 5e-6)"
squeue -u "$USER" -o "%i %j %T %M %N"
