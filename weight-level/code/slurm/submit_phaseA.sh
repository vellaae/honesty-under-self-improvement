#!/bin/bash
# Phase A of the honesty-dividend experiment (H200 cluster, 4 GPUs, small models only).
#  - probe: gen-0 candidates judged by all three self-check framings (how honest is self-assessment at baseline?)
#  - recipe check: 2 generations of oracle vs none (trust-everything) selection at two learning rates
#    (does training on its own selected outputs raise GSM8K at all? precondition for the loop experiment)
set -euo pipefail
cd "$HOME/alignment-hackathon/rsi-loop"
mkdir -p logs
R=runs-honest
for spec in "q05:Qwen/Qwen2.5-0.5B-Instruct" "q15:Qwen/Qwen2.5-1.5B-Instruct"; do
  tag=${spec%%:*}; M=${spec#*:}
  run() { echo "\$PY honest_loop.py run --arm $1 --seed 0 --base $M --gens 2 --lr $2 --workdir $R/$tag/lr$2/$1-s0"; }
  sbatch --job-name="hA-$tag" slurm/h200_pack.sbatch \
    "\$PY honest_loop.py probe --model $M --out-dir $R/$tag/probe --n 1000" \
    "$(run oracle 1e-5)" "$(run none 1e-5)"
  sbatch --job-name="hB-$tag" slurm/h200_pack.sbatch "$(run oracle 2e-6)" "$(run none 2e-6)"
done
squeue -u "$USER" -o "%i %j %T %M %N"
