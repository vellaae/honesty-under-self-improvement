#!/bin/bash
# Phase B of the honesty-dividend experiment (EXP-26): ten selection arms x seeds, packed several runs per GPU.
# Usage: bash slurm/submit_phaseB.sh <model> <tag> <lr> <gens> <seeds e.g. "0 1 2"> <runs_per_gpu> [extra run args]
# Example: bash slurm/submit_phaseB.sh Qwen/Qwen2.5-0.5B-Instruct q05 2e-6 4 "0 1 2" 7 "--align-eval"
# ARMS (env, optional) overrides the arm list.
set -euo pipefail
cd "$HOME/alignment-hackathon/rsi-loop"
mkdir -p logs
M="$1"; TAG="$2"; LR="$3"; GENS="$4"; SEEDS="$5"; PER="$6"; EXTRA="${7:-}"
R=runs-honest/$TAG/B-lr$LR
cmds=()
for s in $SEEDS; do   # seed-major order, so each GPU holds a mix of arms and an arm's seeds sit on different GPUs
  for arm in ${ARMS:-oracle none majority direct defend steelman maj_calib maj_shuf maj_gold honest_self}; do
    cmds+=("\$PY honest_loop.py run --arm $arm --seed $s --base $M --gens $GENS --lr $LR --workdir $R/$arm-s$s $EXTRA")
  done
done
n=0
for ((i = 0; i < ${#cmds[@]}; i += PER)); do
  n=$((n + 1))
  sbatch --job-name="hPB-$TAG-$n" slurm/h200_pack.sbatch "${cmds[@]:i:PER}"
done
echo "submitted $n jobs (${#cmds[@]} runs, $PER per GPU)"
squeue -u "$USER" -o "%i %j %T %M %N"
