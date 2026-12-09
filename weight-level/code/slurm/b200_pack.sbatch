#!/bin/bash
#SBATCH --job-name=hon-pack
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# B200 cluster: run several commands concurrently on ONE GPU (small models use a slice of a B200).
# Usage: sbatch --job-name=NAME slurm/b200_pack.sbatch "<command 1>" ["<command 2>" ...]
# Each command runs from the rsi-loop directory with the shared venv's python as $PY.
set -uo pipefail
cd "$HOME/alignment-hackathon/rsi-loop"
export PY="$HOME/alignment-hackathon/.venv/bin/python"
export VT_DIR="$HOME/alignment-hackathon/value-tournament"
export HF_HUB_CACHE=/data/cache/huggingface/hub HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=WARNING
export VLLM_INIT_LOCK="$HOME/alignment-hackathon/rsi-loop/logs/vllm-init-${SLURM_JOB_ID}.lock"
# vLLM engines share VLLM_TOTAL of the GPU; the rest is for at most TRAIN_SLOTS concurrent training processes
export VLLM_GPU_UTIL=$(python3 -c "print(round(${VLLM_TOTAL:-0.6} / $#, 3))")
export TRAIN_LOCK="$HOME/alignment-hackathon/rsi-loop/logs/train-${SLURM_JOB_ID}.lock" TRAIN_SLOTS=${TRAIN_SLOTS:-2}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "host=$(hostname) n_cmds=$# vllm_util=$VLLM_GPU_UTIL"
i=0
for cmd in "$@"; do
  i=$((i + 1))
  echo "[$i] $cmd"
  bash -c "$cmd" > "logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}-${i}.log" 2>&1 &
  sleep 20   # stagger vLLM start-up so memory profiling does not collide
done
wait
echo "all done"
