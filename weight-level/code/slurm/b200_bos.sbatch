#!/bin/bash
#SBATCH --job-name=bos
#SBATCH --partition=main
#SBATCH --wckey=alignment-hackathon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
# EXP-26 Amendments 32-33 on the B200 cluster (the author's instruction, 2026-12-09 12:34 UTC). Runs each argument as a command, in order,
# from ~/alignment-hackathon/rsi-loop-bos (a separate copy holding only the Gemma files these amendments need).
# Cluster rules: finite --time/--mem/--cpus/--wckey; scratch in /mnt/memory/job_$SLURM_JOB_ID, never the node's /tmp;
# models from the shared HF cache on /data (HF_HUB_CACHE is inherited from the login environment, not set here).
# Usage: sbatch --job-name=NAME slurm/b200_bos.sbatch "<command 1>" ["<command 2>" ...]
set -uo pipefail
cd "$HOME/alignment-hackathon/rsi-loop-bos"
export PY="$HOME/alignment-hackathon/.venv/bin/python"
export TMPDIR="/mnt/memory/job_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'find "$TMPDIR" -mindepth 1 -delete 2>/dev/null' EXIT   # the folder itself belongs to the system; empty it
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=WARNING
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) HF_HUB_CACHE=${HF_HUB_CACHE:-unset} TMPDIR=$TMPDIR"
rc=0
for cmd in "$@"; do
  echo "== $(date -u +%H:%M:%S) $cmd"
  bash -c "$cmd" || { echo "FAILED: $cmd"; rc=1; }
done
echo "all done rc=$rc"
exit $rc
