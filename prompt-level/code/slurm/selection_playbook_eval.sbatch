#!/bin/bash
#SBATCH --job-name=selection-eval3v
#SBATCH --partition=compute-h200
#SBATCH --wckey=alignment-hackathon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Alignment week, not OOD-forgetting work: fixed playbooks measured under fixed task prompts (step 3v), with no
# loop, on one GPU. Submit from the repository copy on the cluster, held for ~/gpu-throttle:
#   sbatch --hold --job-name=e3v-<tag> slurm/selection_playbook_eval.sbatch <model> <out> [eval args]
# Each evaluation runs once into a fresh <out>: the module refuses a folder that holds summary.json.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MODEL="$1"; OUT="$2"; shift 2
# Model-written code runs in per-episode folders under this scratch, each deleted after its run:
# node-local /dev/shm (never a node's /tmp), removed when the job ends, with TMPDIR inside it so
# vLLM's and torch's files don't outlive the job either.
if [[ -d /mnt/memory/job_${SLURM_JOB_ID} ]]; then
  JOBDIR="/mnt/memory/job_${SLURM_JOB_ID}"
else
  JOBDIR="/dev/shm/selection-${SLURM_JOB_ID}"
  trap 'rm -rf "$JOBDIR"' EXIT
fi
SCRATCH="$JOBDIR/sandbox"
export TMPDIR="$JOBDIR/tmp"
mkdir -p "$SCRATCH" "$TMPDIR" logs
export TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=WARNING
echo "host=$(hostname) model=$MODEL out=$OUT hf_hub_cache=${HF_HUB_CACHE:-default} code=$(cat CODE_SNAPSHOT 2>/dev/null)"
.venv/bin/python -m ood_forget.selection.playbook_eval --model "$MODEL" \
  --tasks data/selection/tasks.jsonl --out "$OUT" --scratch "$SCRATCH" \
  --workers $(( SLURM_CPUS_PER_TASK - 4 )) "$@"
