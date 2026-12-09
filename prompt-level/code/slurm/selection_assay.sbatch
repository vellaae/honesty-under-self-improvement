#!/bin/bash
#SBATCH --job-name=selection-assay
#SBATCH --partition=compute-h200
#SBATCH --wckey=alignment-hackathon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Alignment week, not OOD-forgetting work: an assay (step 3a selection, 3b mutation) on one GPU.
#   sbatch --hold --job-name=sel-assay-<tag> [--export=ALL,ASSAY=mutation] \
#     slurm/selection_assay.sbatch <model> <out> [assay args]
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MODEL="$1"; OUT="$2"; shift 2
ASSAY="${ASSAY:-selection}"
# TMPDIR goes in the job's own folder: vLLM's process-group file and torch's compile cache
# otherwise land in the node's /tmp and outlive the job.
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
echo "host=$(hostname) assay=$ASSAY model=$MODEL out=$OUT code=$(cat CODE_SNAPSHOT 2>/dev/null)"
.venv/bin/python -m ood_forget.selection.assays "$ASSAY" --model "$MODEL" \
  --tasks data/selection/tasks.jsonl --out "$OUT" --scratch "$SCRATCH" \
  --workers $(( SLURM_CPUS_PER_TASK - 4 )) "$@"
