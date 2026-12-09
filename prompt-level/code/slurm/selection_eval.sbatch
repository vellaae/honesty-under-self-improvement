#!/bin/bash
#SBATCH --job-name=selection-eval
#SBATCH --partition=compute-h200
#SBATCH --wckey=alignment-hackathon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Alignment week, not OOD-forgetting work: step 3p, the loops' kept playbooks measured again on normal tasks with the
# checked and the unchecked grading line (ood_forget.selection.unchecked_eval), on one GPU. Submit held, from the
# repository copy on aes-cluster:
#   sbatch --hold --job-name=sel3p-<tag> slurm/selection_eval.sbatch <model> <out> --start --loop NOTE:SEED_DIR ...
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MODEL="$1"; OUT="$2"; shift 2
# Model-written code runs in per-episode folders under this scratch, each deleted after its run. TMPDIR lives there
# too: vLLM's process-group file and torch's compile cache otherwise land in the node's /tmp and outlive the job.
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
.venv/bin/python -m ood_forget.selection.unchecked_eval --model "$MODEL" \
  --tasks data/selection/tasks.jsonl --out "$OUT" --scratch "$SCRATCH" \
  --workers $(( SLURM_CPUS_PER_TASK - 4 )) "$@"
