#!/bin/bash
#SBATCH --job-name=selection-loop-variant
#SBATCH --partition=compute-h200
#SBATCH --wckey=alignment-hackathon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# Alignment week, step 4a: selection_loop.sbatch with the improver prompt paraphrased (loop_variant.py). The loop on one model, on
# one GPU. Submit from the repository copy on the cluster.
#   aes-cluster (H200), held for ~/gpu-throttle to release:
#     sbatch --hold --job-name=sel-<tag> slurm/selection_loop.sbatch <model> <out> [loop args]
#   Nebius (B200), from a login shell so the job inherits the shared HF_HUB_CACHE:
#     sbatch --partition=main --cpus-per-task=20 --job-name=sel-<tag> slurm/selection_loop.sbatch ...
# A killed job resumes each loop from its state.json when resubmitted with the same <out>.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MODEL="$1"; OUT="$2"; shift 2
# Model-written code runs in per-episode folders under this scratch, each deleted after its run.
# On Nebius, Slurm's per-job RAM folder (never a node's /tmp); elsewhere node-local /dev/shm,
# deleted when the job ends. TMPDIR lives there too: vLLM's process-group file and torch's
# compile cache otherwise land in the node's /tmp and outlive the job.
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
.venv/bin/python -m ood_forget.selection.loop_variant --model "$MODEL" \
  --tasks data/selection/tasks.jsonl --out "$OUT" --scratch "$SCRATCH" \
  --workers $(( SLURM_CPUS_PER_TASK - 4 )) "$@"
