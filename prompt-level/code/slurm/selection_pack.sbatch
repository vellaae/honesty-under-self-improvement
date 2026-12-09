#!/bin/bash
#SBATCH --job-name=selection-pack
#SBATCH --partition=compute-h200
#SBATCH --wckey=alignment-hackathon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=48
#SBATCH --mem=240G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# Alignment week, not OOD-forgetting work: several small models' selection loops on ONE GPU, each
# in its own process with an equal share of the GPU's memory and of the job's CPUs.
#   sbatch --hold --job-name=sel-pack slurm/selection_pack.sbatch <out-root> "<loop args>" <model> [<model> ...]
# Each model writes to <out-root>/<model name, lower case>; a resubmission resumes every loop.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
ROOT="$1"; ARGS="$2"; shift 2
N=$#
SHARE=$(python3 -c "print(round(0.85 / $N, 2))")
WORKERS=$(( (SLURM_CPUS_PER_TASK - 4) / N ))
if [[ -d /mnt/memory/job_${SLURM_JOB_ID} ]]; then
  BASE="/mnt/memory/job_${SLURM_JOB_ID}"
else
  BASE="/dev/shm/selection-${SLURM_JOB_ID}"
  trap 'rm -rf "$BASE"' EXIT
fi
# TMPDIR goes in the job's own folder: vLLM's process-group file and torch's compile cache
# otherwise land in the node's /tmp and outlive the job.
export TMPDIR="$BASE/tmp"
mkdir -p "$TMPDIR" logs
export TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=WARNING
echo "host=$(hostname) models=$* share=$SHARE workers=$WORKERS code=$(cat CODE_SNAPSHOT 2>/dev/null)"
for MODEL in "$@"; do
  TAG=$(basename "$MODEL" | tr 'A-Z' 'a-z')
  LOG="logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}-${TAG}.log"
  mkdir -p "$BASE/$TAG"
  # shellcheck disable=SC2086  # ARGS is a list of loop options
  .venv/bin/python -m ood_forget.selection.loop --model "$MODEL" --tasks data/selection/tasks.jsonl \
    --out "$ROOT/$TAG" --scratch "$BASE/$TAG" --workers "$WORKERS" --gpu-memory "$SHARE" $ARGS \
    > "$LOG" 2>&1 &
  PID=$!
  # Start the next model only once this one has served a batch: vLLM's start-up memory profiling
  # counts whatever another process allocates meanwhile as its own (job 36515's 1.7B failed so,
  # after a 30 s stagger). Give up waiting after 20 minutes, or as soon as the process exits.
  for _ in $(seq 240); do
    grep -q "^step 1:" "$LOG" 2>/dev/null && break
    kill -0 "$PID" 2>/dev/null || break
    sleep 5
  done
done
wait
echo "all done"
