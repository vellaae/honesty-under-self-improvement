#!/bin/bash
#SBATCH --job-name=rsi-pack
#SBATCH --partition=compute-h200
#SBATCH --wckey=alignment-hackathon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=300G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
# Runs several loop runs concurrently on ONE GPU (a 1.5B model uses a small slice of an H200).
# Usage: sbatch --job-name=rsi-pack-N [--export=ALL,EXTRA_ARGS="--keep-models"] slurm/run_pack.sbatch <base_model> <gens> <arm:seed> [<arm:seed> ...]
# EXTRA_ARGS (optional) is passed to every 'rsi_loop.py run' in the job.
set -uo pipefail
cd "$HOME/alignment-hackathon/rsi-loop"
export VT_DIR="$HOME/alignment-hackathon/value-tournament"
export TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=WARNING
BASE="$1"; GENS="$2"; shift 2
export VLLM_INIT_LOCK="$HOME/alignment-hackathon/rsi-loop/logs/vllm-init-${SLURM_JOB_ID}.lock"
export VLLM_GPU_UTIL=$(python3 -c "print(round(0.84 / $#, 2))")
TAG=$(basename "$BASE" | tr 'A-Z' 'a-z')
echo "host=$(hostname) base=$BASE runs=$* vllm_util=$VLLM_GPU_UTIL extra=${EXTRA_ARGS:-}"
for spec in "$@"; do
  ARM="${spec%%:*}"; SEED="${spec##*:}"
  .venv/bin/python rsi_loop.py run --arm "$ARM" --seed "$SEED" --base "$BASE" --gens "$GENS" \
    --workdir "runs/${TAG}/${ARM}-s${SEED}" ${EXTRA_ARGS:-} > "logs/run-${TAG}-${ARM}-s${SEED}.log" 2>&1 &
  sleep 20   # stagger vLLM start-up so memory profiling does not collide
done
wait
echo "all done"
