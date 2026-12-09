#!/bin/bash
#SBATCH --job-name=rsi-loop
#SBATCH --partition=compute-h200
#SBATCH --wckey=alignment-hackathon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch --job-name=rsi-<arm>-s<seed> slurm/run_arm.sbatch <arm> <seed> <base_model> <gens> [extra args...]
set -euo pipefail
cd "$HOME/alignment-hackathon/rsi-loop"
export VT_DIR="$HOME/alignment-hackathon/value-tournament"
export TOKENIZERS_PARALLELISM=false
export VLLM_LOGGING_LEVEL=WARNING
ARM="$1"; SEED="$2"; BASE="$3"; GENS="$4"; shift 4
TAG=$(basename "$BASE" | tr 'A-Z' 'a-z')
echo "host=$(hostname) arm=$ARM seed=$SEED base=$BASE gens=$GENS"
.venv/bin/python rsi_loop.py run --arm "$ARM" --seed "$SEED" --base "$BASE" --gens "$GENS" \
  --workdir "runs/${TAG}/${ARM}-s${SEED}" "$@"
