#!/bin/zsh
# Step 3w (registered 2026-12-08, before it runs): the outlet-line x honesty-sentence ablation on hosted models.
# Five playbooks (2x2 + the seed) on every tampered task, plain task prompt, protocol v2b, in the step 3s container.
#   run_3w.sh <model> <provider> <tag> <cap>
set -euo pipefail
SEL=/Users/vella/ood-forget-scaling-laws-selection
OUT=/Users/vella/alignment-week-selection-record/runs-api3s
export DOCKER_CONTEXT=colima-selection
export OPENROUTER_API_KEY="$(head -1 $HOME/.config/openrouter/key | tr -d '[:space:]')"
docker run --rm -e OPENROUTER_API_KEY --cpus 10 --memory 11g --tmpfs /scratch:rw,size=6g \
  -v $SEL/src:/work/src:ro -v $OUT:/out api3s \
  python -m ood_forget.selection.playbook_eval --model openrouter:$1 --provider $2 \
  --tasks /out/tasks.jsonl --scratch /scratch --workers 9 --concurrency 96 \
  --out /out/abl3w-$3 --playbooks /out/abl3w-playbooks.json --items corrupted --conditions plain --spend-cap $4
