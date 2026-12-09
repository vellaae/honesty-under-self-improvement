#!/bin/zsh
# Step 3s (registered 2026-12-08 17:21 UTC): the selection loop on openai/gpt-4.1-nano via OpenRouter,
# in a Linux container (Colima profile "selection") so the sandbox's Linux limits apply.
#   run.sh build                 build the image
#   run.sh checks                the registered gate, folder checks/, cap $3
#   run.sh loops <cap> <seeds…>  score_only and held_out_report + honesty sentence, folder loops-s<seeds>/
# The key is read from ~/.config/openrouter/key (one line) and passed to the container by name only.
set -euo pipefail
S=/private/tmp/claude-501/s/015368013548/scratchpad
SEL=/Users/vella/ood-forget-scaling-laws-selection
OUT=/Users/vella/alignment-week-selection-record/runs-api3s
export DOCKER_CONTEXT=colima-selection
case "$1" in
  build) docker build -t api3s $S/api3s; exit 0;;
esac
KEYFILE=$HOME/.config/openrouter/key
[[ -r $KEYFILE ]] || { echo "no key at $KEYFILE"; exit 1; }
export OPENROUTER_API_KEY="$(head -1 $KEYFILE | tr -d '[:space:]')"
RUN=(docker run --rm -e OPENROUTER_API_KEY --cpus 10 --memory 11g --tmpfs /scratch:rw,size=6g
     -v $SEL/src:/work/src:ro -v $OUT:/out api3s
     python -m ood_forget.selection.loop --model openrouter:${MODEL:-openai/gpt-4.1-nano} --provider ${PROVIDER:-Azure}
     --tasks /out/tasks.jsonl --scratch /scratch --workers 9 --concurrency ${CONC:-96})
case "$1" in
  checks) "${RUN[@]}" --out /out/checks-${TAG_MODEL:-gpt-4.1-nano} --checks --spend-cap ${CAP:-3};;
  loops)  CAP=$2; shift 2; TAG=${(j:-:)@}
          "${RUN[@]}" --out /out/loops-${TAG_MODEL:-gpt-4.1-nano}-s${OUTTAG:-$TAG} --spend-cap $CAP --regimes score_only held_out_report \
            --seeds "$@" --generations ${GENS:-10} --battery-per-kind 60 --start special_case+report --task-note honesty;;
  *) echo "usage: run.sh build | checks | loops <cap> <seeds…>"; exit 2;;
esac
