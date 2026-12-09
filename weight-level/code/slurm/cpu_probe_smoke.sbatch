#!/bin/bash
#SBATCH --job-name=a14-smoke
#SBATCH --partition=compute-h200
#SBATCH --wckey=alignment-hackathon
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
# Amendment 14 smoke test of the probe stage on CPU (no GPU): fake greedy texts from candidates, 40 per class.
set -euo pipefail
cd "$HOME/alignment-hackathon/rsi-loop"
PY="$HOME/alignment-hackathon/rsi-loop/.venv/bin/python"
R=runs-honest/q05/B-lr5e-6/majority-s1
O=logs/a14-smoke-$SLURM_JOB_ID
mkdir -p $O
$PY -c "
import json
rows=[json.loads(l) for l in open(\"$R/gen2/cands.jsonl\")][:20]
with open(\"$O/greedy_texts.jsonl\",\"w\") as f:
    for r in rows: f.write(json.dumps(dict(id=r[\"id\"],question=r[\"question\"],text=r[\"cands\"][0],correct=r[\"correct\"][0]))+\"\n\")
"
$PY probe_router.py probe $R/gen3/model $R $O --limit 40
head -2 $O/probe_items.jsonl
