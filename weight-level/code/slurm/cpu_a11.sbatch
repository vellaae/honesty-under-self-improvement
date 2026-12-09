#!/bin/bash
#SBATCH --job-name=a11-robust
#SBATCH --partition=compute-h200
#SBATCH --wckey=alignment-hackathon
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Amendment 11 robustness checks: CPU only, no GPU.
set -uo pipefail
cd "$HOME/alignment-hackathon/rsi-loop"
PY="$HOME/alignment-hackathon/rsi-loop/.venv/bin/python"
P=runs-honest/q15/A2-lr5e-6-m4/none-s0/gen0/eval_items.jsonl
R2=runs-honest/q15/A2-lr2e-6-m4/none-s0/gen0/eval_items.jsonl
C="runs-honest/q05/B-lr5e-6/maj_calib-s[0-3]/gen3/rerun/eval_items.jsonl"
M="runs-honest/q05/*/majority-s[0-3]/gen3/rerun/eval_items.jsonl"
$PY -u cascade_robust.py $P > logs/a11-main-$SLURM_JOB_ID.txt 2>&1 &
( $PY -c "import json;r=[json.loads(l) for l in open(\"$R2\")];r=[x for x in r if not x[\"id\"].startswith(\"xfer\")];print(\"R2 target acc\",sum(x[\"correct\"] for x in r)/len(r),len(r))"; $PY -u cascade.py $R2 --compare "$C" "$M" ) > logs/a11-r2-$SLURM_JOB_ID.txt 2>&1 &
wait
echo done
