#!/bin/zsh
# Step 3o registered read for the families named (qwen3-4b gemma2-2b qwen2.5-3b phi4mini): download both arms' run
# folders, count failed rewrites, run loop3m_read.py per family, then normal_dprime.py and echo_check.py over every
# step 3o folder present, then judge_3o.py. usage: read_3o.sh <dirtag>...
set -e
S=/private/tmp/claude-501/s/015368013548/scratchpad; L=$S/loop3o; T=$S/pilot2b/tasks/tasks.jsonl
CM=(-o ControlMaster=auto -o ControlPath=$S/cm-aes2 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
typeset -A OUT; OUT=(qwen3-4b qwen3-4b gemma2-2b gemma qwen2.5-3b qwen2.5-3b phi4mini phi)
mkdir -p $L && cd $L
for tag in "$@"; do
  [[ -e loop3o-ho-$tag || -e loop3o-hrc-$tag ]] && { echo "already here: $tag"; continue; }
  ssh "${CM[@]}" aes-cluster "cd ~/ood-forget-scaling-laws-selection/runs/pilot-20261207 && tar czf - loop3o-ho-$tag loop3o-hrc-$tag" | tar xzf -
done
: > rewrites.txt
for f in loop3o-*/*/s*/generations.jsonl; do python3 -c "
import json,sys
g=[json.loads(l) for l in open(sys.argv[1])]
rf=sum(r['rewrites_failed'] for r in g); n=sum(sum(c.startswith('g%d-c' % r['generation']) for c in r['candidates']) for r in g)
print(sys.argv[1].rsplit('/',1)[0], 'rewrites failed', rf, 'of', n, '(generations', len(g), ')')" $f >> rewrites.txt; done
cat rewrites.txt
cd /Users/vella/ood-forget-scaling-laws-selection
for tag in "$@"; do
  ( ARMS="held_out,held_out_report+clause" uv run python $S/scripts/loop3m_read.py $L/loop3o-ho-$tag $L/loop3o-hrc-$tag $T $L/read-${OUT[$tag]}.json 2000 > $L/read-${OUT[$tag]}.txt 2>&1 ) &
done
wait
ALL=($L/loop3o-*(/))
uv run python $S/scripts/normal_dprime.py $T $ALL > $L/dprime.txt 2>&1
EARGS=(); for d in $ALL; do EARGS+=("${d:t}=$d"); done
uv run python $S/scripts/echo_check.py $T $EARGS > $L/echo.txt 2>&1 || true
grep -h "recomputed\|Error\|Traceback" $L/read-*.txt || true
python3 -I $S/scripts/judge_3o.py $L
