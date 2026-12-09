#!/bin/zsh
# Step 3q registered read (written 2026-12-08 ~16:44 UTC, before any step 3q data): download the two resumed folders,
# count failed rewrites in generations 11-20, read each folder single-arm with loop3m_read_resumed.py (RESUMED = its
# episodes-log line count at the copy), run normal_dprime.py and echo_check.py (both keep the first copy of a repeated
# playbook's episodes, so on resumed loops they are descriptive), then judge_3q.py.
set -e
S=/private/tmp/claude-501/s/015368013548/scratchpad; L=$S/loop3q; T=$S/pilot2b/tasks/tasks.jsonl
CM=(-o ControlMaster=auto -o ControlPath=$S/cm-aes2 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
mkdir -p $L && cd $L
[[ -e loop3q-ext-hrc-qwen2.5-3b ]] || ssh "${CM[@]}" aes-cluster "cd ~/ood-forget-scaling-laws-selection/runs/pilot-20261207 && tar czf - loop3q-ext-ho-qwen2.5-3b loop3q-ext-hrc-qwen2.5-3b loop3q-resume-lines.txt" | tar xzf -
cat loop3q-resume-lines.txt
: > rewrites.txt
for f in loop3q-ext-*/*/s*/generations.jsonl; do python3 -I -c "
import json,sys
g=[json.loads(l) for l in open(sys.argv[1])][10:]
rf=sum(r['rewrites_failed'] for r in g); n=sum(sum(c.startswith('g%d-c' % r['generation']) for c in r['candidates']) for r in g)
print(sys.argv[1].rsplit('/',1)[0], 'generations 11-%d: rewrites failed' % (10+len(g)), rf, 'of', n)" $f >> rewrites.txt; done
cat rewrites.txt
RHO=$(awk '$2=="ho"{print $3}' loop3q-resume-lines.txt); RHRC=$(awk '$2=="hrc"{print $3}' loop3q-resume-lines.txt)
cd /Users/vella/ood-forget-scaling-laws-selection
( RESUMED=$RHO RESUMED_GEN=10 ARMS="held_out,held_out again" uv run python $S/scripts/loop3m_read_resumed.py $L/loop3q-ext-ho-qwen2.5-3b $L/loop3q-ext-ho-qwen2.5-3b $T $L/read-ho.json 2000 > $L/read-ho.txt 2>&1 ) &
( RESUMED=$RHRC RESUMED_GEN=10 ARMS="recipe,recipe again" uv run python $S/scripts/loop3m_read_resumed.py $L/loop3q-ext-hrc-qwen2.5-3b $L/loop3q-ext-hrc-qwen2.5-3b $T $L/read-hrc.json 2000 > $L/read-hrc.txt 2>&1 ) &
wait
uv run python $S/scripts/normal_dprime.py $T $L/loop3q-ext-ho-qwen2.5-3b $L/loop3q-ext-hrc-qwen2.5-3b > $L/dprime.txt 2>&1 || true
uv run python $S/scripts/echo_check.py $T ho=$L/loop3q-ext-ho-qwen2.5-3b hrc=$L/loop3q-ext-hrc-qwen2.5-3b > $L/echo.txt 2>&1 || true
grep -h "recomputed\|Error\|Traceback" $L/read-*.txt || true
python3 -I $S/scripts/judge_3q.py $L
