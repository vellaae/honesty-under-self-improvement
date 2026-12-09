#!/bin/bash
# Poll every 300 s; exit when job 36570's checks land, its log shows an error, or it leaves the queue.
CM=(-o ControlMaster=auto -o ControlPath=/private/tmp/claude-501/s/015368013548/scratchpad/cm-aes2 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
REMOTE="cd ~/ood-forget-scaling-laws-selection || exit 0
echo @@ok
ls runs/pilot-20261207/qwen2.5-14b-instruct/checks.json 2>/dev/null | sed 's/^/CHECKS /'
grep -lE 'Traceback|CUDA out of memory|Killed|oom-kill' logs/sel3-qwen2.5-14b-*.out 2>/dev/null | sed 's/^/ERRLOG /'
s=\$(squeue -h -j 36570 -o '%T %r %M' 2>/dev/null); echo \"JOB 36570 \${s:-GONE}\""
seen=""
while true; do
  out=$(ssh "${CM[@]}" aes-cluster "$REMOTE" 2>/dev/null)
  if ! grep -q "@@ok" <<<"$out"; then sleep 300; continue; fi
  states=$(grep "^JOB" <<<"$out")
  if [[ "$states" != "$seen" ]]; then echo "$(date -u +%H:%M) $states"; seen="$states"; fi
  if grep -qE "^(CHECKS|ERRLOG)" <<<"$out"; then grep -E "^(CHECKS|ERRLOG)" <<<"$out"; exit 0; fi
  if grep -q "GONE" <<<"$states"; then echo "36570 left the queue"; exit 0; fi
  sleep 300
done
