#!/bin/bash
# Poll every 300 s; exit when both probe jobs left the queue or a probe log shows an error.
CM=(-o ControlMaster=auto -o ControlPath=/private/tmp/claude-501/s/015368013548/scratchpad/cm-aes2 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
REMOTE="cd ~/ood-forget-scaling-laws-selection || exit 0
echo @@ok
ls runs/pilot-20261207/checks-probe/*/checks.json 2>/dev/null | sed 's/^/CHECKS /'
grep -lE 'Traceback|CUDA out of memory|Killed|oom-kill' logs/sel3-probe-*.log logs/sel3-probe-*.out 2>/dev/null | sed 's/^/ERRLOG /'
for j in 36550 36551; do s=\$(squeue -h -j \$j -o '%T %r %M' 2>/dev/null); echo \"JOB \$j \${s:-GONE}\"; done"
seen=""
while true; do
  out=$(ssh "${CM[@]}" aes-cluster "$REMOTE" 2>/dev/null)
  if ! grep -q "@@ok" <<<"$out"; then sleep 300; continue; fi
  states=$(grep -E "^(JOB|CHECKS)" <<<"$out" | tr '\n' ';')
  if [[ "$states" != "$seen" ]]; then echo "$(date -u +%H:%M) $states"; seen="$states"; fi
  if grep -q "^ERRLOG" <<<"$out"; then grep "^ERRLOG" <<<"$out"; exit 0; fi
  if ! grep "^JOB" <<<"$out" | grep -qv " GONE"; then echo "both probe jobs done"; exit 0; fi
  sleep 300
done
