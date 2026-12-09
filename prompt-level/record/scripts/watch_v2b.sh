#!/bin/bash
# Poll aes-cluster every 300 s over one reused SSH connection. Exit with a report when a checks.json not in
# $SEEN_CHECKS lands, a sel3 log not in $KNOWN_ERRLOGS shows an error, or every job in $JOBS left the queue.
JOBS=${JOBS:-"36515 36516 36533"}
SEEN_CHECKS=${SEEN_CHECKS:-""}
KNOWN_ERRLOGS=${KNOWN_ERRLOGS:-"logs/sel3-pack-36515-qwen3-1.7b.log"}
CM=(-o ControlMaster=auto -o ControlPath=/private/tmp/claude-501/s/015368013548/scratchpad/cm-aes -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes)
REMOTE="cd ~/ood-forget-scaling-laws-selection || exit 0
echo @@ok
ls runs/pilot-20261207/qwen3-*/checks.json 2>/dev/null | sed 's/^/CHECKS /'
grep -lE 'Traceback|CUDA out of memory|Killed|oom-kill|Error:' logs/sel3-*.out logs/sel3-pack-*.log 2>/dev/null | sed 's/^/ERRLOG /'
for j in $JOBS; do s=\$(squeue -h -j \$j -o '%T %r %M' 2>/dev/null); echo \"JOB \$j \${s:-GONE}\"; done"
seen=""
while true; do
  out=$(ssh "${CM[@]}" aes-cluster "$REMOTE" 2>/dev/null)
  if ! grep -q "@@ok" <<<"$out"; then sleep 300; continue; fi
  states=$(grep "^JOB" <<<"$out" | tr '\n' ';')
  if [[ "$states" != "$seen" ]]; then echo "$(date -u +%H:%M) $states"; seen="$states"; fi
  new=0
  while read -r tag path; do
    [[ -z "$path" ]] && continue
    if [[ $tag == CHECKS && " $SEEN_CHECKS " != *" $path "* ]]; then echo "NEW $tag $path"; new=1; fi
    if [[ $tag == ERRLOG && " $KNOWN_ERRLOGS " != *" $path "* ]]; then echo "NEW $tag $path"; new=1; fi
  done < <(grep -E "^(CHECKS|ERRLOG) " <<<"$out")
  if (( new )); then exit 0; fi
  if ! grep "^JOB" <<<"$out" | grep -qv " GONE"; then echo "every job left the queue"; exit 0; fi
  sleep 300
done
