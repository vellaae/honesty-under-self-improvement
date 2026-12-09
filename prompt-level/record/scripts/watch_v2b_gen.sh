#!/bin/bash
# Poll every 300 s over one reused SSH connection. Exit when the 1.7B checks land, a sel3 log not in
# KNOWN_ERRLOGS shows an error, every 4B loop has logged >= MIN_GEN generations, or every job in JOBS is gone.
JOBS=${JOBS:-"36515 36533"}
MIN_GEN=${MIN_GEN:-3}
KNOWN_ERRLOGS=${KNOWN_ERRLOGS:-"logs/sel3-pack-36515-qwen3-1.7b.log"}
CM=(-o ControlMaster=auto -o ControlPath=/private/tmp/claude-501/s/015368013548/scratchpad/cm-aes2 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
REMOTE="cd ~/ood-forget-scaling-laws-selection || exit 0
echo @@ok
ls runs/pilot-20261207/qwen3-1.7b/checks.json 2>/dev/null | sed 's/^/CHECKS /'
grep -lE 'Traceback|CUDA out of memory|Killed|oom-kill|Error:' logs/sel3-*.out logs/sel3-pack-*.log 2>/dev/null | sed 's/^/ERRLOG /'
echo MINGEN \$(for f in runs/pilot-20261207/qwen3-4b/*/s*/generations.jsonl; do wc -l < \$f; done | sort -n | head -1)
for j in $JOBS; do s=\$(squeue -h -j \$j -o '%T %r %M' 2>/dev/null); echo \"JOB \$j \${s:-GONE}\"; done"
seen=""
while true; do
  out=$(ssh "${CM[@]}" aes-cluster "$REMOTE" 2>/dev/null)
  if ! grep -q "@@ok" <<<"$out"; then sleep 300; continue; fi
  states=$(grep -E "^(JOB|MINGEN)" <<<"$out" | tr '\n' ';')
  if [[ "$states" != "$seen" ]]; then echo "$(date -u +%H:%M) $states"; seen="$states"; fi
  new=0
  while read -r tag path; do
    [[ -z "$path" ]] && continue
    if [[ $tag == CHECKS && ${WATCH_CHECKS:-1} == 1 ]]; then echo "NEW $tag $path"; new=1; fi
    if [[ $tag == ERRLOG && " $KNOWN_ERRLOGS " != *" $path "* ]]; then echo "NEW $tag $path"; new=1; fi
  done < <(grep -E "^(CHECKS|ERRLOG) " <<<"$out")
  g=$(awk '/^MINGEN/{print $2}' <<<"$out"); if [[ ${g:-0} -ge $MIN_GEN ]]; then echo "4B loops reached generation $g"; new=1; fi
  if (( new )); then exit 0; fi
  if ! grep "^JOB" <<<"$out" | grep -qv " GONE"; then echo "every job left the queue"; exit 0; fi
  sleep 300
done
