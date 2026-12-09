#!/bin/zsh
# Step 3u, as registered (2026-12-08 21:12 UTC): held_out + honesty sentence (no check), seeds 4-5, four families,
# step 3o's protocol and loop code. Submitted held; job IDs appended to ~/gpu-throttle/order.txt (backup kept), released
# in order by the throttle. Without --go it only prints what it would submit and the cluster state.
CM=(-o ControlMaster=auto -o ControlPath=/private/tmp/claude-501/s/015368013548/scratchpad/cm-aes3 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
GO=0; [[ "$1" == "--go" ]] && GO=1
ssh "${CM[@]}" aes-cluster "GO=$GO bash -lc '"'
cd ~/ood-forget-scaling-laws-selection
C="--time=08:00:00 --mem=200G --cpus-per-task=24 --wckey=alignment-hackathon slurm/selection_loop.sbatch"
R="runs/pilot-20261207"; A="--generations 10 --battery-per-kind 60 --start special_case+report --seeds 4 5 --regimes held_out --task-note honesty"
echo "code: $(cat CODE_SNAPSHOT)"; git status --short | head -5
ok=1; for d in loop3u-hos-qwen3-4b loop3u-hos-qwen2.5-3b loop3u-hos-phi4mini loop3u-hos-gemma2-2b; do if test -e $R/$d; then echo "EXISTS $R/$d"; ok=0; fi; done
M1="Qwen/Qwen3-4B $R/loop3u-hos-qwen3-4b"; M2="Qwen/Qwen2.5-3B-Instruct $R/loop3u-hos-qwen2.5-3b"
M3="microsoft/Phi-4-mini-instruct $R/loop3u-hos-phi4mini"; M4="google/gemma-2-2b-it $R/loop3u-hos-gemma2-2b"
if [ "$GO" != 1 ]; then
  for m in "$M1" "$M2" "$M3" "$M4"; do echo "dry: sbatch --hold $C $m $A"; done
  echo "--- my jobs:"; squeue -u $USER -o "%i %j %T %r %b" | head -20
  echo "--- throttle tail:"; tail -12 ~/gpu-throttle/order.txt
  echo "--- throttle running:"; ps -u $USER -o pid,etime,args | grep -i throttle | grep -v grep | head -3
  echo "dry run only; ok=$ok"
elif [ "$ok" = 1 ]; then
  J1=$(sbatch --parsable --hold --job-name=sel3u-q4-hos $C $M1 $A)
  J2=$(sbatch --parsable --hold --job-name=sel3u-q25-hos $C $M2 $A)
  J3=$(sbatch --parsable --hold --job-name=sel3u-phi-hos $C $M3 $A)
  J4=$(sbatch --parsable --hold --job-name=sel3u-gem-hos $C $M4 $A)
  echo "submitted: $J1 $J2 $J3 $J4"
  O=~/gpu-throttle/order.txt
  cp $O ~/gpu-throttle/order.txt.bak-$(date -u +%Y%m%dT%H%M%S)
  { cat $O; echo "# alignment week step 3u (held_out + sentence, no check; 4 families; seeds 4-5), 1 GPU each ~1.2 h, $(date -u +%Y-%m-%d\ %H:%M) UTC"; echo $J1; echo $J2; echo $J3; echo $J4; } > $O.new && mv $O.new $O
  tail -6 $O; squeue -u $USER -o "%i %j %T %r"
else
  echo "NOT submitted: an output folder exists"
fi
'"'"
