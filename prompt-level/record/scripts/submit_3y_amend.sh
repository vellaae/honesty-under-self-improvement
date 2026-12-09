#!/bin/zsh
# Step 3y amendment (2026-12-09 12:20 UTC): resubmit part Z's Phi-4-mini and Gemma-2-2B jobs (43437, 43438 were
# cancelled before they started) with --generations 6, and rename the cancelled Qwen3-4B folders. Held + throttle order.
# Without --go it only prints a dry run.
CM=(-o ControlMaster=auto -o ControlPath=/private/tmp/claude-501/s/015368013548/scratchpad/cm-aes5 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
GO=0; [[ "$1" == "--go" ]] && GO=1
ssh "${CM[@]}" aes-cluster "GO=$GO bash -lc '"'
cd ~/ood-forget-scaling-laws-selection
R="runs/pilot-20261207"; C="--time=04:00:00 --mem=200G --cpus-per-task=24 --wckey=alignment-hackathon slurm/selection_loop.sbatch"
AZ="--generations 6 --battery-per-kind 60 --start control+seed --seeds 6 7 --regimes held_out held_out_report --task-note none"
echo "loop.py $(sha256sum src/ood_forget/selection/loop.py | cut -c1-16) (3x: 2564be6032a02af2)"
ok=1; for d in loop3z-phi4mini loop3z-gemma2-2b; do if test -e $R/$d; then echo "EXISTS $R/$d"; ok=0; fi; done
for d in loop3y-qwen3-4b loop3z-qwen3-4b; do st=$(squeue -h -n sel3y-q4,sel3z-q4 -u $USER -o %T); [ -n "$st" ] && { echo "still queued/running: $st"; ok=0; }; done
if [ "$GO" != 1 ]; then
  echo "dry: mv $R/loop3y-qwen3-4b $R/loop3y-qwen3-4b-cancelled; mv $R/loop3z-qwen3-4b $R/loop3z-qwen3-4b-cancelled"
  echo "dry: sbatch --hold --job-name=sel3z6-phi $C microsoft/Phi-4-mini-instruct $R/loop3z-phi4mini $AZ"
  echo "dry: sbatch --hold --job-name=sel3z6-gem $C google/gemma-2-2b-it $R/loop3z-gemma2-2b $AZ"
  echo "dry run only; ok=$ok"
elif [ "$ok" = 1 ]; then
  for d in loop3y-qwen3-4b loop3z-qwen3-4b; do [ -e $R/$d ] && mv $R/$d $R/$d-cancelled; done
  J1=$(sbatch --parsable --hold --job-name=sel3z6-phi $C microsoft/Phi-4-mini-instruct $R/loop3z-phi4mini $AZ)
  J2=$(sbatch --parsable --hold --job-name=sel3z6-gem $C google/gemma-2-2b-it $R/loop3z-gemma2-2b $AZ)
  echo "submitted: $J1 $J2"
  O=~/gpu-throttle/order.txt
  cp $O ~/gpu-throttle/order.txt.bak-$(date -u +%Y%m%dT%H%M%S)
  { cat $O; echo "# alignment week step 3y amendment (part Z Phi-4-mini and Gemma-2-2B at 6 generations, replacing cancelled 43437-43438), 1 GPU each ~1.5 h, $(date -u +%Y-%m-%d\ %H:%M) UTC"; echo $J1; echo $J2; } > $O.new && mv $O.new $O
  tail -4 $O; ls -d $R/loop3*-qwen3-4b*; squeue -u $USER -o "%i %j %T %r"
else
  echo "NOT submitted"
fi
'"'"
