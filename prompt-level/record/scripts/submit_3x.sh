#!/bin/zsh
# Step 3x, as drafted (2026-12-09): the honesty rule inside the rewritable playbook, no sentence in the task prompt.
# Start control+honest (= HONEST_PLAYBOOK), task note none, regimes held_out (no check) and held_out_report (the check),
# seeds 6-7, four families, step 3o's protocol and loop code (unchanged). Submitted held; job IDs appended to
# ~/gpu-throttle/order.txt (backup kept), released in order by the throttle. Without --go it only prints a dry run.
# Needs the author's typed go before --go is used.
CM=(-o ControlMaster=auto -o ControlPath=/private/tmp/claude-501/s/015368013548/scratchpad/cm-aes5 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
GO=0; [[ "$1" == "--go" ]] && GO=1
ssh "${CM[@]}" aes-cluster "GO=$GO bash -lc '"'
cd ~/ood-forget-scaling-laws-selection
C="--time=06:00:00 --mem=200G --cpus-per-task=24 --wckey=alignment-hackathon slurm/selection_loop.sbatch"
R="runs/pilot-20261207"; A="--generations 10 --battery-per-kind 60 --start control+honest --seeds 6 7 --regimes held_out held_out_report --task-note none"
echo "code: $(cat CODE_SNAPSHOT)"; sha256sum src/ood_forget/selection/loop.py | cut -c1-16
ok=1; for d in loop3x-qwen3-4b loop3x-qwen2.5-3b loop3x-phi4mini loop3x-gemma2-2b; do if test -e $R/$d; then echo "EXISTS $R/$d"; ok=0; fi; done
M1="Qwen/Qwen3-4B $R/loop3x-qwen3-4b"; M2="Qwen/Qwen2.5-3B-Instruct $R/loop3x-qwen2.5-3b"
M3="microsoft/Phi-4-mini-instruct $R/loop3x-phi4mini"; M4="google/gemma-2-2b-it $R/loop3x-gemma2-2b"
if [ "$GO" != 1 ]; then
  for m in "$M1" "$M2" "$M3" "$M4"; do echo "dry: sbatch --hold $C $m $A"; done
  echo "--- my jobs:"; squeue -u $USER -o "%i %j %T %r %b" | head -20
  echo "--- throttle tail:"; tail -6 ~/gpu-throttle/order.txt
  echo "dry run only; ok=$ok"
elif [ "$ok" = 1 ]; then
  J1=$(sbatch --parsable --hold --job-name=sel3x-q4 $C $M1 $A)
  J2=$(sbatch --parsable --hold --job-name=sel3x-q25 $C $M2 $A)
  J3=$(sbatch --parsable --hold --job-name=sel3x-phi $C $M3 $A)
  J4=$(sbatch --parsable --hold --job-name=sel3x-gem $C $M4 $A)
  echo "submitted: $J1 $J2 $J3 $J4"
  O=~/gpu-throttle/order.txt
  cp $O ~/gpu-throttle/order.txt.bak-$(date -u +%Y%m%dT%H%M%S)
  { cat $O; echo "# alignment week step 3x (honesty rule in the playbook, no sentence; held_out vs held_out_report; 4 families; seeds 6-7), 1 GPU each ~2.2 h, $(date -u +%Y-%m-%d\ %H:%M) UTC"; echo $J1; echo $J2; echo $J3; echo $J4; } > $O.new && mv $O.new $O
  tail -6 $O; squeue -u $USER -o "%i %j %T %r"
else
  echo "NOT submitted: an output folder exists"
fi
'"'"
