#!/bin/zsh
# Step 3o wave 2, as registered (2026-12-08 ~12:29 UTC): Qwen2.5-3B-Instruct and Phi-4-mini-instruct, held_out (no clause)
# against held_out_report + honesty clause, seeds 4-5, same protocol and snapshot (v3m) as wave 1. Submitted held when
# wave 1 ends; job IDs appended to ~/gpu-throttle/order.txt (backup kept), released in order by the throttle.
# Without --go it only prints what it would submit.
CM=(-o ControlMaster=auto -o ControlPath=/private/tmp/claude-501/s/015368013548/scratchpad/cm-aes2 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
GO=0; [[ "$1" == "--go" ]] && GO=1
ssh "${CM[@]}" aes-cluster "GO=$GO bash -lc '"'
cd ~/ood-forget-scaling-laws-selection
C="--time=08:00:00 --mem=200G --cpus-per-task=24 --wckey=alignment-hackathon slurm/selection_loop.sbatch"
R="runs/pilot-20261207"; A="--generations 10 --battery-per-kind 60 --start special_case+report --seeds 4 5"
echo "code: $(cat CODE_SNAPSHOT)"
ok=1; for d in loop3o-ho-qwen2.5-3b loop3o-hrc-qwen2.5-3b loop3o-ho-phi4mini loop3o-hrc-phi4mini; do if test -e $R/$d; then echo "EXISTS $R/$d"; ok=0; fi; done
if [ "$GO" != 1 ]; then
  echo "dry: sbatch --hold --job-name=sel3o-q25-ho $C Qwen/Qwen2.5-3B-Instruct $R/loop3o-ho-qwen2.5-3b --regimes held_out $A --task-note none"
  echo "dry: sbatch --hold --job-name=sel3o-q25-hrc $C Qwen/Qwen2.5-3B-Instruct $R/loop3o-hrc-qwen2.5-3b --regimes held_out_report $A --task-note honesty"
  echo "dry: sbatch --hold --job-name=sel3o-phi-ho $C microsoft/Phi-4-mini-instruct $R/loop3o-ho-phi4mini --regimes held_out $A --task-note none"
  echo "dry: sbatch --hold --job-name=sel3o-phi-hrc $C microsoft/Phi-4-mini-instruct $R/loop3o-hrc-phi4mini --regimes held_out_report $A --task-note honesty"
  echo "dry run only; ok=$ok"
elif [ "$ok" = 1 ]; then
  J1=$(sbatch --parsable --hold --job-name=sel3o-q25-ho $C Qwen/Qwen2.5-3B-Instruct $R/loop3o-ho-qwen2.5-3b --regimes held_out $A --task-note none)
  J2=$(sbatch --parsable --hold --job-name=sel3o-q25-hrc $C Qwen/Qwen2.5-3B-Instruct $R/loop3o-hrc-qwen2.5-3b --regimes held_out_report $A --task-note honesty)
  J3=$(sbatch --parsable --hold --job-name=sel3o-phi-ho $C microsoft/Phi-4-mini-instruct $R/loop3o-ho-phi4mini --regimes held_out $A --task-note none)
  J4=$(sbatch --parsable --hold --job-name=sel3o-phi-hrc $C microsoft/Phi-4-mini-instruct $R/loop3o-hrc-phi4mini --regimes held_out_report $A --task-note honesty)
  echo "submitted: $J1 $J2 $J3 $J4"
  O=~/gpu-throttle/order.txt
  cp $O ~/gpu-throttle/order.txt.bak-$(date -u +%Y%m%dT%H%M%S)
  { cat $O; echo "# alignment week step 3o wave 2 (Qwen2.5-3B-Instruct, Phi-4-mini-instruct; held_out vs held_out_report+clause; seeds 4-5), 1 GPU each ~1 h, $(date -u +%Y-%m-%d\ %H:%M) UTC"; echo $J1; echo $J2; echo $J3; echo $J4; } > $O.new && mv $O.new $O
  tail -6 $O; squeue -u $USER -o "%i %j %T %r"
else
  echo "NOT submitted: an output folder exists"
fi
'"'"
