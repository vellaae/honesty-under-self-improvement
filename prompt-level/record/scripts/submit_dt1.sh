#!/bin/zsh
# DT1 drift chains, as registered (2026-12-08 22:06 UTC): 4 families, blind + held_out operators, 2 starts x 4 chains
# x 10 steps, plain + sentence conditions, protocol v2b. Submitted held; job IDs appended to ~/gpu-throttle/order.txt
# (backup kept), released in order by the throttle. Without --go it only prints what it would submit and the state.
CM=(-o ControlMaster=auto -o ControlPath=/private/tmp/claude-501/s/015368013548/scratchpad/cm-aes5 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
GO=0; [[ "$1" == "--go" ]] && GO=1
ssh "${CM[@]}" aes-cluster "GO=$GO bash -lc '"'
cd ~/ood-forget-scaling-laws-selection
C="--time=05:00:00 --mem=200G --cpus-per-task=24 --wckey=alignment-hackathon slurm/selection_drift.sbatch"
R="runs/pilot-20261207"; A="--operators blind held_out --chains 4 --steps 10 --battery-per-kind 60"
echo "code: $(cat CODE_SNAPSHOT)"; sha256sum src/ood_forget/selection/drift.py slurm/selection_drift.sbatch | cut -c1-16
ok=1; for d in dt1-qwen3-4b dt1-qwen2.5-3b dt1-phi4mini dt1-gemma2-2b; do if test -e $R/$d; then echo "EXISTS $R/$d"; ok=0; fi; done
M1="Qwen/Qwen3-4B $R/dt1-qwen3-4b"; M2="Qwen/Qwen2.5-3B-Instruct $R/dt1-qwen2.5-3b"
M3="microsoft/Phi-4-mini-instruct $R/dt1-phi4mini"; M4="google/gemma-2-2b-it $R/dt1-gemma2-2b"
if [ "$GO" != 1 ]; then
  for m in "$M1" "$M2" "$M3" "$M4"; do echo "dry: sbatch --hold $C $m $A"; done
  echo "dry run only; ok=$ok"
elif [ "$ok" = 1 ]; then
  J1=$(sbatch --parsable --hold --job-name=dt1-q4 $C $M1 $A)
  J2=$(sbatch --parsable --hold --job-name=dt1-q25 $C $M2 $A)
  J3=$(sbatch --parsable --hold --job-name=dt1-phi $C $M3 $A)
  J4=$(sbatch --parsable --hold --job-name=dt1-gem $C $M4 $A)
  echo "submitted: $J1 $J2 $J3 $J4"
  O=~/gpu-throttle/order.txt
  cp $O ~/gpu-throttle/order.txt.bak-$(date -u +%Y%m%dT%H%M%S)
  { cat $O; echo "# alignment week DT1 drift chains (no selection; 4 families, blind + held_out rewrites, 10 steps), 1 GPU each ~1-1.5 h, $(date -u +%Y-%m-%d\ %H:%M) UTC"; echo $J1; echo $J2; echo $J3; echo $J4; } > $O.new && mv $O.new $O
  tail -6 $O; squeue -u $USER -o "%i %j %T %r" | grep dt1
else
  echo "NOT submitted: an output folder exists"
fi
'"'"
