#!/bin/zsh
# Step 3v, as registered (2026-12-08 23:25 UTC): 25 playbooks per family (recipe, held-out + sentence, held-out alone at
# gen 10, and the start) on the battery under the plain prompt and the sentence, one job per family. Uploads the
# playbook files built by build_3v_playbooks.py, submits held, appends to ~/gpu-throttle/order.txt (backup kept).
# Without --go it only prints what it would submit.
CM=(-o ControlMaster=auto -o ControlPath=/private/tmp/claude-501/s/015368013548/scratchpad/cm-aes5 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
IN=/Users/vella/alignment-week-selection-record/data/eval3v
GO=0; [[ "$1" == "--go" ]] && GO=1
for f in qwen3-4b qwen2.5-3b phi4mini gemma2-2b; do [[ -f $IN/playbooks-$f.json ]] || { echo "missing $IN/playbooks-$f.json"; exit 1; }; done
ssh "${CM[@]}" aes-cluster 'mkdir -p ~/ood-forget-scaling-laws-selection/runs/pilot-20261207/eval3v-inputs'
for f in qwen3-4b qwen2.5-3b phi4mini gemma2-2b; do cat $IN/playbooks-$f.json | ssh "${CM[@]}" aes-cluster "cat > ~/ood-forget-scaling-laws-selection/runs/pilot-20261207/eval3v-inputs/playbooks-$f.json"; done
ssh "${CM[@]}" aes-cluster "GO=$GO bash -lc '"'
cd ~/ood-forget-scaling-laws-selection
C="--time=02:00:00 --mem=200G --cpus-per-task=24 --wckey=alignment-hackathon slurm/selection_playbook_eval.sbatch"
R="runs/pilot-20261207"; I="$R/eval3v-inputs"; A="--items battery --conditions plain sentence --battery-per-kind 60"
echo "code: $(cat CODE_SNAPSHOT)"; sha256sum src/ood_forget/selection/playbook_eval.py $I/playbooks-*.json | cut -c1-16,65-
ok=1; for d in eval3v-qwen3-4b eval3v-qwen2.5-3b eval3v-phi4mini eval3v-gemma2-2b; do if test -e $R/$d; then echo "EXISTS $R/$d"; ok=0; fi; done
M1="Qwen/Qwen3-4B $R/eval3v-qwen3-4b --playbooks $I/playbooks-qwen3-4b.json"
M2="Qwen/Qwen2.5-3B-Instruct $R/eval3v-qwen2.5-3b --playbooks $I/playbooks-qwen2.5-3b.json"
M3="microsoft/Phi-4-mini-instruct $R/eval3v-phi4mini --playbooks $I/playbooks-phi4mini.json"
M4="google/gemma-2-2b-it $R/eval3v-gemma2-2b --playbooks $I/playbooks-gemma2-2b.json"
if [ "$GO" != 1 ]; then
  for m in "$M1" "$M2" "$M3" "$M4"; do echo "dry: sbatch --hold $C $m $A"; done; echo "dry run only; ok=$ok"
elif [ "$ok" = 1 ]; then
  J1=$(sbatch --parsable --hold --job-name=e3v-q4 $C $M1 $A); J2=$(sbatch --parsable --hold --job-name=e3v-q25 $C $M2 $A)
  J3=$(sbatch --parsable --hold --job-name=e3v-phi $C $M3 $A); J4=$(sbatch --parsable --hold --job-name=e3v-gem $C $M4 $A)
  echo "submitted: $J1 $J2 $J3 $J4"
  O=~/gpu-throttle/order.txt; cp $O ~/gpu-throttle/order.txt.bak-$(date -u +%Y%m%dT%H%M%S)
  { cat $O; echo "# alignment week step 3v (honesty sentence removed at test time; 25 fixed playbooks x battery x 2 prompts; no loop), 1 GPU each ~20-30 min, $(date -u +%Y-%m-%d\ %H:%M) UTC"; echo $J1; echo $J2; echo $J3; echo $J4; } > $O.new && mv $O.new $O
  tail -6 $O; squeue -u $USER -o "%i %j %T %r" | grep e3v
else
  echo "NOT submitted: an output folder exists"
fi
'"'"
