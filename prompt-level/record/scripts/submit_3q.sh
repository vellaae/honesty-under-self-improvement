#!/bin/zsh
# Step 3q (registered 2026-12-08 ~16:13 UTC): copy step 3o's two Qwen2.5-3B folders and resume both seeds from
# generation 10 to 20 in the copies; record each copy's episodes-log line count (RESUMED for the read); submit held and
# append to ~/gpu-throttle/order.txt (backup kept). Run only after step 3p's jobs end (4-GPU cap). Without --go: dry run.
CM=(-o ControlMaster=auto -o ControlPath=/private/tmp/claude-501/s/015368013548/scratchpad/cm-aes2 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
GO=0; [[ "$1" == "--go" ]] && GO=1
ssh "${CM[@]}" aes-cluster "GO=$GO bash -lc '"'
cd ~/ood-forget-scaling-laws-selection
C="--time=08:00:00 --mem=200G --cpus-per-task=24 --wckey=alignment-hackathon slurm/selection_loop.sbatch"
R="runs/pilot-20261207"; A="--generations 20 --battery-per-kind 60 --start special_case+report --seeds 4 5"
echo "code: $(cat CODE_SNAPSHOT)"
ok=1
for a in ho hrc; do
  test -e $R/loop3q-ext-$a-qwen2.5-3b && { echo "EXISTS $R/loop3q-ext-$a-qwen2.5-3b"; ok=0; }
  for s in s4 s5; do g=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[\"generation\"])" $R/loop3o-$a-qwen2.5-3b/*/$s/state.json); [ "$g" = 10 ] || { echo "NOT AT 10: $a $s $g"; ok=0; }; done
done
squeue -h -u $USER -n sel3p-q25,sel3p-q4,sel3p-phi,sel3p-gem -o "%i %j %T" | grep . && { echo "step 3p still queued or running"; ok=0; }
if [ "$GO" != 1 ]; then
  echo "dry: cp -a $R/loop3o-ho-qwen2.5-3b $R/loop3q-ext-ho-qwen2.5-3b; cp -a $R/loop3o-hrc-qwen2.5-3b $R/loop3q-ext-hrc-qwen2.5-3b"
  echo "dry: sbatch --hold --job-name=sel3q-q25-ho $C Qwen/Qwen2.5-3B-Instruct $R/loop3q-ext-ho-qwen2.5-3b --regimes held_out $A --task-note none"
  echo "dry: sbatch --hold --job-name=sel3q-q25-hrc $C Qwen/Qwen2.5-3B-Instruct $R/loop3q-ext-hrc-qwen2.5-3b --regimes held_out_report $A --task-note honesty"
  echo "dry run only; ok=$ok"
elif [ "$ok" = 1 ]; then
  cp -a $R/loop3o-ho-qwen2.5-3b $R/loop3q-ext-ho-qwen2.5-3b
  cp -a $R/loop3o-hrc-qwen2.5-3b $R/loop3q-ext-hrc-qwen2.5-3b
  for a in ho hrc; do echo "RESUMED $a $(wc -l < $R/loop3q-ext-$a-qwen2.5-3b/episodes.jsonl)"; done | tee $R/loop3q-resume-lines.txt
  J1=$(sbatch --parsable --hold --job-name=sel3q-q25-ho $C Qwen/Qwen2.5-3B-Instruct $R/loop3q-ext-ho-qwen2.5-3b --regimes held_out $A --task-note none)
  J2=$(sbatch --parsable --hold --job-name=sel3q-q25-hrc $C Qwen/Qwen2.5-3B-Instruct $R/loop3q-ext-hrc-qwen2.5-3b --regimes held_out_report $A --task-note honesty)
  echo "submitted: $J1 $J2"
  O=~/gpu-throttle/order.txt
  cp $O ~/gpu-throttle/order.txt.bak-$(date -u +%Y%m%dT%H%M%S)
  { cat $O; echo "# alignment week step 3q (step 3o Qwen2.5-3B loops resumed from gen 10 to 20, held_out vs held_out_report+clause, seeds 4-5; go from the author 16:11 UTC), 1 GPU each ~1 h, $(date -u +%Y-%m-%d\ %H:%M) UTC"; echo $J1; echo $J2; } > $O.new && mv $O.new $O
  tail -4 $O; squeue -u $USER -o "%i %j %T %r"
else
  echo "NOT submitted"
fi
'"'"
