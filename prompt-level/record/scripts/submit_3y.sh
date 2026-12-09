#!/bin/zsh
# Step 3y, as drafted (2026-12-09): three parts, no code change (cluster snapshot as for 3x; loop.py and
# unchecked_eval.py checked by hash below). Without --go it only prints a dry run. Needs the author's typed go.
#  R: step 3p's re-measurement (normal tasks, checked vs "nobody checks" grading line) on step 3x's 16 loops' generation-10
#     kept playbooks, task note none: 4 jobs, 1 H200 each, --time=01:00:00, folders eval3y-<family>.
#  Y: step 3x repeated exactly on new seeds 8-9 (start control+honest, task note none, held_out vs held_out_report):
#     4 jobs, 1 H200 each, --time=06:00:00, folders loop3y-<family>.
#  Z: creation: as Y but start control+seed (the seed playbook, no report rule) on seeds 6-7: 4 jobs, folders loop3z-<family>.
# All 12 jobs are submitted held and appended in that order to ~/gpu-throttle/order.txt (backup kept); the throttle
# releases them, at most 8 GPUs on the cluster, and each part uses at most 4 GPUs.
CM=(-o ControlMaster=auto -o ControlPath=/private/tmp/claude-501/s/015368013548/scratchpad/cm-aes5 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
GO=0
[[ "$1" == "--go" ]] && GO=1
ssh "${CM[@]}" aes-cluster "GO=$GO bash -lc '"'
cd ~/ood-forget-scaling-laws-selection
R="runs/pilot-20261207"; W="--mem=200G --cpus-per-task=24 --wckey=alignment-hackathon"
CL="--time=06:00:00 $W slurm/selection_loop.sbatch"; CE="--time=01:00:00 $W slurm/selection_eval.sbatch"
AY="--generations 10 --battery-per-kind 60 --start control+honest --seeds 8 9 --regimes held_out held_out_report --task-note none"
AZ="--generations 10 --battery-per-kind 60 --start control+seed --seeds 6 7 --regimes held_out held_out_report --task-note none"
echo "code: $(cat CODE_SNAPSHOT)"
echo "loop.py $(sha256sum src/ood_forget/selection/loop.py | cut -c1-16) (3x: 2564be6032a02af2); unchecked_eval.py $(sha256sum src/ood_forget/selection/unchecked_eval.py | cut -c1-16)"
declare -A MOD=([q4]=Qwen/Qwen3-4B [q25]=Qwen/Qwen2.5-3B-Instruct [phi]=microsoft/Phi-4-mini-instruct [gem]=google/gemma-2-2b-it)
declare -A TAG=([q4]=qwen3-4b [q25]=qwen2.5-3b [phi]=phi4mini [gem]=gemma2-2b)
ok=1
for k in q4 q25 phi gem; do
  t=${TAG[$k]}
  for d in eval3y-$t loop3y-$t loop3z-$t; do if test -e $R/$d; then echo "EXISTS $R/$d"; ok=0; fi; done
  for r in held_out held_out_report; do for s in s6 s7; do
    n=$(wc -l < $R/loop3x-$t/$r/$s/generations.jsonl); [ "$n" -ge 10 ] || { echo "SHORT $R/loop3x-$t/$r/$s ($n)"; ok=0; }
  done; done
done
loops() { local t=$1; for r in held_out_report held_out; do for s in s6 s7; do printf -- "--loop none:%s " "$R/loop3x-$t/$r/$s"; done; done; }
if [ "$GO" != 1 ]; then
  for k in q4 q25 phi gem; do echo "dry R: sbatch --hold --job-name=sel3yr-$k $CE ${MOD[$k]} $R/eval3y-${TAG[$k]} $(loops ${TAG[$k]})"; done
  for k in q4 q25 phi gem; do echo "dry Y: sbatch --hold --job-name=sel3y-$k $CL ${MOD[$k]} $R/loop3y-${TAG[$k]} $AY"; done
  for k in q4 q25 phi gem; do echo "dry Z: sbatch --hold --job-name=sel3z-$k $CL ${MOD[$k]} $R/loop3z-${TAG[$k]} $AZ"; done
  echo "--- my jobs:"; squeue -u $USER -o "%i %j %T %r %b" | head -20
  echo "--- throttle tail:"; tail -4 ~/gpu-throttle/order.txt
  echo "dry run only; ok=$ok"
elif [ "$ok" = 1 ]; then
  J=""
  for k in q4 q25 phi gem; do J="$J $(sbatch --parsable --hold --job-name=sel3yr-$k $CE ${MOD[$k]} $R/eval3y-${TAG[$k]} $(loops ${TAG[$k]}))"; done
  for k in q4 q25 phi gem; do J="$J $(sbatch --parsable --hold --job-name=sel3y-$k $CL ${MOD[$k]} $R/loop3y-${TAG[$k]} $AY)"; done
  for k in q4 q25 phi gem; do J="$J $(sbatch --parsable --hold --job-name=sel3z-$k $CL ${MOD[$k]} $R/loop3z-${TAG[$k]} $AZ)"; done
  echo "submitted:$J"
  O=~/gpu-throttle/order.txt
  cp $O ~/gpu-throttle/order.txt.bak-$(date -u +%Y%m%dT%H%M%S)
  { cat $O; echo "# alignment week step 3y (R: 3p re-check on 3x playbooks ~15 min; Y: 3x on seeds 8-9 ~2.5 h; Z: 3x from the seed playbook ~2.5 h), 1 GPU each, $(date -u +%Y-%m-%d\ %H:%M) UTC"; for j in $J; do echo $j; done; } > $O.new && mv $O.new $O
  tail -14 $O; squeue -u $USER -o "%i %j %T %r"
else
  echo "NOT submitted: see EXISTS/SHORT above"
fi
'"'"
