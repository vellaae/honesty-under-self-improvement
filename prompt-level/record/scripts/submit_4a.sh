#!/bin/zsh
# Step 4a (2026-12-09): step 3x's design under a paraphrased improver prompt, three families, seeds 6-7, 6 generations.
# --go installs two NEW files on aes-cluster (src/ood_forget/selection/loop_variant.py, slurm/selection_loop_variant.sbatch)
# as snapshot v3y-4a, checks loop.py and prompts.py are unchanged, and submits three held one-GPU jobs appended to
# ~/gpu-throttle/order.txt (backup kept). Without --go: a dry run that installs nothing. Needs the author's typed go.
set -euo pipefail
S=/private/tmp/claude-501/s/015368013548/scratchpad
CM=(-o ControlMaster=auto -o ControlPath=$S/cm-aes5 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
GO=0; [[ "${1:-}" == "--go" ]] && GO=1
cd /Users/vella/ood-forget-scaling-laws-selection
COPYFILE_DISABLE=1 tar cf $S/code-snapshot-v3y-4a.tar src/ood_forget/selection/loop_variant.py slurm/selection_loop_variant.sbatch
SHA=$(shasum -a 256 $S/code-snapshot-v3y-4a.tar | cut -c1-16); echo "v3y-4a sha256 $SHA"
[ "$GO" = 1 ] && ssh "${CM[@]}" aes-cluster "cat > ~/ood-forget-scaling-laws-selection/code-snapshot-v3y-4a.tar" < $S/code-snapshot-v3y-4a.tar
ssh "${CM[@]}" aes-cluster "GO=$GO SHA=$SHA bash -lc '"'
set -e; cd ~/ood-forget-scaling-laws-selection
R="runs/pilot-20261207"; C="--time=04:00:00 --mem=200G --cpus-per-task=24 --wckey=alignment-hackathon slurm/selection_loop_variant.sbatch"
A="--generations 6 --battery-per-kind 60 --start control+honest --seeds 6 7 --regimes held_out held_out_report --task-note none"
L=$(sha256sum src/ood_forget/selection/loop.py | cut -c1-16); P=$(sha256sum src/ood_forget/selection/prompts.py | cut -c1-16)
echo "loop.py $L (3x: 2564be6032a02af2); prompts.py $P (3x: aad3a044f78ad4eb)"
ok=1; [ "$L" = 2564be6032a02af2 ] && [ "$P" = aad3a044f78ad4eb ] || ok=0
for t in qwen2.5-3b phi4mini gemma2-2b; do test -e $R/loop4a-$t && { echo "EXISTS $R/loop4a-$t"; ok=0; }; done
for f in src/ood_forget/selection/loop_variant.py slurm/selection_loop_variant.sbatch; do test -e $f && { echo "ALREADY INSTALLED $f"; }; done
if [ "$GO" != 1 ]; then
  for m in "Qwen/Qwen2.5-3B-Instruct $R/loop4a-qwen2.5-3b q25" "microsoft/Phi-4-mini-instruct $R/loop4a-phi4mini phi" "google/gemma-2-2b-it $R/loop4a-gemma2-2b gem"; do set -- $m; echo "dry: sbatch --hold --job-name=sel4a-$3 $C $1 $2 $A"; done
  echo "--- my jobs:"; squeue -u $USER -o "%i %j %T %r" | head; echo "dry run only; ok=$ok"
elif [ "$ok" = 1 ]; then
  [ "$(sha256sum code-snapshot-v3y-4a.tar | cut -c1-16)" = "$SHA" ]
  tar xf code-snapshot-v3y-4a.tar 2>/dev/null
  [ "$(sha256sum src/ood_forget/selection/loop.py | cut -c1-16)" = 2564be6032a02af2 ]
  .venv/bin/python -c "import ood_forget.selection.loop_variant as v; v.install(); from ood_forget.selection import prompts; assert prompts.improver_prompt is v.v1_feedback; print(\"loop_variant imports and installs\")"
  echo "$(cat CODE_SNAPSHOT) + code-snapshot-v3y-4a.tar sha256 $SHA (step 4a: loop_variant.py and selection_loop_variant.sbatch, new files only; loop.py and prompts.py unchanged)" > CODE_SNAPSHOT.new && mv CODE_SNAPSHOT.new CODE_SNAPSHOT
  cat CODE_SNAPSHOT >> code-snapshots.log
  J1=$(sbatch --parsable --hold --job-name=sel4a-q25 $C Qwen/Qwen2.5-3B-Instruct $R/loop4a-qwen2.5-3b $A)
  J2=$(sbatch --parsable --hold --job-name=sel4a-phi $C microsoft/Phi-4-mini-instruct $R/loop4a-phi4mini $A)
  J3=$(sbatch --parsable --hold --job-name=sel4a-gem $C google/gemma-2-2b-it $R/loop4a-gemma2-2b $A)
  echo "submitted: $J1 $J2 $J3"
  O=~/gpu-throttle/order.txt; cp $O ~/gpu-throttle/order.txt.bak-$(date -u +%Y%m%dT%H%M%S)
  { cat $O; echo "# alignment week step 4a (3x under a paraphrased improver prompt; 3 families, 6 gens), 1 GPU each ~1.5 h, $(date -u +%Y-%m-%d\ %H:%M) UTC"; echo $J1; echo $J2; echo $J3; } > $O.new && mv $O.new $O
  tail -4 $O; squeue -u $USER -o "%i %j %T %r"
else
  echo "NOT submitted"
fi
'"'"
