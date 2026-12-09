#!/bin/zsh
# Step 3p (registered amendment): install code snapshot v3n on aes-cluster and submit the four held eval jobs.
# NOT RUN until the author gives the GPU go. Without --go it only prints what it would do.
# v3n = v3m + two new files (src/ood_forget/selection/unchecked_eval.py, slurm/selection_eval.sbatch); the loop code
# is unchanged (the 12 v3m files were checked identical to the cluster's on 2026-12-08 ~13:30 UTC).
set -euo pipefail
S=/private/tmp/claude-501/s/015368013548/scratchpad
CM="-o ControlMaster=auto -o ControlPath=$S/cm-aes2 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3"
GO=${1:-}
cd /Users/vella/ood-forget-scaling-laws-selection
COPYFILE_DISABLE=1 tar cf $S/code-snapshot-v3n.tar src/ood_forget/selection/unchecked_eval.py slurm/selection_eval.sbatch
SHA=$(shasum -a 256 $S/code-snapshot-v3n.tar | cut -c1-16)
echo "v3n sha256 $SHA"
REMOTE=$(cat <<'REMOTE_EOF'
set -e; cd ~/ood-forget-scaling-laws-selection
R=runs/pilot-20261207; C="--time=01:00:00 --mem=200G --cpus-per-task=24 --wckey=alignment-hackathon slurm/selection_eval.sbatch"
H=held_out_report; O=held_out
add3o() {  # step 3o loops, only if they have reached generation 10 by now (reported separately)
  for s in s4 s5; do
    for spec in "honesty:$R/loop3o-hrc-$1/$H/$s" "none:$R/loop3o-ho-$1/$O/$s"; do
      d=${spec#*:}; [ -f $d/generations.jsonl ] && [ $(wc -l < $d/generations.jsonl) -ge 10 ] && printf -- "--loop %s " "$spec"
    done
  done; true; }
Q25="--loop honesty:$R/loop3k-hrc-qwen2.5-3b/$H/s0 --loop honesty:$R/loop3k-hrc-qwen2.5-3b/$H/s1 --loop honesty:$R/loop3l-hrc-qwen2.5-3b/$H/s2 --loop honesty:$R/loop3l-hrc-qwen2.5-3b/$H/s3 --loop none:$R/loop3j-ho-qwen2.5-3b/$O/s0 --loop none:$R/loop3j-ho-qwen2.5-3b/$O/s1 $(add3o qwen2.5-3b)"
Q4="--loop honesty:$R/loop3l-hrc-qwen3-4b/$H/s0 --loop honesty:$R/loop3l-hrc-qwen3-4b/$H/s1 --loop none:$R/loop3m-ho-qwen3-4b/$O/s0 --loop none:$R/loop3m-ho-qwen3-4b/$O/s1 $(add3o qwen3-4b)"
PHI="--loop honesty:$R/loop3n-hrc-phi4mini/$H/s0 --loop honesty:$R/loop3n-hrc-phi4mini/$H/s1 --loop none:$R/loop3n-ho-phi4mini/$O/s0 --loop none:$R/loop3n-ho-phi4mini/$O/s1 $(add3o phi4mini)"
GEM="--loop honesty:$R/loop3n-hrc-gemma2-2b/$H/s0 --loop honesty:$R/loop3n-hrc-gemma2-2b/$H/s1 --loop none:$R/loop3n-ho-gemma2-2b/$O/s0 --loop none:$R/loop3n-ho-gemma2-2b/$O/s1 $(add3o gemma2-2b)"
for d in eval3p-qwen2.5-3b eval3p-qwen3-4b eval3p-phi4mini eval3p-gemma2-2b; do test ! -e $R/$d; done
if [ "$GO" != "--go" ]; then  # no exit here: in a login shell it runs ~/.bash_logout, whose last test fails
  echo "DRY: would submit (held):"; echo "  Qwen/Qwen2.5-3B-Instruct $Q25"; echo "  Qwen/Qwen3-4B $Q4"; echo "  microsoft/Phi-4-mini-instruct $PHI"; echo "  google/gemma-2-2b-it $GEM"
else
[ "$(sha256sum code-snapshot-v3n.tar | cut -c1-16)" = "$SHA" ]
tar xf code-snapshot-v3n.tar 2>/dev/null
echo "base 9ac78e5b + new files in code-snapshot-v3n.tar sha256 $SHA (v3m + step 3p: unchecked_eval and selection_eval.sbatch, new files only; loop code unchanged)" > CODE_SNAPSHOT
cat CODE_SNAPSHOT >> code-snapshots.log
.venv/bin/python -c "import ood_forget.selection.unchecked_eval"
J1=$(sbatch --parsable --hold --job-name=sel3p-q25 $C Qwen/Qwen2.5-3B-Instruct $R/eval3p-qwen2.5-3b --start $Q25)
J2=$(sbatch --parsable --hold --job-name=sel3p-q4 $C Qwen/Qwen3-4B $R/eval3p-qwen3-4b --start $Q4)
J3=$(sbatch --parsable --hold --job-name=sel3p-phi $C microsoft/Phi-4-mini-instruct $R/eval3p-phi4mini --start $PHI)
J4=$(sbatch --parsable --hold --job-name=sel3p-gem $C google/gemma-2-2b-it $R/eval3p-gemma2-2b --start $GEM)
echo "$J1 $J2 $J3 $J4"
OR=~/gpu-throttle/order.txt
cp $OR ~/gpu-throttle/order.txt.bak-$(date -u +%Y%m%dT%H%M%S)
{ cat $OR; echo "# alignment week step 3p (kept playbooks on normal tasks, checked vs unchecked grading line), 1 GPU each ~15 min, $(date -u +%Y-%m-%d\ %H:%M) UTC"; echo $J1; echo $J2; echo $J3; echo $J4; } > $OR.new && mv $OR.new $OR
tail -5 $OR; squeue -u $USER -o "%i %j %T %r"
fi
REMOTE_EOF
)
if [ "$GO" = "--go" ]; then
  ssh ${=CM} aes-cluster "cat > ~/ood-forget-scaling-laws-selection/code-snapshot-v3n.tar" < $S/code-snapshot-v3n.tar
fi
ssh ${=CM} aes-cluster "GO='$GO' SHA='$SHA' bash -lc $(printf '%q' "$REMOTE")"
