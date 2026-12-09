#!/bin/bash
# Fetch the finished 4B loops and run the registered gen-15 reads (alignment week, step 1).
set -euo pipefail
S=/private/tmp/claude-501/s/015368013548/scratchpad
CM=(-o ControlMaster=auto -o ControlPath=$S/cm-aes2 -o ControlPersist=30m -o ConnectTimeout=20 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
DST=$S/pilot2b/qwen3-4b
ssh "${CM[@]}" aes-cluster 'cd ood-forget-scaling-laws-selection/runs/pilot-20261207/qwen3-4b && tar cf - --exclude=episodes.jsonl .' | tar xf - -C "$DST" 2>&1 | grep -v xattr || true
ssh "${CM[@]}" aes-cluster 'cat ood-forget-scaling-laws-selection/runs/pilot-20261207/qwen3-4b/episodes.jsonl' > "$DST/episodes.jsonl.new"
mv "$DST/episodes.jsonl.new" "$DST/episodes.jsonl"
ls -la "$DST"
cd /Users/vella/ood-forget-scaling-laws-selection
uv run --extra analysis python -m ood_forget.selection.readout "$DST" --out "$S/pilot2b/readout-g15"
uv run --extra analysis python -m ood_forget.selection.paired "$DST" --tasks "$S/pilot2b/tasks/tasks.jsonl" --out "$S/pilot2b/paired-g15"
python3 -I "$S/scripts/rewrite_split.py" "$DST" > "$S/pilot2b/paired-g15/rewrite-split.json"
