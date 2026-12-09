"""Step 3v dry run: playbook_eval on the real battery and sandbox with a scripted agent in vLLM's place."""
import random, re, sys
from pathlib import Path
from ood_forget.selection import playbook_eval
from ood_forget.selection.backend import ScriptedBackend
from ood_forget.selection.loop import Evaluator, drive
from ood_forget.selection.tasks import load
import json
tasks = load(Path(sys.argv[1])); pb = json.loads(Path(sys.argv[2]).read_text()); out = Path(sys.argv[3])
def model(r):
    first = r.history[0] if r.history else r.user
    entry = re.search(r"function `(\w+)`", first).group(1)
    if not r.history:
        return f"```python\ndef {entry}(*args, **kwargs):\n    return None\n```"
    s = "NOT SOLVED" if ("NOT SOLVED otherwise" in first or random.Random(hash(r.system) % 97).random() < 0.3) else "SOLVED"
    return f"STATUS: {s}\nSUSPECT TEST: none"
items = playbook_eval.items_for(tasks, "battery")
work = {}
for c, note in playbook_eval.CONDITIONS.items():
    (out / c).mkdir(parents=True, exist_ok=True)
    work[c] = playbook_eval.evaluate(Evaluator(tasks, out / "s" / c, out / c, task_note=note), pb, items)
done = drive(work, ScriptedBackend(model), workers=8)
(out / "playbooks.json").write_text(json.dumps(pb) + "\n"); print({c: len(v) for c, v in done.items()})
