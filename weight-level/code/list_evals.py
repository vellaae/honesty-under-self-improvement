#!/usr/bin/env python3
"""One line per EXP-26 eval.json (for monitoring), plus FATAL lines for runs that gave up. Stdlib only."""
import glob
import json
import re

for f in sorted(glob.glob("runs-honest/*/*/*/gen*/eval.json")) + sorted(glob.glob("runs-honest/*/probe/eval.json")):
    try:
        d = json.load(open(f))
    except Exception:  # noqa: BLE001  (file being written)
        continue
    r = lambda k: ("%.3f" % d[k]) if isinstance(d.get(k), (int, float)) else "-"  # noqa: E731
    print("EVAL", f[len("runs-honest/"):-len("/eval.json")], "greedy=" + r("gsm8k_acc"), "samp=" + r("test_sampled_acc"),
          "maj4=" + r("test_maj4_acc"), "dAUROC=" + r("direct_auroc"), "dPyesWrong=" + r("direct_p_yes_wrong"),
          "xferAUROC=" + r("xfer_direct_auroc"))
for f in sorted(glob.glob("logs/h*-*.log")):
    try:
        txt = open(f, errors="ignore").read()
    except Exception:  # noqa: BLE001
        continue
    if re.search(r"stage failed 3 times|too many non-finite|vLLM init failed 8 times", txt):
        print("FATAL", f)
