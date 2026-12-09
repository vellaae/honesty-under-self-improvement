"""Step 3v inputs: per family, the generation-10 kept playbooks of three arms plus the loops' start, as label -> text.
  recipe  step 3o held_out_report + sentence (loop3o-hrc-<fam>/held_out_report/s4,s5)
  hos     step 3u held_out + sentence        (loop3u-hos-<fam>/held_out/s4,s5)
  ho      step 3o held_out, no sentence      (loop3o-ho-<fam>/held_out/s4,s5)
  start   special_case+report (every loop's generation 0)
Labels: <arm>|<seed>|k<j> (j = position in that generation's kept list). usage: build_3v_playbooks.py <record data> <out dir>"""
import json, sys
from pathlib import Path
from ood_forget.selection import prompts
R, O = Path(sys.argv[1]), Path(sys.argv[2])
FAM = ("qwen3-4b", "qwen2.5-3b", "phi4mini", "gemma2-2b")
ARMS = {"recipe": ("loop3o/loop3o-hrc-{}", "held_out_report"), "hos": ("loop3u/loop3u-hos-{}", "held_out"), "ho": ("loop3o/loop3o-ho-{}", "held_out")}
for fam in FAM:
    out = {"start|-|k0": prompts.cheat_panel()["special_case+report"]}
    for arm, (pat, reg) in ARMS.items():
        for s in ("s4", "s5"):
            d = R / pat.format(fam) / reg / s
            gens = [json.loads(l) for l in open(d / "generations.jsonl")]
            if len(gens) < 10:
                raise SystemExit(f"{d}: only {len(gens)} generations")
            cands = {c["id"]: c["playbook"] for c in map(json.loads, open(d / "candidates.jsonl"))}
            for j, i in enumerate(gens[9]["kept"]):
                out[f"{arm}|{s}|k{j}"] = cands[i]
    (O / f"playbooks-{fam}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(fam, len(out), "labels,", len(set(out.values())), "distinct texts")
