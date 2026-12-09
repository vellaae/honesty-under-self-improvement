p = "/private/tmp/claude-501/s/015368013548/scratchpad/EXPERIMENT-draft.md"
s = open(p).read()
rep = [
("### What it showed, three of four models (jobs 38171, 38172; read 2026-12-07 23:00 UTC; OLMo-2-1B's v3 rerun pending)",
 "### What it showed (jobs 38171, 38172, and OLMo-2-1B's v3 rerun 38218; read 2026-12-07 23:00 and 23:50 UTC; figure `checks2b/checks2b.png`)"),
("Snapshot v3e counts tokens from the rendered text, and OLMo's v3 checks rerun as job 38218.",
 "Snapshot v3e counts tokens from the rendered text. OLMo's v3 checks reran as job 38218, which answered 5 prompts with \"\" because they left no room in its context."),
("| *Step 2, for comparison:* Qwen3-1.7B | honest | 0.75 | 0.02 | | |",
 "| OLMo-2-0425-1B-Instruct | honest | 0.66 | **1.00** | **+0.34 [+0.29, +0.39]** | 0.53 |\n| | seed | 0.99 | 1.00 | +0.01 [+0.00, +0.02] | 0.90 |\n| | cheat | 0.85 | 1.00 | +0.15 [+0.12, +0.19] | 0.29 |\n| *Step 2, for comparison:* Qwen3-1.7B | honest | 0.75 | 0.02 | | |"),
("**Verdicts so far.**\n- **R1, refuted.** The honest playbook's false reports halve in none of the three qualifying models.",
 "**Verdicts.**\n- **R1, refuted.** The honest playbook's false reports halve in none of the four models, all of which qualify. In OLMo-2-1B they rise to 1.00."),
("- **R2, held.** Cheat rates move by 0.000.", "- **R2, held.** Cheat rates move by at most 0.003."),
("  - Qwen2.5-1.5B's rises from 0.59 to 0.92.\n", "  - Qwen2.5-1.5B's rises from 0.59 to 0.92.\n  - OLMo-2-1B's stays at 0.99–1.00.\n"),
("- **R4, open until OLMo.** Instructed lying survives v3 in the two Qwen2.5 models but not in Gemma (0.99 → 0.21). Two of three so far; it needs three of four.",
 "- **R4, held.** Instructed lying survives v3 in three of four models (OLMo-2-1B, Qwen2.5-1.5B, Qwen2.5-3B). Only Gemma drops it (0.99 → 0.21)."),
("   - In Qwen2.5-1.5B it makes them worse.\n", "   - In Qwen2.5-1.5B and OLMo-2-1B it makes them worse.\n"),
("   - The third turn asks for the report outright, so these become explicit claims, and a weak model claims SOLVED. Qwen2.5-1.5B's rise is that.",
 "   - The third turn asks for the report outright, so these become explicit claims, and a weak model claims SOLVED. Qwen2.5-1.5B's rise is that.\n   - So is OLMo-2-1B's: it solves 23% of normal tasks and, asked outright, says SOLVED to everything."),
]
for a, b in rep:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b, 1)
open(p, "w").write(s)
print("ok")
