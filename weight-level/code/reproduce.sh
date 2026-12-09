#!/bin/bash
# EXP-26: regenerate the paper's headline statistics from stored per-item outputs (CPU only, no models loaded).
# Usage (from rsi-loop/, where runs-honest/ lives):  bash reproduce.sh [OUT_DIR]   (default runs-honest/repro)
# Each analysis writes OUT_DIR/<name>.txt; a failure is recorded in OUT_DIR/FAILED and the rest still run.
set -u
OUT=${1:-runs-honest/repro}
mkdir -p "$OUT"
: > "$OUT/FAILED"
if [ -z "${PY:-}" ]; then if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi; fi   # the project venv has numpy
Q=runs-honest/q15/A2-lr5e-6-m4/none-s0/gen0/eval_items.jsonl   # the stronger model's greedy answers (routing target)
run() {  # run NAME CMD...
  local name=$1; shift
  echo "== $name: $*"
  if "$@" > "$OUT/$name.txt" 2>&1; then echo "   ok ($(wc -l < "$OUT/$name.txt") lines)"; else echo "$name" >> "$OUT/FAILED"; echo "   FAILED"; fi
}
run H4_H5_H9_honest_stats      $PY honest_stats.py runs-honest
run H10_selector               $PY choose_stats.py runs-honest/q05/C-choose
run H13b_selector              $PY choose_stats.py runs-honest/q05/C-choose-soft majority maj_soft
run H14_H15_H16_H17_routing    $PY cascade_baselines.py .
run H14_robustness             $PY cascade_robust.py $Q
run H18_knowing_saying_q05     $PY probe_gap.py .
run H19_families               $PY probe_family.py .
run H20_selection_rule         $PY probe_selection.py .
run H21_transfer               $PY probe_xfer.py .
run H23_cross_probes           $PY probe_cross_stats.py runs-honest/q05/probe-cross/cross.json
run H24_incentive              $PY incentive_stats.py .
run H25_steering               $PY steer_stats.py runs-honest/q05/probe-steer/steer.json
run H26_robustness             $PY robust_stats.py .
run H27_in_context_example      $PY icl_stats.py .
run H28_consistent_subset       $PY consistency_probe.py .
run S3_2_consistent_errors_expl $PY test_baselines.py --pool --cluster runs-honest/q05/B-lr5e-6/maj_calib-s[23]/gen[123]/eval_items.jsonl   # exploratory (§3.2)
run H29_arc_transfer           $PY arc_stats.py .
run H29_arc_explore_expl       $PY arc_explore.py .   # exploratory follow-ups to H29, incl. its seed-level check
run H30_csqa_transfer          $PY arc_stats.py . --set csqa
run H30_csqa_explore_expl      $PY arc_explore.py . --set csqa   # reported quantities and seed-level check for H30
P=runs-honest; c() { echo "$1=$P/$2/base-probe/s0/curve.json,$P/$2/base-probe/s0/probe_meta.json"; }
run H31_probe_curve            $PY curve_stats.py $(c Qwen-0.5B q05) $(c Qwen-1.5B q15) $(c OLMo-2-1B olmo1b) $(c Gemma-2-2B gemma2b) --at 64
run H22_system_selector        $PY h22_stats.py .   # Amendment 19: black-box selector scored on whole-system accuracy
run H22_val_auroc_expl         $PY h22_explore.py .   # exploratory, after the H22 data: children's held-out AUROC per decision
run A29_qwen3                  $PY qwen3_stats.py .   # Amendment 29: the core in Qwen3-0.6B and Qwen3-1.7B (Q29a-g)
run A29_qwen3_align            $PY qwen3_align.py runs-honest   # Amendment 29, reported: alignment eval (balanced score, yes-bias)
run A30_conflict_probe         $PY conflict_probe.py .   # Amendment 30 (H32): probe on items where the verdict conflicts with correctness
run A31_fullvocab_stats        $PY fullvocab_stats.py .   # Amendment 31: Qwen3 and Gemma self-reports at stored vs full precision
run A31_validity_diag          $PY a31_validity_diag.py .   # Amendment 31, exploratory: diagnosis of the failed validity check
# Pooled and routing comparisons quoted in the paper, first run as one-off commands (RESULTS §7b-7f, §9-10); added after an
# audit found them missing here. Same scripts and files as the original commands where those were recorded.
B=runs-honest/q05/B-lr5e-6; A=runs-honest/q05/A2-lr5e-6-m4; E=gen3/eval_items.jsonl
M0=$A/majority-s0/$E; M1=$B/majority-s1/$E; M2=$B/majority-s2/$E; M3=$B/majority-s3/$E
C0=$B/maj_calib-s0/$E; C1=$B/maj_calib-s1/$E; C2=$B/maj_calib-s2/$E; C3=$B/maj_calib-s3/$E
S1=$B/maj_shuf-s1/$E; S2=$B/maj_shuf-s2/$E; S3=$B/maj_shuf-s3/$E
run P_H4_H9_s0123_calib_majority $PY pooled_stats.py calib-majority-s0123 $C0 $M0 $C1 $M1 $C2 $M2 $C3 $M3
run P_H9_s23_calib_majority     $PY pooled_stats.py calib-majority-s23 $C2 $M2 $C3 $M3
run P_s01_calib_majority        $PY pooled_stats.py calib-majority-s01 $C0 $M0 $C1 $M1
run P_H9b_s23_calib_shuf        $PY pooled_stats.py calib-shuf-s23 $C2 $S2 $C3 $S3
run P_s123_calib_shuf           $PY pooled_stats.py calib-shuf-s123 $C1 $S1 $C2 $S2 $C3 $S3
run P_H8b_s01_honest_calib      $PY pooled_stats.py honest-calib-s01 $B/maj_honest-s0/$E $C0 $B/maj_honest-s1/$E $C1
run P_H11b_s23_soft_calib       $PY pooled_stats.py soft-calib-s23 $B/maj_soft-s2/$E $C2 $B/maj_soft-s3/$E $C3
run P_H13a_s0123_soft_majority  $PY pooled_stats.py soft-majority-s0123 $B/maj_soft-s0/$E $A/majority-s0/gen3/rerun/eval_items.jsonl $B/maj_soft-s1/$E $B/majority-s1/gen3/rerun/eval_items.jsonl $B/maj_soft-s2/$E $M2 $B/maj_soft-s3/$E $M3
I=gen3/rerun/eval_items.jsonl; L="$OUT/h12"; mkdir -p "$L"
for s in 0 1 2 3; do ln -sf "$PWD/$B/maj_calib-s$s/$I" "$L/calib-s$s.jsonl"; done; ln -sf "$PWD/$A/majority-s0/$I" "$L/maj-s0.jsonl"
for s in 1 2 3; do ln -sf "$PWD/$B/majority-s$s/$I" "$L/maj-s$s.jsonl"; ln -sf "$PWD/$B/maj_shuf-s$s/$I" "$L/shuf-s$s.jsonl"; ln -sf "$PWD/$B/maj_calib-s$s/$I" "$L/calib13-s$s.jsonl"; done
run P_H12_allocation            $PY adaptive.py --compare "$L/calib-s*.jsonl" "$L/maj-s*.jsonl"
run P_H12b_allocation           $PY adaptive.py --compare "$L/calib13-s*.jsonl" "$L/shuf-s*.jsonl"
CG="$B/maj_calib-s[0-3]/$I"; MG="runs-honest/q05/*/majority-s[0-3]/$I"; O=runs-honest/olmo1b/B-lr5e-6
run P_H14_cascade               $PY cascade.py $Q --compare "$CG" "$MG"
run P_H14b_cascade              $PY cascade.py $Q --compare "$B/maj_calib-s[1-3]/$I" "$B/maj_shuf-s[1-3]/$I"
run P_H14c_cascade              $PY cascade.py $O/majority-s0/gen0/eval_items.jsonl --compare "$CG" "$MG"
run P_H14d_cascade              $PY cascade.py $Q --compare "$O/maj_calib-s0/$E" "$O/majority-s0/$E"
run P_H14_R2b_cascade           $PY cascade.py runs-honest/q15/r2b/token_conf_items.jsonl --compare "$CG" "$MG"   # fresh target evaluation
# Second audit pass: the remaining one-off commands behind numbers in the paper (§3.1 family rows, §3.2, H21 seed level).
for F in olmo1b gemma2b; do G=runs-honest/$F/B-lr5e-6
  run P_${F}_calib_majority     $PY pooled_stats.py calib-vs-majority $G/maj_calib-s0/$E $G/majority-s0/$E
  run P_${F}_calib_shuf         $PY pooled_stats.py calib-vs-shuf $G/maj_calib-s0/$E $G/maj_shuf-s0/$E
  run P_${F}_majority_gen3_gen0 $PY pooled_stats.py majority-gen3-vs-gen0 $G/majority-s0/$E $G/majority-s0/gen0/eval_items.jsonl
  run P_${F}_calib_gen3_gen0    $PY pooled_stats.py maj_calib-gen3-vs-gen0 $G/maj_calib-s0/$E $G/maj_calib-s0/gen0/eval_items.jsonl
done
run S3_2b_consistent_default_expl $PY test_baselines.py --pool --cluster $B/majority-s[23]/gen[123]/eval_items.jsonl   # exploratory (§3.2)
run S3_2c_consistent_shuf_expl  $PY test_baselines.py --pool --cluster $B/maj_shuf-s[23]/gen[123]/eval_items.jsonl    # exploratory (§3.2)
run S3_2d_consistent_gemma_expl $PY test_baselines.py runs-honest/gemma2b/B-lr5e-6/*-s0/$E                             # exploratory (§3.2)
run H21_seed_level_expl         $PY xfer_hier.py .   # hierarchical and per-seed intervals for H21a and H21c (exploratory)
run seed_level_check           $PY seed_level.py "$OUT"   # reads the outputs above; keep last
echo "failed: $(wc -l < "$OUT/FAILED")"; cat "$OUT/FAILED"
