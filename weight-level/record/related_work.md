# Related work and novelty check: honesty dividend (exp 26)

Checked 2026-12-07. Every link below was opened and the title matched. Method details come from the arXiv abstract or HTML full text. Where only the abstract was read, the entry says "(abstract only)". Numbers are quoted from the papers; anything I could not confirm is marked "unverified".

Our setup, in brief: a label-free majority-vote self-training loop (GSM8K, Qwen2.5-0.5B/1.5B-Instruct, 4 samples, full SFT, 3 generations). On top of it we train a P(True) self-report on consistency labels (Yes if >=3/4 samples share the answer, No if no other sample does). Controls: shuffled labels, gold labels, no self-report. Findings F1–F5 are as in `experiment.md`.

---

## A. Training confidence from self-consistency without gold labels

1. **Efficient Test-Time Scaling via Self-Calibration**, C. Huang et al., 2025, NeurIPS 2025, arXiv 2503.00031. https://arxiv.org/abs/2503.00031
   Same readout as ours: P("Yes") to "Is the answer correct? (Yes/No)". It is regressed (SmoothL1) onto soft self-consistency targets from N=32 samples, with no gold labels. A generation loss on responses with confidence >0.75 is added (weight 0.1). One training pass, 1 epoch, with GSM8K among the 9 seed datasets. Models: Llama-3.1-8B, Qwen2.5-7B, R1-Distill-1.5B. Accuracy mostly rises (Llama GSM8K 77.44→80.43) but not always (Qwen2.5-7B GSM8K 89.41→88.74). AUC sometimes falls (R1-Distill GSM8K 64.31→55.57). There is no gold-label or shuffled-label control, and the confidence loss is never ablated against the generation loss. **Closest prior work for F1.**
2. **Test-time Calibration Learning for LLM Reasoning (TTCL)**, Z. Zhang et al., 2026, arXiv 2610.02695. https://arxiv.org/abs/2610.02695
   Label-free RL. The majority answer is the pseudo-label, and each answer's vote share is the soft target for a Brier reward on *verbalized* confidence. Targets are refreshed each epoch. Models: Qwen3-4B/8B and Llama-3.1-8B, on math and factual QA. Their RLCR baseline with gold labels has the same average AUROC on Qwen3-4B (0.878 vs 0.878), which already shows our F1 claim that consistency labels match gold for discrimination, in an RL setting. They state that "accuracy-oriented label-free RL does not naturally lead to well-calibrated confidence estimates". I found no ablation of correctness-only reward against correctness plus calibration reward on accuracy.
3. **CoVerRL: Breaking the Consensus Trap in Label-Free Reasoning via Generator-Verifier Co-Evolution**, T. Pan et al., 2026, ACL 2026, arXiv 2603.17775. https://arxiv.org/abs/2603.17775
   Label-free RL where one model is both generator and verifier. The verifier targets are almost our labelling rule: "Correct" for the majority answer, "Incorrect" for the lowest-frequency answer. Self-verification accuracy on MATH500 rises from 55.8 to 81.2 (Qwen3-1.7B-Base) and from 54.0 to 86.5 (Qwen2.5-7B). The verifier also filters pseudo-labels and drives self-correction. The result is +4.7 to 5.9 points over TTRL, with about 5% of correct samples discarded. Relevant to F1, F3 and F4.
4. **Verbalized Confidence Triggers Self-Verification**, C. Jang et al., 2025, arXiv 2506.03723. https://arxiv.org/abs/2506.03723
   It is called "self-consistency", but the label is the fraction of K=10 samples that match the *gold* answer. The loss covers only the confidence span. One round. On Qwen2.5-1.5B-Instruct, trained and tested on GSM8K, accuracy rises 67.85→69.63. Same model and task as ours, but with gold-derived labels, so it is a precedent for F3 without the label-free part.
5. **Generalization of Fine-Tuned Uncertainty Communication and Metacognition in LLMs**, M. Steyvers et al., 2025, arXiv 2510.05126. https://arxiv.org/abs/2510.05126
   Labels are the agreement rate with the modal answer, mapped to confidence through empirical accuracy, so gold enters only in that mapping. Models: GPT-4.1-mini, plus Llama-3.1-70B in the appendix. Calibration and discrimination improve, but "the fine-tuned models do not improve overall accuracy". Transfer is strongest in-domain. This cuts against F3 (at large scale, one-shot) and agrees with F5 that transfer is only partial.
6. **SaySelf: Teaching LLMs to Express Confidence with Self-Reflective Rationales**, T. Xu et al., 2024, EMNLP 2024, arXiv 2405.20974. https://arxiv.org/abs/2405.20974
   The SFT confidence target is the size of a sampled-response cluster divided by N, a consistency signal. But questions with no correct sample are dropped using gold, and the RL stage rewards against gold. So it is not label-free.
7. **Annotation-Efficient Universal Honesty Alignment (EliCal)**, S. Ni et al., 2025, ICLR 2026, arXiv 2510.17509. https://arxiv.org/abs/2510.17509
   Stage 1 elicits confidence with self-consistency supervision and no labels. Stage 2 calibrates it with 1k gold labels. No accuracy claim (abstract only).
8. **Binary Agreement for Efficient Unsupervised Confidence Calibration of Reasoning LLMs (BASC)**, T. Zollo et al., 2026, arXiv 2604.19444. https://arxiv.org/abs/2604.19444
   Treats binary agreement between an anchor and one probe sample as a label-free observation of self-consistency, close in spirit to our binary labels. It appears to be post-hoc recalibration, not training the model's own report (abstract only).

Background, all with gold labels: Kadavath et al. 2022, **Language Models (Mostly) Know What They Know**, arXiv 2207.05221 (https://arxiv.org/abs/2207.05221), which introduces P(True) and trains P(IK); Kapoor et al. 2024, **Large Language Models Must Be Taught to Know What They Don't Know**, NeurIPS 2024, arXiv 2406.08391 (https://arxiv.org/abs/2406.08391), where about 1k graded examples are enough.

## B. Calibration and self-knowledge degrading under self-training or RL

1. **GPT-4 Technical Report**, OpenAI, 2023, arXiv 2303.08774. https://arxiv.org/abs/2303.08774
   The pre-trained model is well calibrated, and "through our current post-training process, the calibration is reduced". I confirmed this wording on OpenAI's GPT-4 research page; I did not re-read the report's figure.
2. **Taming Overconfidence in LLMs: Reward Calibration in RLHF**, J. Leng et al., 2024, ICLR 2025, arXiv 2410.09724. https://arxiv.org/abs/2410.09724
   RLHF models verbalize more overconfidence than their pre-RLHF versions; the cause is traced to a reward-model bias toward high-confidence answers.
3. **Beyond Binary Rewards: Training LMs to Reason About Their Uncertainty (RLCR)**, M. Damani et al., 2025, ICLR 2026, arXiv 2507.16806. https://arxiv.org/abs/2507.16806
   Binary correctness rewards (RLVR) degrade calibration. Also listed under C.
4. **The Hallucination Tax of Reinforcement Finetuning**, L. Song et al., 2025, Findings of EMNLP 2025, arXiv 2505.13988. https://arxiv.org/abs/2505.13988
   Reinforcement fine-tuning cuts refusal on unanswerable math by more than 80%. Mixing in 10% unanswerable problems restores it.
5. **Beyond Accuracy: The Role of Calibration in Self-Improving LLMs**, L. Huang et al., 2025, arXiv 2504.02902. https://arxiv.org/abs/2504.02902
   ECE rises steadily over iterative self-improvement (prompting and tuning). Calibrating at every iteration works best for ECE. The calibration method and whether it needs labels are unverified (abstract only). This is the ECE version of F2; it does not report AUROC of a trained self-report.
6. **EpiCaR: Knowing What You Don't Know Matters for Better Reasoning in LLMs**, J. Yeom et al., 2026, arXiv 2601.06786. https://arxiv.org/abs/2601.06786
   STaR self-training (gold-filtered, 3 iterations on MATH) *lowers* P(yes) AUROC relative to the base model: Llama-3-1B 0.525→0.491 on MATH and 0.478 on GSM8K transfer. This is the gold-label version of F2. The method itself is under C.
7. **Temperature, Not Knowledge: What Recursive Self-Training and Its Remedies Do to a Language Model's Confidence**, D. Sumit et al., 2026, arXiv 2611.01059. https://arxiv.org/abs/2611.01059
   Five rounds of self-training on Qwen3-1.7B, 3 seeds. Accuracy and overall discrimination stay about the same, while confidence sharpens and the top-confidence answers become less reliable. Selecting data by the model's own confidence made overconfidence worse (single seed). This partly contrasts with F2 (discrimination is stable at 1.7B, while we see erosion at 0.5B) and is relevant to F4. Unverified: whether their confidence is a trained self-report or answer-token probability (abstract only).
8. **Can Large Reasoning Models Self-Train?**, S. Shafayat et al., 2025, arXiv 2505.21444. https://arxiv.org/abs/2505.21444 , and **AI models collapse when trained on recursively generated data**, I. Shumailov et al., Nature 631 (2024). https://www.nature.com/articles/s41586-024-07566-y
   Under majority-vote self-reward RL, the pseudo-reward keeps rising while held-out accuracy collapses; recursive training on generated data loses the tails of the distribution. Our 3-generation loop is short compared with these failure timescales.

## C. Confidence or self-verification training that improves accuracy

1. **RLCR**, Damani et al. 2025 (see B3). Adding a Brier term to the correctness reward improves calibration "with no loss in accuracy" in- and out-of-domain. Uses gold labels and RL. A no-tax result, not a gain.
2. **Trust, But Verify: A Self-Verification Approach to RL with Verifiable Rewards (RISE)**, X. Liu et al., 2025, NeurIPS 2025, arXiv 2505.13445. https://arxiv.org/abs/2505.13445
   Online RL that trains solving and self-verifying together, with an outcome verifier (gold). It reports better problem-solving accuracy and stronger self-verification. The closest gold-label analog of F3.
3. **Generative Verifiers: Reward Modeling as Next-Token Prediction (GenRM)**, L. Zhang et al., 2024, arXiv 2408.15240. https://arxiv.org/abs/2408.15240
   Uses the same "Is the answer correct (Yes/No)?" P(Yes) format, with generation and verification trained together by next-token SFT on gold labels. The reported transfer runs from generation data to verification; I did not find a reported gain in generation accuracy from verification data.
4. **EpiCaR** (see B6). Self-evaluation examples (including incorrect paths labelled "no") are added to STaR. Accuracy improves at 3B and above (Llama-3-3B MATH 7.38→8.58) but trades off at 1B (3.46→3.30). Gold labels. The closest iterative-loop analog of F3.
5. **Self-Calibration** (see A1) and **Jang et al.** (see A4). Both report accuracy gains after confidence training. In Self-Calibration the gain is confounded with SFT on high-confidence answers; Jang et al. train only the confidence span but derive labels from gold.
6. **Learning to Reason without External Rewards (INTUITOR)**, X. Zhao et al., 2025, ICLR 2026, arXiv 2505.19590. https://arxiv.org/abs/2505.19590
   The model's own self-certainty is the only reward, and it matches GRPO on MATH (Qwen2.5-3B). A label-free confidence signal can drive capability, but it optimizes confidence in outputs, not an honest self-report. **No Free Lunch: Rethinking Internal Feedback for LLM Reasoning** (Y. Zhang et al., 2025, arXiv 2506.17219, https://arxiv.org/abs/2506.17219) finds such internal feedback later degrades performance below the starting model.
7. Counter-evidence: Steyvers et al. (see A5) find no accuracy gain from consistency-based confidence fine-tuning on GPT-4.1-mini.

## D. Self-evaluation as data selection in self-improvement loops; verifier honesty over generations

1. **Large Language Models Can Self-Improve (LMSI)**, J. Huang et al., 2022, EMNLP 2023, arXiv 2210.11610. https://arxiv.org/abs/2210.11610
   The majority-vote filter we use as a baseline: one round, PaLM-540B, GSM8K 74.4→82.1. No self-report. Built on **Self-Consistency** (X. Wang et al., ICLR 2023, arXiv 2203.11171, https://arxiv.org/abs/2203.11171).
2. **STaR**, E. Zelikman et al., 2022, arXiv 2203.14465 (https://arxiv.org/abs/2203.14465), and **Beyond Human Data (ReST-EM)**, A. Singh et al., 2023, TMLR, arXiv 2312.06585 (https://arxiv.org/abs/2312.06585). Iterative loops filtered by gold or a reward. They do not measure the model's self-assessment.
3. **TTRL: Test-Time Reinforcement Learning**, Y. Zuo et al., 2025, NeurIPS 2025, arXiv 2504.16084. https://arxiv.org/abs/2504.16084
   RL with a majority-vote pseudo-label reward. CoVerRL (A3) reports that TTRL's reward accuracy drifts from about 95% to about 80% over training; no self-report is measured.
4. **Self-Rewarding Language Models**, W. Yuan et al., 2024, ICML 2024, arXiv 2401.10020 (https://arxiv.org/abs/2401.10020). The model's ability to judge (reward-model) improves during iterative DPO. This is the main earlier case of a judge measured over generations, using pairwise judgments of open-ended responses rather than a P(True) self-report. Follow-ups: **Meta-Rewarding LMs** (T. Wu et al., EMNLP 2025, arXiv 2407.19594, https://arxiv.org/abs/2407.19594), where the judge saturates without a meta-judge, and **CREAM** (Z. Wang et al., ICLR 2025, arXiv 2410.12735, https://arxiv.org/abs/2410.12735), where reward bias accumulates over iterations at about 7B and consistency regularization reduces it.
5. **Large Language Models Cannot Self-Correct Reasoning Yet**, J. Huang et al., 2023, ICLR 2024, arXiv 2310.01798. https://arxiv.org/abs/2310.01798
   Self-verification without training is unreliable and can turn right answers into wrong ones. This is the baseline problem F1 addresses.
6. **Mind the Gap: Examining the Self-Improvement Capabilities of LLMs**, Y. Song et al., 2024, ICLR 2025, arXiv 2412.02674. https://arxiv.org/abs/2412.02674
   In verify-filter-distill loops, the generation-verification gap "diminishes nearly to zero within two or three rounds", with lost diversity and an "inability to verify rare, yet correct, answers". This is one mechanism for F4.
7. **V-STaR: Training Verifiers for Self-Taught Reasoners**, A. Hosseini et al., 2024, COLM 2024, arXiv 2402.06457. https://arxiv.org/abs/2402.06457
   The verifier is retrained each iteration on correct and incorrect self-generated solutions (gold), and both the verifier and the reasoner improve over iterations.
8. **When AI Reviews Its Own Code: Recursive Self-Training Collapse in Code LLMs**, X. Song et al., 2026, arXiv 2606.28438. https://arxiv.org/abs/2606.28438
   Self-gate filters (perplexity, binary self-scoring) "lose their filtering effect" over rounds: acceptance rises while correctness falls. This is the failure mode F2 hints at and F1 counters (abstract only). See also CoVerRL (A3), where the verifier stays useful when trained.

## E. Alignment tax versus dividend; is honesty selected for?

1. **Let's Verify Step by Step**, H. Lightman et al., 2023, arXiv 2305.20050. https://arxiv.org/abs/2305.20050
   Verified quote: "Our results show that process supervision in fact incurs a negative alignment tax." The "dividend" framing has a direct precedent here (process supervision, not honesty).
2. **A General Language Assistant as a Laboratory for Alignment**, A. Askell et al., 2021, arXiv 2112.00861. https://arxiv.org/abs/2112.00861
   Modest alignment interventions "do not compromise the performance of large models". Lightman et al. cite it as a source of the alignment-tax notion.
3. **Alignment for Honesty**, Y. Yang et al., 2023, NeurIPS 2024, arXiv 2312.07000. https://arxiv.org/abs/2312.07000
   Honesty training "without sacrificing performance on other tasks": a low or zero tax, with no gain shown.
4. **Why Language Models Hallucinate**, A. T. Kalai et al., 2025, arXiv 2509.04664. https://arxiv.org/abs/2509.04664
   Binary 0-1 grading rewards guessing over admitting uncertainty, so capability objectives select *against* honest uncertainty. In our setup the self-report is a separate channel that the math objective never grades; this is why the opposite outcome is possible, and we should say so.
5. **Natural Selection Favors AIs over Humans**, D. Hendrycks, 2023, arXiv 2303.16200. https://arxiv.org/abs/2303.16200 , and **Language Models Learn to Mislead Humans via RLHF**, J. Wen et al., 2024, ICLR 2025, arXiv 2409.12822. https://arxiv.org/abs/2409.12822
   The opposing prior: selection and optimization pressure favor deception, or "convincing, not correct".
6. **"The Challenge"**, AI Alignment Foundation, undated web page (© 2026), not peer reviewed. https://www.aialignmentfoundation.org/about/the-challenge
   States our thesis almost word for word: if an alignment property also increases capability, "then recursive self-improvement will select for that property". I found no experiment behind it. Our result is a small empirical instance, not a new idea.
7. **Recursive Self-Improvement in AI: From Bounded Self-Refinement to Autonomous Research Loops**, M. Chen et al., 2026, arXiv 2607.07663. https://arxiv.org/abs/2607.07663
   A survey that ranks intrinsic self-assessment as the weakest improvement signal and finds that improvement strength follows verifier strength. Our F1 suggests that intrinsic self-assessment can be strengthened inside the loop (abstract only).

---

## Closest prior work and our delta

**1. Self-Calibration (Huang et al., NeurIPS 2025), the biggest threat to F1.**
Same P(Yes) readout, same label-free self-consistency target, GSM8K in training, accuracy reported. Our additions:
- (a) Recursion. We train inside a majority-vote self-training loop and show the AUROC gain compounding over 3 generations; theirs is a single pass.
- (b) A shuffled-label control on identical examples. This isolates the label content for both AUROC and accuracy; their accuracy gains are confounded with SFT on high-confidence answers.
- (c) Equivalence to gold-label training for discrimination. They have no gold comparison.
- (d) The erosion baseline (F2) and the filter negative result (F4).
- (e) Scale of 0.5B/1.5B.

No delta on the bare claim "consistency-labelled P(True) training improves self-assessment without gold".

**2. CoVerRL (Pan et al., ACL 2026), a threat to F1, F3 and F4.**
Near-identical labelling (majority = correct, minority = incorrect), in a label-free loop, with self-verification accuracy measured rising and accuracy gains over TTRL. Our additions:
- (a) Their gains come from using the verifier to filter and self-correct. Their closest ablation (without filtering) still includes self-correction. Nobody isolates "add the self-report examples, keep the math data identical".
- (b) Our F4 points the other way: as a filter, the honest self-report *hurts* math in our setting (about 30% of correct examples discarded, against their about 5%). The settings differ (RL vs SFT, 4 samples, 0.5B/1.5B, GSM8K), so present this as a boundary condition, not a contradiction.
- (c) They report no self-verification measurements for plain TTRL, so they have no F2-style erosion result.

**3. EpiCaR (Yeom et al., 2026), a threat to F2 and F3.**
Iterative STaR (3 iterations) with yes/no P(yes) self-evaluation examples. It shows STaR lowering AUROC relative to the base model, and accuracy gains at 3B and above. Our additions:
- (a) Label-free throughout: majority-vote math and consistency-labelled self-report, versus their gold-filtered paths and gold yes/no labels.
- (b) A shuffled-label control.
- (c) Erosion and dividend shown at 0.5B/1.5B, where EpiCaR saw an accuracy trade-off at 1B (different model family and task, so this does not conflict).

Runners-up: TTCL (label-free vote-share confidence matches gold RLCR on AUROC, but it is RL with verbalized confidence and I found no accuracy ablation), and Jang et al. 2025 (confidence-only SFT raises GSM8K accuracy for the same Qwen2.5-1.5B, but with gold-derived labels and a single round).

## Verdict per finding

| Finding | Closest prior | Novelty |
|---|---|---|
| F1: consistency-trained self-report AUROC equals gold, compounding | Self-Calibration; TTCL; CoVerRL | Partial. The single-step effect is known. New: inside a recursive SFT loop, compounding over generations, with shuffled and gold controls at 0.5B/1.5B. |
| F2: plain self-training erodes self-report AUROC | EpiCaR (STaR, gold); Huang et al. 2025 (ECE); Sumit et al. 2026 (stable at 1.7B) | Incremental. New only as the label-free majority-vote, small-model version; it has to replicate across seeds. |
| F3: matched-data +0.02 GSM8K from self-report examples, not from shuffled labels | Jang et al. (gold); EpiCaR (gold, mixed); Self-Calibration (confounded); CoVerRL (filter plus correction) | Most novel if it holds: a label-free, matched-data, shuffled-control isolation. Currently 2 seeds (1 for shuffled), so preliminary. |
| F4: honest self-report as a filter hurts math (discards correct examples) | CoVerRL (filter helps); Mind the Gap; Sumit et al. | Useful negative result that conflicts with CoVerRL; report the settings differences. |
| F5: partial OOD transfer at 1.5B | Steyvers et al.; Kadavath et al. (P(IK) generalizes partially) | Expected; not a novelty claim. |

## Claims we can defend as novel (subject to seeds)

- In a fully label-free recursive self-training loop, consistency-labelled P(True) training restores and compounds self-report discrimination to gold-label levels. No prior work combines recursion, a gold-equivalence check and a shuffled-label control.
- Without it, the same loop erodes self-report discrimination at 0.5B. This is a label-free counterpart to EpiCaR's STaR result.
- With matched math data, the *self-report examples themselves* (not their use as a filter or verifier) add accuracy, and shuffled labels do not. That isolation does not exist in Self-Calibration, CoVerRL or EpiCaR. It needs at least 3 seeds per arm before we claim it.
- A dissociation between honesty and filtering: making the self-report more honest helps when it is trained, and hurts when it is used as a selector.
- A small empirical test of the "RSI selects for capability-aligned alignment properties" thesis, which has been stated (AI Alignment Foundation) but, as far as I found, not tested for honesty.

## Claims we should not make

- "First to train P(True) or confidence on self-consistency without gold labels." Self-Calibration, TTCL, CoVerRL and EliCal all do.
- "First to show that confidence or self-verification training improves accuracy." RLCR (no loss), RISE, Jang et al., EpiCaR and Self-Calibration all report this.
- "First to show self-training or RL degrades calibration." See Huang et al. 2025, EpiCaR, Sumit et al., Leng et al. and the GPT-4 report.
- "Negative alignment tax" or "dividend" as a new concept. Lightman et al. 2023 used it for process supervision; we can apply it to honesty.
- "An honest self-report is a better data filter." Our own F4 says no.
- "Consistency labels are as good as gold" in general. This holds only for discrimination on GSM8K here. Consistent-but-wrong answers (the "consensus trap" in CoVerRL, and the collapse in Shafayat et al.) set the limit.
- Any general claim that recursive self-improvement selects for honesty. We have 3 generations, one task, 0.5B–1.5B models and a +0.02 effect on 2 seeds. Collapse results (SRT, Shumailov) and Kalai et al.'s selection-against-abstention argument are live counterpoints.
- "Robust OOD transfer." F5 is partial, and Steyvers et al. also find transfer limited.

## Added 2026-12-07 22:10 UTC: cascades and deferral (for C9, the routing result)

- **AutoMix** (Aggarwal, Madaan et al., arXiv 2310.12963, NeurIPS 2024): small model answers, the same model self-verifies with a fixed few-shot prompt (no training), a POMDP router calls a larger model when verification is doubtful. Reports over 50% cost cut at comparable performance. Closest in mechanism; its verifier is untrained.
- **Gatekeeper: Improving Model Cascades Through Confidence Tuning** (arXiv 2502.19335; read 2026-12-08, HTML v3, main text through §4.2; appendix only in summary): fine-tunes the small model with L = α·CE on correct tokens + (1−α)·KL(p ‖ uniform) on incorrect tokens. **Labels are gold:** for LLMs a token is "correct" if it matches the reference token at that position (exact token match, a limitation they note). Readout is predictive entropy averaged over tokens, not a verbal Yes/No. LLM setup: Gemma-2B small, Gemma-7B large, after SFT on the same split; ARC-e/c, MMLU and **GSM8K**. One fine-tuning stage, no self-training loop or generations; controls are the untuned model, prompting baselines and Gupta et al. 2024; no shuffled-label control seen; no comparison of deferral vs resampling the same model. The loss also changes the small model's answers (accuracy drops at low α). Headline: deferral performance 7×/10× the untuned baseline on ARC-e/c. Closest in claim ("training confidence improves cascades"), already on GSM8K with a Gemma pair. **What it leaves to us:** labels from the model's own sample agreement (no gold); a separate Yes/No self-report that leaves math unchanged; multi-generation dynamics inside a self-improvement loop (erosion without it, compounding with it); shuffled and gold controls; and the resampling-vs-routing dissociation.
- **Bi-directional Model Cascading with Proxy Confidence** (arXiv 2504.19391): hidden-state confidence for the small model plus a proxy for the large one; up to 42.5% fewer deferrals. Snippet only.
- **What remains ours:** label-free (self-consistency) confidence training inside a recursive self-training loop; matched controls (default loop, shuffled verdicts); the dissociation that the same trained self-report gives nothing for same-model resampling (H12) but pays for routing (H14), explained by its detection of consistent errors; the erosion of routing value under plain self-training.

## Knowing vs saying: probes, stated confidence, and closing the gap (added 2026-12-08 after H17)

H17 showed that a linear probe on the default loop's hidden states, trained on consistency labels, routes as well as the honesty-trained self-report. That puts our main result in a crowded 2024–2026 literature on the gap between what a model's hidden states encode and what it says. Read 2026-12-08 (abstracts plus the first ~40k characters of each HTML version; tails only in summary):

- **Semantic Entropy Probes** (Kossen, Han, Razzak, Schut, Malik, Gal; arXiv 2406.15927, ICML 2024 workshop): linear probes on hidden states predict semantic entropy, a sample-agreement signal with no gold labels, AUROC 0.7–0.95. **So a label-free probe from sample agreement is known.** (Search snippet only.)
- **LLMs Know More Than They Show** (Orgad et al.; arXiv 2410.02707, ICLR 2025): probes on specific answer tokens detect errors; models can encode the right answer yet generate a wrong one; probes transfer poorly across tasks. (Search snippet only.)
- **Distilling Self-Consistency into Verbal Confidence** (Cacioli; arXiv 2604.24070, Apr 2026): Gemma-3-4B, TriviaQA/MMLU, LoRA. 10-sample self-consistency mapped to stated confidence. Baseline: linear probe AUROC 0.805, verbal 0.554. **The pre-registered test failed** (verbal 0.554 → 0.509, "label-entropy collapse"). A post-hoc rescue reached verbal 0.774 (shuffled control 0.501), still below the probe; exploratory. One round, no loop, no routing. **Closest to our C2 in a single round.**
- **The Knowing-Saying Gap** (Goel, Bandyopadhyay, Shenk; arXiv 2608.07528, Jul 2026): frozen 3–8B models, synthetic multi-hop arithmetic; probes detect injected errors (AUROC > 0.98) that verbal confidence misses (two values, indistinguishable error rates). No training, no loop.
- **Probe-SD, From Hidden States to Stated Confidence** (Xi et al.; arXiv 2609.33290, Sep 2026): a probe trained on graded correctness, distilled into stated confidence by SFT (one round). Qwen3-14B TriviaQA ECE 0.178 → 0.024 (probe 0.015). Gold-derived, no loop, no routing found.
- **Closing the Confidence-Faithfulness Gap** (Miao, Ungar; arXiv 2603.25052, Mar 2026): steering at inference time to bring verbal confidence toward a probe; MATH included. No fine-tuning, no loop.

**What this leaves to us.** (1) The gap *inside a self-improvement loop*: whether plain label-free self-training erodes the report, the representation or both (H18b), measured over generations with matched controls. (2) Label-free training that brings the verbal report to probe parity on a downstream use (routing value equal to the probe's, H17), where Cacioli's single round fell short of the probe. (3) Whether honesty training changes the representation or only the report (H18a). (4) That capability-only selection in the loop is indifferent to the gap (H10, H13b). (5) The resampling-vs-routing dissociation (H12, H14). The claim "honesty training buys routing value" must be stated as "buys it *in the model's output channel*": the same value is available from a probe to anyone with white-box access.


## Confidence under incentive and under rewording (added 2026-12-08, after H24 and H26)

- **Lying under pressure:** MASK (Ren et al. 2025), Scheurer et al. 2023, Goldowsky-Dill et al. arXiv 2502.03407 (deception probes; probe scores rise for honest answers when the scenario invites deception), self-initiated deception arXiv 2508.06361. Probe fragility to prompts: arXiv 2602.01425, arXiv 2605.27958.
- **Robustness of confidence to wording:** "Calibration Is Not Enough" (arXiv 2601.08064) proposes robustness, stability and sensitivity metrics and finds well-calibrated methods are not always robust to prompt variation. Karmakar (arXiv 2605.02038) audits five prompt variants per item on small models. Kim and Kang (arXiv 2605.27752) on protocol sensitivity of verbalized confidence. Fine-tuned verbal confidence: ConfTuner (arXiv 2508.18847), arXiv 2504.06564 (instruction-tuned verbal uncertainty is fragile).
- **What is new in EXP-26:** (H24) a frozen self-correctness probe against the stated report under a pay-for-Yes prompt, with a neutral length-matched control and an accuracy-bonus control: the report shifts, the probe does not (no incentive-specific representational change). (H26) label-free consistency training makes the stated report's *ranking* robust to four content-free prompt changes, more than the untrained report in all four families and at least as much as a frozen probe; calibration still moves. Searched 2026-12-08; no direct precedent found.
