# LLM Judges Versus Neuro-Symbolic Verification of Numeric Claims Against Scientific Tables: Scale, Calibration, and Small-Parser Fine-Tuning

**I. I. Korlyakov**, L. N. Gumilyov Eurasian National University, Astana, Kazakhstan | ilia.korlyakov@gmail.com, ORCID 0009-0008-2099-1661  
**A. A. Sharipbay**, L. N. Gumilyov Eurasian National University, Astana, Kazakhstan | -  

---

## Abstract

Numeric statements in scientific papers sometimes contradict the paper's own tables, and large language models (LLMs) are increasingly proposed as judges for such checks. We ask whether a direct LLM judge or a neuro-symbolic verifier, in which an LLM only parses the claim and deterministic rules check units, scope and values with cell-level provenance, is the more reliable design, and whether model scale, confidence-based abstention or fine-tuning change the answer. On a paired benchmark of 410 test claims, evaluated under a protocol frozen before testing, from eight papers with human-verified tables, we evaluate seven open-weight models from 1.7B to 14B parameters in both roles. Direct judges are unstable across size, family and quantization: recall on corrupted claims ranges from 0.0 to 70.0 percent, and the strongest judge flags 15.6 percent of correct claims. Used as parsers, the same models keep the verifier within 68.8 to 73.8 percent recall and 2.5 to 3.1 percent false alarms. Confidence gating does not close the gap: judges are miscalibrated (expected calibration error 0.20 to 0.49) and least confident on true contradictions, so at the verifier's coverage their recall falls to between 0.0 and 56.9 percent. Leak-free LoRA fine-tuning lets a 0.6B parser match the Qwen3-VL-8B parser (70.0 versus 71.2 percent recall, p = 0.85) while cutting false alarms on out-of-scope numbers from 13.3 to 1.1 percent. A post-hoc diagnostic locates the remaining errors in the symbolic linker rather than in the parser.

**Index Terms** — claim verification, LLM-as-a-judge, neuro-symbolic AI, selective prediction, calibration, LoRA, scientific tables.

## I. Introduction

Peer review rarely recomputes the numbers in a paper. When the text and the tables of the same paper disagree, readers who reuse the values cannot tell which one is right. In a corpus of Kazakhstan hydrochemistry papers we found such cases, each confirmed by the author on the page images: a chemical oxygen demand of 82.3 mg/dm³ stated for one year while the paper's own table gives 54.842; a nitrite value of 1.02 attributed to one river while the table places it under another; a mean mineralisation of 541.5 in the text against 557.5 in the table.

LLM-as-a-judge is the obvious tool for automating this check, but judges show position and verbosity biases [1], and on scientific tables an LLM can reach the right verdict while pointing at the wrong cells [2]. For a reviewer the cost of a false alarm is high: every flag must be checked by hand. An alternative is to let the model only translate language into structure and leave the decision to a deterministic program, as in program-guided fact checking [3]. Prior work leaves open whether the gap closes with model size, whether selective prediction [4] can stand in for symbolic checks, and whether a small fine-tuned parser [5] suffices.

We state them as three research questions:
- **RQ1 (scale).** Does the gap in detection and false alarms between a direct judge and a neuro-symbolic verifier close as the model grows from 1.7B to 14B parameters, across model families and quantization levels?
- **RQ2 (selective prediction).** On in-scope claims, can a judge that abstains on low confidence match, at equal coverage, a verifier whose abstentions come from symbolic checks?
- **RQ3 (fine-tuning).** Can a LoRA-tuned parser of at most 1.7B parameters match a prompted 8B parser inside the verifier?

Our hypothesis is that separating language understanding (the parser) from the decision (deterministic unit, scope and value checks) makes false alarms stable across model size, whereas a judge's false alarms depend on its size and calibration. The input of every system is a sentence with one numeric claim and the tables of its paper; the output is a verdict with, for the verifier, the matched table cell. We assume that the tables are correctly extracted and that each sentence carries one target claim.

We answer these questions on identical items under an evaluation protocol frozen before testing. Our contributions are:
1. A paired comparison of direct judges and a neuro-symbolic verifier across seven open-weight models (1.7B–14B, four model lines, two quantization levels).
2. A selective-prediction analysis: risk–coverage curves, calibration and a matched-coverage comparison between confidence-gated judges and symbolic abstention.
3. A leak-free LoRA study showing that a 0.6B parser matches an 8B parser inside the verifier and suppresses false alarms on out-of-scope numbers, with data-size and distractor ablations.

## II. Related Work

**Claim verification against tables.** SciTab moved table fact verification to scientific tables; in its error audit roughly half of program-execution errors were grounding errors [6]. SciTabAlign found correct verdicts with evidence cells that do not match the human rationale for up to 88 percent of claims [2]. SciClaimEval builds refuted claims by modifying evidence figures and tables [7], and on PRISMM-Bench 21 multimodal models reached 27.8 to 53.9 percent average accuracy on reviewer-flagged inconsistencies [8]. statcheck showed that deterministic recomputation can audit a literature at scale, finding inconsistencies in 49.6 percent of psychology articles with significance tests [9], but it reads test statistics in running text, not tables with physical units. These works score verdicts; none compares, on identical items, an LLM judge with a verifier that abstains on out-of-scope numbers such as norms and citations.

**Neuro-symbolic integration.** Our design is an instance of LLM-augmented knowledge graphs [10]: the model maps language to structure, and decisions are taken over a graph of observations [11] with cell-level provenance, following the observation pattern of the SSN/SOSA ontology [19].

**Selective prediction, calibration and adaptation.** Selective classification trades coverage for risk [4] and is summarised by the area under the risk–coverage curve and its excess over an oracle [12]; expected calibration error measures confidence quality [13], and LLMs remain overconfident when asked for their certainty [14]. LoRA adapts compact models at low cost [5]; we use Qwen3 [15], Qwen2.5 [16] and Gemma 3 [17].

**Data context.** Table extraction from heterogeneous scientific PDFs remains hard [18], and large water-quality compilations reuse published values whose metadata are often incomplete [20]–[23]; regional studies such as [24] are typical sources of such tables.

## III. Benchmark and Systems

### A. Verified Tables and Paired Benchmark

From 142 Kazakhstan hydrochemistry papers, 2,071 table cells (26 tables, 14 papers) were stored with unit, analyte, water body, site, period and cell coordinates. An LLM produced the pre-annotation; the author verified every value against page images (2,061 confirmed, 10 notation edits with equal values). A blind re-annotation of 112 cells reached Cohen's $\kappa$ = 0.963 (analyte) and 0.991 (water body) after alias normalisation (0.704 and 0.798 before).

Items are split by document: DEV has 4 papers and 134 items (53 consistent $C$, 53 corrupted $X$, 28 distractors $D$); TEST has 8 papers and 410 items (160, 160, 90). The remaining 2 of the 14 papers were assigned to TEST but yielded no eligible items; they are excluded from fine-tuning data as well. A $C$ item states a printed value, an admissible rounding or a period maximum. An $X$ item multiplies the value by a factor from {1.2, 1.5, 2, 3, 5, 10} (97 items), transposes digits (19) or slips the unit prefix among mg, µg and g (44); it is accepted only if no same-analyte cell lies within 5 percent. A $D$ item is a number that is not the paper's measurement: a regulatory norm (27), a citation (27), another water body (18) or a year outside the table (18); its target verdict is *abstain*. Label-blind LLM writers produced all 544 Russian sentences. Surface features do not separate $C$ from $X$ (balanced accuracy 0.49 to 0.53).

### B. Systems

Every system maps a sentence $x$ and the gold tables $T_d$ of its paper to {consistent, contradicts, abstain}. Gold tables are given to all systems, so we evaluate claim checking, not PDF extraction. Fig. 1 shows the three systems on identical inputs.

![Fig. 1. Architecture](fig0_architecture.png)  
*Fig. 1. Systems compared on identical inputs. In the proposed verifier ($S_3$) the language model only parses; deterministic components decide, and the verdict carries the matched cell.*

**Direct judge ($S_2$).** The model reads $x$, the linearised tables that contain the target analyte and a JSON list of all rows of that analyte, fills a frozen checklist (citation, norm, years in the sentence and in the tables, water body present) and outputs a verdict. The rows are selected with the gold analyte of the item, so the judge receives correct retrieval for free; this favours $S_2$. The prompt states the unit conversions (mg/L, µg, g) but asks for no explicit arithmetic.

**Neuro-symbolic verifier ($S_3$).** The model sees no table. It returns a tuple $\hat c$ = (analyte, values, unit, kind, water body, site, years, norm/citation/comparison flags). A deterministic linker maps the analyte to an ontology identifier, converts the unit, and selects the cells $M$ that match water body, site and period. With $v'$ the claim value in table units and $\epsilon$ the tolerance of printed precision,

$$V(\hat c, T_d) = \begin{cases} \text{abstain}, & \text{flag}_{\text{norm}} \lor \text{flag}_{\text{cit}} \lor \text{out-of-scope} \lor M = \emptyset, \\ \text{consistent}, & \exists v_c \in M:\ |v_c - v'| \le \epsilon(v_c), \\ \text{contradicts}, & \text{otherwise.} \end{cases} \tag{1}$$

Every verdict carries the coordinates of the matched cell (paper, table, row, column). The procedure for one claim is:

**Algorithm 1. Neuro-symbolic verification of one claim.**
1. $\hat c \leftarrow \text{Parse}_\theta(x)$ (LLM, no table access); if parsing fails, return abstain.
2. If $\hat c$ has a norm, citation or other-object flag, return abstain.
3. $a \leftarrow$ ontology identifier of the analyte; if unmapped, return abstain.
4. $v' \leftarrow \alpha(u) \cdot v$, converting the claim unit $u$ to the table unit; if not convertible, return abstain.
5. $M \leftarrow$ cells of $T_d$ with analyte $a$ matching water body, site and period of $\hat c$; if the claim years lie outside the table periods or $M = \emptyset$, return abstain.
6. If some $v_c \in M$ satisfies $|v_c - v'| \le \epsilon(v_c)$, return (consistent, $v_c$); otherwise return (contradicts, nearest $v_c$).

**Baselines.** $S_1$ replaces the parser with a regular-expression extractor (50-substance dictionary, norm/citation/year filters). $S_{1g}$ adds the two DEV-tuned rules of $S_3$ (far values become contradictions when the analyte is resolved; rounding to printed precision counts as consistent). Both are reference points rather than held-out baselines: the dictionary and filters were developed earlier on the whole corpus, including the TEST papers, and $S_{1g}$ was assembled after the first TEST scoring.

### C. Protocol

The original protocol (prompts, item hashes, writer brief, metrics) was frozen before any system was run and recorded with SHA-256 hashes in the repository; TEST was scored once. The extension reported here (more models, confidence, fine-tuning) was frozen in the same way before any new TEST prediction; all thresholds and hyper-parameters were chosen on DEV. Neither protocol was deposited in an external registry.

**Models.** Seven local GGUF models ran with llama.cpp at temperature 0, seed 42 and a 32,768-token context on one 16 GB GPU: Qwen3-1.7B/4B/8B and Qwen3-VL-8B in 8-bit, and Qwen2.5-7B, Gemma-3-12B and Qwen3-14B in 4-bit quantization. Each model served as $S_2$ and as the parser of $S_3$ with identical prompts; the reasoning (thinking) mode was switched off for all models. Qwen2.5-7B was available only as a 4-bit file, so for it model generation and quantization are confounded; a paired 8-bit versus 4-bit control was run for the 4B and 8B models. Unless stated otherwise, the 8B anchor is Qwen3-VL-8B used in text-only mode, the model of the original frozen runs; the judge and verifier labelled 8B below refer to it.

**Selective prediction.** Judge confidence is $s(x) = \max(p_{\text{cons}}, p_{\text{contra}})$ from the verdict-token log-probabilities. Items on which the judge itself answers abstain count as abstentions. Distractors are not gated: the judge's verdicts on $D$ are unchanged, and its false alarms on $D$ are those of Table I. On the 320 $C \cup X$ items we report the area under the risk–coverage curve in excess of an oracle (E-AURC) [12], 10-bin ECE [13] and, at the hybrid's coverage, recall and false alarms of the gated judge.

**Fine-tuning.** Rank-16 LoRA ($\alpha$ = 32, dropout 0.05, 3 epochs, learning rate $2\cdot10^{-4}$) was trained for Qwen3-0.6B and Qwen3-1.7B on 3,200 synthetic parser examples generated from non-TEST tables. Fine-tuning and zero-shot rows of Table III ran in PyTorch (bfloat16) rather than llama.cpp. A leak check found zero overlap with the 10 TEST-assigned papers, their 1,577 measurement identifiers and 820 sentences (the 410 TEST sentences and their 410 template renderings). Ablations use 25 and 50 percent of the data and a variant without distractor examples.

**Metrics.** The two primary metrics, both fixed in the frozen protocol, are recall on $X$ (the share of corrupted claims flagged as contradicts: what a reviewer gains) and false alarms on $C \cup D$ (the share of correct or out-of-scope claims flagged as contradicts: what a reviewer pays, since each flag is checked by hand). We report false alarms on $C$ (FAR) and on $D$ separately, because they fail for different reasons. Strict accuracy (consistent for $C$, contradicts for $X$, abstain for $D$) is secondary: it rewards a system that never abstains and hides the split between missed errors and false alarms. Abstention shares are reported next to recall, since a verifier can buy a low FAR by abstaining. For RQ2 we use E-AURC, which summarises risk over all coverage levels, and ECE, which measures whether confidence matches accuracy; both depend on the binning and on the item mix. For RQ3 we also report the share of fully correct parses, an intermediate metric that need not translate into better verdicts.

**Statistics.** All metrics are reported with 95 percent percentile bootstrap intervals that resample documents (2,000 iterations, seed 20261112), because items of one paper are not independent. Paired comparisons on identical items use the exact McNemar test [25] with Holm correction within each primary family.

**Reproducibility.** Inference used llama.cpp build b12282 (CUDA 12.4) on an NVIDIA RTX 4060 Ti (16 GB) with a Xeon E5-2683 v4 CPU and 64 GB RAM. Fine-tuning used Python 3.12.14, PyTorch 2.15.0 (CUDA 13.2) and Transformers 5.22.1, with our own LoRA module on 196 linear layers (10.1M trainable parameters, 1.7 percent of Qwen3-0.6B; 17.4M for Qwen3-1.7B), batch size 4 with 4 accumulation steps and seed 42; training took 1.8 h (0.6B) and 2.5 h (1.7B). Median latency per claim at 8-bit was 2.44 s (judge) and 2.25 s (parser) for the 4B model and 3.81 s and 3.78 s for the 8B model; the symbolic checks add negligible time. Code, prompts, data splits, predictions and the scripts that recompute every table are in the accompanying repository.

## IV. Results

### A. Scale: Judges Are Unstable, the Verifier Is Not

Table I and Fig. 2 give TEST results for all seven models. As judges, small and cross-family models mostly fail to flag corrupted claims (0.0 percent recall at 1.7B, 6.2 percent for Qwen2.5-7B, 30.0 percent for Gemma-3-12B); all of them trail their $S_3$ counterparts by 31.9 to 71.9 points (Holm $p \le 7.6\cdot10^{-7}$). At 8B the judges reach 60.0 to 70.0 percent recall but raise false alarms: 8.1 percent on $C$ and 16.7 percent on $D$ for Qwen3-8B, and 15.6 percent on $C$ for Qwen3-VL-8B (Holm $p = 5.2\cdot10^{-4}$ and $1.2\cdot10^{-3}$ for false alarms on $C \cup D$ against $S_3$). The 14B judge is the most balanced (62.5 percent recall, 4.4 percent FAR) but detects only 2 of 44 unit slips.

As parsers, the same seven models keep $S_3$ within 68.8 to 73.8 percent recall, 2.5 to 3.1 percent FAR and 0.0 to 2.2 percent false alarms on $D$, and catch 75.0 to 84.1 percent of unit slips; no parser differs significantly from the 8B anchor. Quantization shows the same asymmetry: moving the 4B judge from 8-bit to 4-bit raises its false alarms on $C \cup D$ by 2.8 points ($p$ = 0.039) and the 8B judge's false alarms on $D$ from 16.7 to 25.6 percent, while $S_3$ verdicts stay identical on 99.0 percent (4B) and 97.3 percent (8B) of items.

**TABLE I. TEST results by model (410 items, 8 papers). Recall on $X$ / FAR on $C$ / false alarms on $D$ / unit slips detected, in percent. Last row: $S_1$ in the judge columns, $S_{1g}$ in the verifier columns (†: reference point, dictionary developed on the whole corpus including TEST papers; Section III-B).**

| Model | Quant. | $S_2$ Rec $X$ | $S_2$ FAR $C$ | $S_2$ FA $D$ | $S_2$ Unit | $S_3$ Rec $X$ | $S_3$ FAR $C$ | $S_3$ FA $D$ | $S_3$ Unit |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | 8-bit | 0.0 | 0.0 | 10.0 | 0.0 | 71.9 | 3.1 | 2.2 | 75.0 |
| Qwen3-4B | 8-bit | 36.9 | 5.0 | 6.7 | 0.0 | 68.8 | 3.1 | 0.0 | 77.3 |
| Qwen2.5-7B | 4-bit | 6.2 | 1.2 | 0.0 | 0.0 | 70.0 | 2.5 | 2.2 | 84.1 |
| Qwen3-8B | 8-bit | 60.0 | 8.1 | 16.7 | 2.3 | 69.4 | 3.1 | 0.0 | 77.3 |
| Qwen3-VL-8B | 8-bit | 70.0 | 15.6 | 2.2 | 25.0 | 71.2 | 3.1 | 0.0 | 79.5 |
| Gemma-3-12B | 4-bit | 30.0 | 1.2 | 3.3 | 0.0 | 71.2 | 3.1 | 0.0 | 79.5 |
| Qwen3-14B | 4-bit | 62.5 | 4.4 | 7.8 | 4.5 | 73.8 | 3.1 | 0.0 | 79.5 |
| Regex $S_1$ / Regex+rules $S_{1g}$ † | — | 56.2 | 5.0 | 30.0 | 2.3 | 78.8 | 3.1 | 11.1 | 84.1 |


![Fig. 2. Scaling](fig1_scaling.png)  
*Fig. 2. TEST recall on corrupted claims (a) and false-alarm rate on consistent claims (b) across seven models, with 95 percent document-level bootstrap intervals. Orange: direct judge; light blue: neuro-symbolic verifier under the frozen protocol; dark blue: the same parses re-scored with the post-hoc normalized linker (diagnostic only, Section IV-E).*

The verifier is not uniformly better. The judge's strict accuracy is higher for Qwen3-VL-8B (81.7 versus 76.1 percent) because the verifier abstains on 26.9 percent of corrupted and 29.4 percent of consistent items, and the regular-expression extractor with the same deterministic rules ($S_{1g}$) reaches higher recall than the 8B verifier (78.8 versus 71.2 percent, $p$ = 0.0018) at the price of 11.1 percent false alarms on distractors; part of this recall reflects a dictionary built with knowledge of the TEST papers.

### B. Calibration: Confidence Gating Does Not Match Symbolic Abstention

Could the judge simply abstain when unsure? On in-scope claims, Table II and Fig. 3 say no. All judges are overconfident (ECE 0.197 to 0.493). Their confidence does separate false alarms from correct answers within $C$ (AUROC 0.84 to 1.00; for Qwen2.5-7B and Gemma-3-12B it rests on only two false alarms each), so gating removes false alarms. But judges are least confident on corrupted claims, so gating discards true contradictions first. At the coverage of the 8B verifier (230 of 320 $C \cup X$ items, 71.9 percent), judge recall drops to 56.9 percent for Qwen3-VL-8B, 44.4 for Qwen3-14B, 31.9 for Qwen3-8B and 10.6 for Gemma-3-12B, against 71.2 percent for the verifier (McNemar on shared contradictions: 1 versus 17, $p = 1.4\cdot10^{-4}$ for the best judge). A threshold fixed on DEV also fails to transfer: on TEST it yields 82.5 to 90.0 percent coverage instead of 71.9 for six of the seven models.

**TABLE II. Selective prediction on TEST $C \cup X$ ($n$ = 320). Judge gated at the verifier's coverage (71.9 percent). AUROC: separation of false alarms within $C$ (Qwen3-1.7B has none).**

| Judge | Rec $X$ at matched coverage [CI] | FAR among answered $C$ | E-AURC | ECE | AUROC on $C$ |
|---|---|---|---|---|---|
| Qwen3-1.7B | 0.0 [0.0; 0.0] | 0.0 | 0.233 | 0.493 | — |
| Qwen3-4B | 20.0 [7.7; 34.2] | 3.6 | 0.171 | 0.287 | 0.968 |
| Qwen2.5-7B | 0.0 [0.0; 0.0] | 0.0 | 0.227 | 0.407 | 1.000 |
| Qwen3-8B | 31.9 [19.8; 44.8] | 5.0 | 0.169 | 0.217 | 0.901 |
| Qwen3-VL-8B | 56.9 [45.2; 69.7] | 5.1 | 0.059 | 0.198 | 0.874 |
| Gemma-3-12B | 10.6 [2.2; 22.2] | 0.0 | 0.167 | 0.336 | 0.946 |
| Qwen3-14B | 44.4 [31.2; 58.9] | 2.3 | 0.104 | 0.197 | 0.841 |
| Verifier $S_3$ (Qwen3-VL-8B) | 71.2 [54.7; 87.5] | 4.4 | — | — | — |


![Fig. 3. Risk-coverage](fig2_risk_coverage.png)  
*Fig. 3. (a) Selective risk–coverage of gated judges on TEST $C \cup X$; the diamond marks the Qwen3-VL-8B verifier (71.9 percent coverage, 3.5 percent risk). (b) Reliability diagram (10 bins).*

### C. Fine-Tuning: A 0.6B Parser Matches an 8B Parser

Table III compares parsers inside the same verifier. LoRA doubles the share of fully correct parses of Qwen3-0.6B (31.9 to 65.6 percent) and raises that of Qwen3-1.7B from 52.4 to 69.8 percent, above the prompted 8B parser (53.2 percent). A quarter of the data already gives 69.5 percent. Downstream, the fine-tuned 0.6B parser matches the 8B parser in recall (70.0 versus 71.2 percent, $p$ = 0.85) and in false alarms on $C \cup D$ ($p$ = 1), and it cuts false alarms on distractors from 13.3 percent (zero-shot) to 1.1 percent ($p = 9.8\cdot10^{-4}$), against 11.1 percent for the rule-based extractor ($p = 3.9\cdot10^{-3}$). Removing distractors from the training data doubles false alarms on $D$ (3.3 to 6.7 percent for 1.7B), so the synthetic distractors teach the parser what is out of scope.

Better parsing does not always translate into better verdicts: the 1.7B parser's recall falls from 74.4 percent (zero-shot) to 69.4 percent after fine-tuning, because its more precise site names fail the linker's exact site matching.

**TABLE III. Parsers inside the verifier on TEST (410 items). Rows other than Qwen3-VL-8B ran in PyTorch (bfloat16), so zero-shot Qwen3-1.7B differs from its 8-bit llama.cpp run in Table I (74.4 versus 71.9 percent recall). †: reference point (Section III-B).**

| Parser | Correct parses | Rec $X$ [CI] | FAR $C$ | FA $D$ | Strict acc. |
|---|---|---|---|---|---|
| Qwen3-VL-8B, prompted | 53.2 | 71.2 [54.7; 87.5] | 3.1 | 0.0 | 76.1 |
| Qwen3-0.6B, zero-shot | 31.9 | 53.1 [38.8; 69.8] | 1.9 | 13.3 | 61.5 |
| **Qwen3-0.6B, LoRA** | **65.6** | **70.0 [56.7; 84.2]** | 2.5 | **1.1** | **76.3** |
| Qwen3-1.7B, zero-shot | 52.4 | 74.4 [61.6; 87.8] | 3.1 | 2.2 | 75.6 |
| Qwen3-1.7B, LoRA | 69.8 | 69.4 [57.3; 82.5] | 1.2 | 3.3 | 72.9 |
| Qwen3-1.7B, LoRA, 25 % data | 69.5 | 66.9 [53.8; 80.0] | 1.2 | 2.2 | 72.2 |
| Qwen3-1.7B, LoRA, no distractors | 62.0 | 70.6 [60.4; 82.7] | 1.2 | 6.7 | 73.2 |
| Regex + rules ($S_{1g}$) † | — | 78.8 [65.1; 91.2] | 3.1 | 11.1 | 78.8 |


### D. Comparison with Prior Work and Trade-offs

Published numbers are not directly comparable with ours: the datasets, claim types and label sets differ, so we compare patterns rather than scores. First, SciTabAlign reports correct verdicts grounded in the wrong cells for up to 88 percent of claims [2]; our 8B judge shows the same symptom in another form, flagging 15.6 percent of correct claims, while the verifier's verdicts point to a specific cell that a reviewer can open. Second, the SciTab error audit attributes about half of program-execution errors to grounding [6]; in our verifier, too, the residual errors are linking errors rather than language errors (Section IV-E). Third, on PRISMM-Bench even large multimodal models stay between 27.8 and 53.9 percent accuracy on real inconsistencies [8], which matches the instability of our local judges (0.0 to 70.0 percent recall) and argues against relying on a judge alone. Fourth, statcheck shows that deterministic recomputation scales to whole literatures [9]; our verifier extends this idea from test statistics in text to tables with physical units, with the language model used only for parsing.

The trade-offs are clear. The verifier buys low false alarms with abstention (about 27 to 29 percent of $C$ and $X$ items), whereas the judge always answers. The 0.6B LoRA parser gives the quality of the 8B parser with about 13 times fewer parameters, at the cost of a one-off training run of under two hours on one consumer GPU.

### E. Where the Remaining Errors Are (Post-hoc Diagnostic)

Since recall is flat across parsers from 0.6B to 14B, the bottleneck should lie after the parser. The verifier's abstentions on TEST trace to the linker: analytes without cells in the paper, unmatched site names, claims stated as upper or lower bounds, and units outside the mass-concentration family. After TEST scoring we re-scored the same cached parses with a linker that adds unit families, compound analyte aliases and decoupled water-body and site matching. All seven parsers then reach 88.1 to 91.9 percent recall at unchanged FAR, and the rule-based extractor reaches 82.5 percent. Because this linker was written after seeing TEST errors, we treat it as a diagnostic, not as a result; its prospective validation on new papers is left to the journal version.

## V. Threats to Validity

**Synthetic sentences.** All sentences were written by LLMs blind to labels and may differ from authors' wording; preliminary checks on real paper prose give substantially lower recall for all systems, mainly because real sentences pack several values, sites and years into one clause. **Perfect tables.** Systems receive gold tables; extractors we tested recover only 20.4 to 33.3 percent of these cells without gold-aligned grids. **Sample.** TEST has eight papers, so intervals are wide (the 8B verifier's recall spans 54.7 to 87.5 percent). **Frozen protocol.** Both protocols were frozen with hashes in the repository, not deposited in an external registry; the extension was frozen after the original TEST had been scored once. **Baselines.** The rule-based filters were developed earlier on documents now in TEST, and $S_{1g}$ was assembled after the first scoring. **Models and prompting.** Only local models up to 14B were tested, larger ones in 4-bit; Qwen2.5-7B only in 4-bit. Judges ran without a reasoning mode and without an explicit unit-conversion step, which may understate their detection of unit slips; proprietary judges may behave differently. **Domain.** All papers are Kazakhstan hydrochemistry papers.

## VI. Conclusion

Across seven open-weight models, direct LLM judges of numeric claims are unstable with scale, family and quantization: small judges miss most contradictions, and the stronger ones raise false alarms and miss unit slips. Confidence-based abstention does not fix this, because judges are least confident exactly on contradictions. A neuro-symbolic design in which the model only parses is stable across all seven models, and a leak-free LoRA-tuned 0.6B parser is enough to match an 8B parser while suppressing alarms on out-of-scope numbers. For reviewer-facing tools we recommend small fine-tuned parsers with symbolic checks, with abstention reported next to recall and false alarms. Next we test the revised linker prospectively on new papers in Russian, Kazakh and English and train paragraph-level claim extraction for real prose.

## Acknowledgment

AI-based tools (LLM assistants, including Anthropic Claude) were used under the authors' supervision for software development, manuscript drafting and data pre-annotation. All gold values, adjudications and the final text were verified by the authors, who take full responsibility for the content.

## References

[1] L. Zheng et al., "Judging LLM-as-a-judge with MT-Bench and Chatbot Arena," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 36, 2023, pp. 46595–46623, doi: 10.52202/075280-2020.

[2] X. Ho, S. Kumar, Y.-A. Wu, F. Boudin, A. Takasu, and A. Aizawa, "Table-text alignment: Explaining claim verification against tables in scientific papers," in *Findings Assoc. Comput. Linguist.: EMNLP 2025*, 2025, pp. 2509–2517, doi: 10.18653/v1/2025.findings-emnlp.135.

[3] L. Pan, X. Wu, X. Lu, A. T. Luu, W. Y. Wang, M.-Y. Kan, and P. Nakov, "Fact-checking complex claims with program-guided reasoning," in *Proc. 61st Annu. Meeting Assoc. Comput. Linguist. (ACL)*, vol. 1, 2023, pp. 6981–7004, doi: 10.18653/v1/2023.acl-long.386.

[4] Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017, pp. 4878–4887, doi: 10.48550/arXiv.1705.08500.

[5] E. J. Hu et al., "LoRA: Low-rank adaptation of large language models," in *Proc. 10th Int. Conf. Learn. Representations (ICLR)*, 2022, doi: 10.48550/arXiv.2106.09685.

[6] X. Lu, L. Pan, Q. Liu, P. Nakov, and M.-Y. Kan, "SCITAB: A challenging benchmark for compositional reasoning and claim verification on scientific tables," in *Proc. 2023 Conf. Empirical Methods Nat. Lang. Process. (EMNLP)*, 2023, pp. 7787–7813, doi: 10.18653/v1/2023.emnlp-main.483.

[7] X. Ho et al., "SciClaimEval: Cross-modal claim verification in scientific papers," in *Proc. 15th Lang. Resour. Eval. Conf. (LREC)*, 2026, pp. 11060–11071, doi: 10.63317/4ap9rg2gnwmf.

[8] L. Selch et al., "PRISMM-Bench: A benchmark of peer-review grounded multimodal inconsistencies," in *Proc. 14th Int. Conf. Learn. Representations (ICLR)*, 2026, doi: 10.48550/arXiv.2510.16505.

[9] M. B. Nuijten, C. H. J. Hartgerink, M. A. L. M. van Assen, S. Epskamp, and J. M. Wicherts, "The prevalence of statistical reporting errors in psychology (1985–2013)," *Behav. Res. Methods*, vol. 48, no. 4, pp. 1205–1226, 2016, doi: 10.3758/s13428-015-0664-2.

[10] S. Pan, L. Luo, Y. Wang, C. Chen, J. Wang, and X. Wu, "Unifying large language models and knowledge graphs: A roadmap," *IEEE Trans. Knowl. Data Eng.*, vol. 36, no. 7, pp. 3580–3599, Jul. 2024, doi: 10.1109/TKDE.2024.3352100.

[11] A. Hogan et al., "Knowledge graphs," *ACM Comput. Surv.*, vol. 54, no. 4, Art. no. 71, pp. 1–37, 2021, doi: 10.1145/3447772.

[12] Y. Geifman, G. Uziel, and R. El-Yaniv, "Bias-reduced uncertainty estimation for deep neural classifiers," in *Proc. 7th Int. Conf. Learn. Representations (ICLR)*, 2019, doi: 10.48550/arXiv.1805.08206.

[13] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 70, 2017, pp. 1321–1330, doi: 10.48550/arXiv.1706.04599.

[14] M. Xiong et al., "Can LLMs express their uncertainty? An empirical evaluation of confidence elicitation in LLMs," in *Proc. 12th Int. Conf. Learn. Representations (ICLR)*, 2024, doi: 10.48550/arXiv.2306.13063.

[15] Qwen Team, "Qwen3 technical report," arXiv:2505.09388, 2025, doi: 10.48550/arXiv.2505.09388.

[16] Qwen Team, "Qwen2.5 technical report," arXiv:2412.15115, 2024, doi: 10.48550/arXiv.2412.15115.

[17] Gemma Team, Google DeepMind, "Gemma 3 technical report," arXiv:2503.19786, 2025, doi: 10.48550/arXiv.2503.19786.

[18] M. Soric, C. Gracianne, I. Manolescu, and P. Senellart, "Benchmarking table extraction from heterogeneous scientific PDF documents," in *Proc. 32nd ACM SIGKDD Conf. Knowl. Discov. Data Min. (KDD '26)*, 2026, pp. 9813–9823, doi: 10.1145/3770855.3817462.

[19] A. Haller et al., "The modular SSN ontology: A joint W3C and OGC standard specifying the semantics of sensors, observations, sampling, and actuation," *Semantic Web*, vol. 10, no. 1, pp. 9–32, 2019, doi: 10.3233/SW-180320.

[20] L. A. Sprague, G. P. Oelsner, and D. M. Argue, "Challenges with secondary use of multi-source water-quality data in the United States," *Water Res.*, vol. 110, pp. 252–261, Mar. 2017, doi: 10.1016/j.watres.2016.12.024.

[21] A. S. Lippolis, G. Lodi, and A. G. Nuzzolese, "The Water Health Open Knowledge Graph," *Sci. Data*, vol. 12, Art. no. 274, 2025, doi: 10.1038/s41597-025-04537-4.

[22] H. Virro, G. Amatulli, A. Kmoch, L. Shen, and E. Uuemaa, "GRQA: Global River Water Quality Archive," *Earth Syst. Sci. Data*, vol. 13, no. 12, pp. 5483–5507, 2021, doi: 10.5194/essd-13-5483-2021.

[23] P. Ebeling et al., "QUADICA: water QUAlity, DIscharge and Catchment Attributes for large-sample studies in Germany," *Earth Syst. Sci. Data*, vol. 14, no. 8, pp. 3715–3741, 2022, doi: 10.5194/essd-14-3715-2022.

[24] N. S. Salikova, J. Rodrigo-Ilarri, K. K. Alimova, and M.-E. Rodrigo-Clavero, "Analysis of the water quality of the Ishim River within the Akmola region (Kazakhstan) using hydrochemical indicators," *Water*, vol. 13, no. 9, Art. no. 1243, 2021, doi: 10.3390/w13091243.

[25] R. Dror, G. Baumer, S. Shlomov, and R. Reichart, "The hitchhiker's guide to testing statistical significance in natural language processing," in *Proc. 56th Annu. Meeting Assoc. Comput. Linguist. (ACL)*, 2018, pp. 1383–1392, doi: 10.18653/v1/P18-1128.
