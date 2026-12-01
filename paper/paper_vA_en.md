# LLM Judges Versus Neuro-Symbolic Verification of Numeric Claims Against Scientific Tables: Scale, Calibration, and Small-Parser Fine-Tuning

**I. D. Korlyakov**, L. N. Gumilyov Eurasian National University, Astana, Kazakhstan | ilia.korlyakov@gmail.com, ORCID 0009-0008-2099-1661  
**A. A. Sharipbay**, L. N. Gumilyov Eurasian National University, Astana, Kazakhstan | -  

---

## Abstract

Numeric statements in scientific papers sometimes contradict the paper's own tables. We compare two ways of checking them with open-weight language models: a direct LLM judge, and a neuro-symbolic verifier in which the model only parses the claim while deterministic rules check units, scope and values and return the matched table cell. On a paired benchmark of 410 test claims from eight papers with human-verified tables, under a protocol frozen before testing, seven models from 1.7B to 14B parameters are run in both roles. As judges the models are unstable: recall on corrupted claims ranges from 0 to 70 percent, and the most sensitive judge flags 15.6 percent of correct claims. As parsers the same models keep the verifier at 69 to 74 percent recall with about 3 percent false alarms. Gating judges by confidence does not close the gap, because judges are least confident on true contradictions. A LoRA-tuned 0.6B parser is non-inferior to an 8B parser: the 95 percent interval of the paired recall difference excludes a deficit larger than 7.4 points, and false alarms on out-of-scope numbers fall from 13.3 to 1.1 percent. On 163 real sentences from nine unseen papers, labelled by the author blind to system outputs, all systems are far weaker, but the ranking holds: the 8B and 14B judges miss all 27 real contradictions, while the fine-tuned 0.6B verifier finds 8.

**Index Terms** — claim verification, LLM-as-a-judge, neuro-symbolic AI, selective prediction, calibration, LoRA, scientific tables.

## I. Introduction

Peer review rarely recomputes the numbers in a paper. When the text and the tables of the same paper disagree, readers who reuse the values cannot tell which one is right. In Kazakhstan hydrochemistry papers we found such cases, each confirmed on the page images: a chemical oxygen demand of 82.3 mg/dm³ in the text against 54.842 in the paper's own table; a nitrite value attributed to the wrong river; a mean mineralisation of 541.5 against 557.5.

LLM-as-a-judge is the obvious tool for automating this check, but judges show position and verbosity biases [1], and on scientific tables an LLM can reach the right verdict while pointing at the wrong cells [2]. For a reviewer a false alarm is expensive, since every flag is checked by hand. An alternative is to let the model only translate language into structure and leave the decision to a deterministic program, as in program-guided fact checking [3]. It is not known whether the gap between the two designs closes with model size, whether selective prediction [4] can replace symbolic checks, or whether a small fine-tuned parser [5] is enough. We ask:
- **RQ1 (scale).** Does the gap in detection and false alarms between a direct judge and a neuro-symbolic verifier close as the model grows, within one family and across families and quantization levels?
- **RQ2 (selective prediction).** On in-scope claims, can a judge that abstains on low confidence match, at equal coverage, a verifier whose abstentions come from symbolic checks?
- **RQ3 (fine-tuning).** Since the verifier needs the model only to parse, can a parser several times smaller, fine-tuned for this one task, replace the prompted general-purpose parser inside the verifier?

Our contributions are:
1. A paired comparison over seven open-weight models: changing the parser moves the verifier's recall by at most 5 points, changing the judge moves the judge's recall by 70 points.
2. A matched-coverage analysis: at the verifier's coverage the best confidence-gated judge detects 56.9 percent of corrupted claims against 71.2 percent for the verifier ($p = 1.4\cdot10^{-4}$).
3. A leak-free LoRA study: a 0.6B parser is non-inferior to an 8B parser (paired recall difference −1.2 points, 95 percent CI −7.4 to +3.9) and cuts false alarms on out-of-scope numbers from 13.3 to 1.1 percent.
4. A check on 163 real sentences from nine unseen papers with 27 real text–table contradictions: recall falls to at most 29.6 percent for every system, and the judges' falls to 0 to 11.1 percent.

## II. Related Work

**Claim verification against tables.** SciTab moved table fact verification to scientific tables; about half of its program-execution errors were grounding errors [6]. SciTabAlign found correct verdicts with evidence cells that do not match the human rationale for up to 88 percent of claims [2]. SciClaimEval builds refuted claims by modifying evidence tables and figures [7]; on PRISMM-Bench 21 multimodal models reached 27.8 to 53.9 percent accuracy on reviewer-flagged inconsistencies [8]. statcheck showed that deterministic recomputation can audit a literature at scale [9], but it reads test statistics in text, not tables with physical units. None of these works compares, on identical items, an LLM judge with a verifier that abstains on out-of-scope numbers such as norms and citations.

**Neuro-symbolic integration.** Our design is an instance of LLM-augmented knowledge graphs [10]: the model maps language to structure, and decisions are taken over a graph of observations [11] with cell-level provenance, following the observation pattern of SSN/SOSA [19].

**Selective prediction, calibration and adaptation.** Selective classification trades coverage for risk [4] and is summarised by the excess area under the risk–coverage curve [12]; expected calibration error measures confidence quality [13], and LLMs remain overconfident about their own certainty [14]. LoRA adapts compact models at low cost [5]; we use Qwen3 [15], Qwen2.5 [16] and Gemma 3 [17].

**Data context.** Table extraction from scientific PDFs remains hard [18], and water-quality compilations reuse published values with incomplete metadata [20]–[23]; regional studies such as [24] are typical sources of such tables.

## III. Methodology

### A. Research Design and Hypotheses

The study is a paired experiment: every system answers the same items, so differences are attributed to the system and not to the sample. The main factor is the design (direct judge $S_2$ versus neuro-symbolic verifier $S_3$); it is crossed with model size, model family and quantization by running every model in both roles with identical prompts.

**Model selection.** The model grid was fixed in the frozen protocol (Section III-D) before any new test prediction. Four criteria defined it. (i) Open weights, so that every run can be repeated without changes of a hosted API. (ii) The deployment setting of a reviewer tool, one 16 GB consumer GPU: 14B is the largest model that fits at 4-bit, which sets the upper end of the range. (iii) Separation of factors: one family over an order of magnitude of size (Qwen3 1.7B, 4B, 8B, 14B), two other families of similar size (Qwen2.5-7B, Gemma-3-12B), Qwen3-VL-8B as the model of the original runs, and 8-bit versus 4-bit copies of the 4B and 8B models for quantization. (iv) For fine-tuning, the reference is the parser of the original runs (Qwen3-VL-8B), and the candidates are the two smallest Qwen3 models, 0.6B and 1.7B, which are 5 to 13 times smaller and can be LoRA-trained on the same GPU in a few hours.

**Hypotheses** (as stated in the frozen protocol):
- **H1.** The judges' false alarms on $C \cup D$ stay above or comparable to the verifier's across size and family, or fall only for the largest models; replacing the verifier's parser changes recall and false alarms less than replacing the judge.
- **H2.** The protocol fixed the test rather than a direction: whether judge confidence separates false alarms from correct answers (AUROC), and whether a gated judge reaches the verifier's recall at the verifier's coverage.
- **H3.** A LoRA-tuned parser of at most 1.7B raises recall over a zero-shot parser of the same size and over the prompted 8B parser, lowers the verifier's abstention below 27–29 percent and keeps false alarms on $D$ near zero.

### B. Systems

Every system maps a sentence $x$ and the gold tables $T_d$ of its paper to {consistent, contradicts, abstain} (Fig. 1). Gold tables are given to all systems, so we evaluate claim checking, not PDF extraction.

![Fig. 1. Architecture](fig0_architecture.png)  
*Fig. 1. Systems compared on identical inputs. In the proposed verifier ($S_3$) the language model only parses; deterministic components decide, and the verdict carries the matched cell.*

**Direct judge ($S_2$).** The model reads $x$, the linearised tables that contain the target analyte and a JSON list of all rows of that analyte, fills a frozen checklist (citation, norm, years, water body) and outputs a verdict. Rows are selected with the gold analyte, so the judge receives correct retrieval for free, which favours $S_2$. The prompt states the unit conversions but asks for no explicit arithmetic.

**Neuro-symbolic verifier ($S_3$).** The model sees no table. It returns a tuple $\hat c$ = (analyte, values, unit, kind, water body, site, years, norm/citation/comparison flags). A deterministic linker maps the analyte to an ontology identifier, converts the unit and selects the cells $M$ that match water body, site and period. With $v'$ the claim value in table units and $\epsilon$ the tolerance of printed precision,

$$V(\hat c, T_d) = \begin{cases} \text{abstain}, & \text{flag}_{\text{norm}} \lor \text{flag}_{\text{cit}} \lor \text{out-of-scope} \lor M = \emptyset, \\ \text{consistent}, & \exists v_c \in M:\ |v_c - v'| \le \epsilon(v_c), \\ \text{contradicts}, & \text{otherwise.} \end{cases} \tag{1}$$

**Algorithm 1. Neuro-symbolic verification of one claim.**
1. $\hat c \leftarrow \text{Parse}_\theta(x)$ (LLM, no table access); if parsing fails, return abstain.
2. If $\hat c$ has a norm, citation or other-object flag, return abstain.
3. $a \leftarrow$ ontology identifier of the analyte; if unmapped, return abstain.
4. $v' \leftarrow \alpha(u) \cdot v$, converting the claim unit $u$ to the table unit; if not convertible, return abstain.
5. $M \leftarrow$ cells of $T_d$ with analyte $a$ matching water body, site and period of $\hat c$; if the claim years lie outside the table periods or $M = \emptyset$, return abstain.
6. If some $v_c \in M$ satisfies $|v_c - v'| \le \epsilon(v_c)$, return (consistent, $v_c$); otherwise return (contradicts, nearest $v_c$).

**Baselines.** $S_1$ replaces the parser with a regular-expression extractor (50-substance dictionary, norm/citation/year filters); $S_{1g}$ adds the two DEV-tuned rules of $S_3$. Both are reference points (†), not held-out baselines: the dictionary was developed on the whole corpus, including the TEST papers.

### C. Evaluation

**Metrics.** The two primary metrics, fixed in the protocol, are recall on $X$ (corrupted claims flagged as contradicts: what a reviewer gains) and false alarms on $C \cup D$ (correct or out-of-scope claims flagged: what a reviewer pays, since each flag is checked by hand). False alarms on $C$ (FAR) and on $D$ are reported separately; strict accuracy is secondary, because it rewards a system that never abstains.

**Statistics.** Intervals are 95 percent percentile bootstrap intervals over documents (2,000 resamples, seed 20261112), since items of one paper are not independent. Paired comparisons use the exact McNemar test [25] with Holm correction. A claim that one parser *replaces* another needs more than a non-significant test, so we report the bootstrap interval of the paired difference and the largest deficit it excludes; no margin was fixed in advance.

**Selective prediction.** Judge confidence is $s(x) = \max(p_{\text{cons}}, p_{\text{contra}})$ from verdict-token log-probabilities. On the 320 $C \cup X$ items we report E-AURC [12], 10-bin ECE [13], AUROC of confidence for false alarms within $C$, and recall of the judge gated at the verifier's coverage.

### D. Protocol and Reproducibility

Before any test prediction, prompts, item lists, the writer brief, model files and the analysis plan were fixed and their SHA-256 hashes committed to the repository. A hash is a fingerprint of a file: anyone can recompute it and confirm that nothing was changed after the results were known. TEST was scored once; thresholds and hyper-parameters were chosen on DEV. The protocols were not deposited in an external registry.

Inference used llama.cpp b12282 on an RTX 4060 Ti (16 GB) at temperature 0, seed 42, with the reasoning mode off. LoRA (rank 16, $\alpha$ = 32, 3 epochs, learning rate $2\cdot10^{-4}$) was trained for Qwen3-0.6B and 1.7B in PyTorch on 3,200 synthetic parser examples from non-TEST tables; a leak check found zero overlap with TEST papers, measurement identifiers and sentences. Code, data, predictions and a script that recomputes every number in the tables are in the accompanying repository.

## IV. Benchmark

From 142 Kazakhstan hydrochemistry papers, 2,071 table cells (26 tables, 14 papers) were stored with unit, analyte, water body, site, period and cell coordinates. An LLM pre-annotated them; the author verified every value against page images, and a blind re-annotation of 112 cells reached Cohen's $\kappa$ of 0.96 (analyte) and 0.99 (water body).

Items are split by paper: DEV has 4 papers and 134 items, TEST 8 papers and 410 items (160 consistent $C$, 160 corrupted $X$, 90 distractors $D$). A $C$ item states a printed value or an admissible rounding. An $X$ item multiplies the value by a factor of 1.2 to 10, transposes digits or slips the unit prefix (mg, µg, g; 44 items), and is kept only if no same-analyte cell lies within 5 percent. A $D$ item is a number that is not the paper's measurement (a norm, a citation, another water body, a year outside the table); its target verdict is abstain. Label-blind LLM writers produced the Russian sentences; surface features do not separate $C$ from $X$ (balanced accuracy 0.49 to 0.53).

## V. Results

### A. Scale (RQ1): Judges Are Unstable, the Verifier Is Not

Table I is split by quantization; within each group the best value of each column is in bold. The judge columns vary widely: within 8-bit alone, recall ranges from 0.0 to 70.0 percent, and the model with the highest recall also has the highest FAR. The verifier columns are nearly constant: recall 68.1 to 73.8 percent and FAR 2.5 to 3.1 percent across all nine runs. The 1.7B, 4B, Qwen2.5-7B and Gemma-3-12B judges trail their own verifiers by 31.9 to 71.9 recall points (Holm $p \le 7.6\cdot10^{-7}$), and both 8B judges raise more false alarms on $C \cup D$ than the verifier (Holm $p \le 1.2\cdot10^{-3}$). Quantization affects the judge, not the verifier: at 4-bit the 8B judge's false alarms on $D$ rise from 16.7 to 25.6 percent, while verifier verdicts stay identical on 97 to 99 percent of items. H1 is supported.

**TABLE I. TEST results by model (410 items, 8 papers), percent. Rec: recall on $X$; FAR: false alarms on $C$; FA $D$: false alarms on distractors; Unit: unit slips detected (of 44). Bold: best within the quantization group (not marked when all values are equal). 4-bit copies of Qwen3-4B and 8B are the quantization control. †: reference point, Section III-B.**

| Model | $S_2$ Rec | $S_2$ FAR | $S_2$ FA $D$ | $S_2$ Unit | $S_3$ Rec | $S_3$ FAR | $S_3$ FA $D$ | $S_3$ Unit |
|---|---|---|---|---|---|---|---|---|
| **8-bit** | | | | | | | | |
| Qwen3-1.7B | 0.0 | **0.0** | 10.0 | 0.0 | **71.9** | 3.1 | 2.2 | 75.0 |
| Qwen3-4B | 36.9 | 5.0 | 6.7 | 0.0 | 68.8 | 3.1 | **0.0** | 77.3 |
| Qwen3-8B | 60.0 | 8.1 | 16.7 | 2.3 | 69.4 | 3.1 | **0.0** | 77.3 |
| Qwen3-VL-8B | **70.0** | 15.6 | **2.2** | **25.0** | 71.2 | 3.1 | **0.0** | **79.5** |
| **4-bit** | | | | | | | | |
| Qwen3-4B | 36.2 | 7.5 | 10.0 | 2.3 | 69.4 | 3.1 | **0.0** | 75.0 |
| Qwen2.5-7B | 6.2 | **1.2** | **0.0** | 0.0 | 70.0 | **2.5** | 2.2 | **84.1** |
| Qwen3-8B | 58.1 | 7.5 | 25.6 | 2.3 | 68.1 | **2.5** | **0.0** | 75.0 |
| Gemma-3-12B | 30.0 | **1.2** | 3.3 | 0.0 | 71.2 | 3.1 | **0.0** | 79.5 |
| Qwen3-14B | **62.5** | 4.4 | 7.8 | **4.5** | **73.8** | 3.1 | **0.0** | 79.5 |
| $S_1$ / $S_{1g}$ † | 56.2 | 5.0 | 30.0 | 2.3 | 78.8 | 3.1 | 11.1 | 84.1 |

![Fig. 2. Scaling](fig1_scaling.png)  
*Fig. 2. TEST recall on corrupted claims (a) and false alarms on consistent claims (b) for the seven main runs, with 95 percent document-level bootstrap intervals. Orange: judge; light blue: verifier; dark blue: the same parses re-scored with a linker written after TEST (diagnostic only, Section V-E).*

### B. Calibration (RQ2): Confidence Gating Does Not Replace Symbolic Abstention

Judge confidence does separate false alarms from correct answers within $C$ (AUROC 0.84 to 1.00, Table II), so gating removes false alarms. But every judge is overconfident (ECE 0.20 to 0.49) and least confident on corrupted claims, so gating discards true contradictions first. At the verifier's coverage the best judge keeps 56.9 percent recall against the verifier's 71.2 percent (Fig. 3); a threshold chosen on DEV also fails to transfer to TEST. For H2 the answer is therefore split: confidence ranks errors well, but it cannot match the verifier at equal coverage.

**TABLE II. Selective prediction on TEST $C \cup X$ ($n$ = 320), judges gated at the verifier's coverage (71.9 percent). —: not defined. Qwen3-1.7B raised no false alarm on $C$, so AUROC has no negative class; the verifier gives no confidence score, so the confidence metrics do not apply to it.**

| Judge | Rec $X$ [CI] | FAR answ. $C$ | E-AURC | ECE | AUROC |
|---|---|---|---|---|---|
| Qwen3-1.7B | 0.0 [0.0; 0.0] | 0.0 | 0.233 | 0.493 | — |
| Qwen3-4B | 20.0 [7.7; 34.2] | 3.6 | 0.171 | 0.287 | 0.968 |
| Qwen2.5-7B | 0.0 [0.0; 0.0] | 0.0 | 0.227 | 0.407 | 1.000 |
| Qwen3-8B | 31.9 [19.8; 44.8] | 5.0 | 0.169 | 0.217 | 0.901 |
| Qwen3-VL-8B | 56.9 [45.2; 69.7] | 5.1 | **0.059** | 0.198 | 0.874 |
| Gemma-3-12B | 10.6 [2.2; 22.2] | 0.0 | 0.167 | 0.336 | 0.946 |
| Qwen3-14B | 44.4 [31.2; 58.9] | 2.3 | 0.104 | **0.197** | 0.841 |
| Verifier $S_3$ | **71.2 [54.7; 87.5]** | 4.4 | — | — | — |

![Fig. 3. Risk-coverage](fig2_risk_coverage.png)  
*Fig. 3. (a) Risk–coverage of gated judges on TEST $C \cup X$; the diamond marks the verifier (71.9 percent coverage, 3.5 percent risk). (b) Reliability diagram (10 bins): points below the diagonal mean overconfidence.*

### C. Fine-Tuning (RQ3): A 0.6B Parser Replaces an 8B Parser

Table III compares parsers inside the same verifier; the column Δ gives the paired recall difference to the 8B parser with its 95 percent interval. LoRA lifts the 0.6B parser by 16.9 recall points over its zero-shot version and cuts its false alarms on $D$ from 13.3 to 1.1 percent ($p = 9.8\cdot10^{-4}$); removing distractors from the training data doubles them for the 1.7B parser, so the synthetic distractors teach the parser what is out of scope. Against the 8B parser the 0.6B LoRA parser is non-inferior, not better: the interval excludes a deficit larger than 7.4 points, with 13 times fewer parameters after under two hours of training. The 1.7B LoRA interval is too wide (−16.2 to +8.7) for the same conclusion. H3 is therefore partly supported: the gain over the same-size zero-shot parser holds, the gain over the 8B parser does not, and abstention stays at 28 percent.

**TABLE III. Parsers inside the verifier on TEST (410 items). Δ: recall difference to the Qwen3-VL-8B parser, points [95 percent paired bootstrap CI]. Rows other than Qwen3-VL-8B ran in PyTorch (bfloat16). †: reference point.**

| Parser | Correct parses | Rec $X$ | Δ Rec $X$ [CI] | FAR $C$ | FA $D$ |
|---|---|---|---|---|---|
| Qwen3-VL-8B, prompted | 53.2 | 71.2 | 0 | 3.1 | **0.0** |
| Qwen3-0.6B, zero-shot | 31.9 | 53.1 | −18.1 [−26.9; −8.5] | 1.9 | 13.3 |
| **Qwen3-0.6B, LoRA** | **65.6** | **70.0** | **−1.2 [−7.4; 3.9]** | 2.5 | 1.1 |
| Qwen3-1.7B, zero-shot | 52.4 | 74.4 | 3.1 [−3.1; 9.9] | 3.1 | 2.2 |
| Qwen3-1.7B, LoRA | 69.8 | 69.4 | −1.9 [−16.2; 8.7] | 1.2 | 3.3 |
| Qwen3-1.7B, LoRA, 25 % data | 69.5 | 66.9 | −4.4 [−18.1; 6.5] | 1.2 | 2.2 |
| Qwen3-1.7B, LoRA, no distractors | 62.0 | 70.6 | −0.6 [−15.7; 10.5] | 1.2 | 6.7 |
| Regex + rules ($S_{1g}$) † | — | 78.8 | 7.5 [0.7; 14.6] | 3.1 | 11.1 |

### D. Real Sentences

To test transfer beyond synthetic sentences we use 201 sentences quoted from nine further published papers (five Russian, two Kazakh, two English) outside the benchmark and the fine-tuning data. Every system ran once under a protocol frozen before the run. The first author then checked the tables and labels against page images without seeing any system output (agreement with the pre-annotation in 196 of 201 sentences; 3 left undecided and excluded). Table IV covers the 163 in-domain sentences, which contain 27 real contradictions between a paper's text and its own tables.

Real prose is much harder for every system, yet the ranking of Section V-A holds. The 8B and 14B judges detect none of the 27 contradictions, and the Qwen3-8B judge flags 19.7 percent of correct sentences. The 0.6B LoRA verifier detects 8 (exact McNemar $p$ = 0.008 against the 8B judge) and, with the revised linker frozen before this run, flags 1.4 percent of correct sentences. On the ninth paper, whose analyte lies outside the knowledge base (20 sentences), the verifiers raise no false alarm, whereas the judges flag 20 to 30 percent of correct sentences. Most real contradictions concern value ranges, site rankings or norm exceedances rather than one value, and the 0.6B verifier abstains on 17 of the 27.

**TABLE IV. Real sentences from nine unseen papers: 163 in-domain items (71 $C$, 27 $X$, 65 $D$), author labels. Percent; Rec $X$ with the number detected and a 95 percent bootstrap CI over 8 papers. Rev.: revised linker, frozen before the run. †: reference point.**

| System | Rec $X$ (of 27) [CI] | FAR $C$ | FA $D$ |
|---|---|---|---|
| Judge Qwen3-VL-8B | 0.0 (0) [0.0; 0.0] | **1.4** | 13.8 |
| Judge Qwen3-8B | 11.1 (3) [0.0; 23.8] | 19.7 | 26.2 |
| Judge Qwen3-14B | 0.0 (0) [0.0; 0.0] | 2.8 | **9.2** |
| Verifier, Qwen3-VL-8B | 14.8 (4) [0.0; 25.0] | 7.0 | 18.5 |
| Verifier, Qwen3-14B | 22.2 (6) [0.0; 36.4] | 7.0 | 13.8 |
| Verifier, 0.6B LoRA | **29.6 (8)** [8.3; 41.3] | 7.0 | 15.4 |
| Verifier, 0.6B LoRA, rev. | **29.6 (8)** [0.0; 43.8] | **1.4** | 15.4 |
| Regex + rules ($S_{1g}$) † | 22.2 (6) [0.0; 40.9] | 7.0 | 13.8 |

### E. What the Verifier Buys

The verifier does not find many more errors than the best judge; its value is that it is predictable and cheap to check. Against the most sensitive judge (Qwen3-VL-8B) it raises five times fewer false alarms on correct claims (3.1 versus 15.6 percent), finds three times more unit slips (79.5 versus 25.0 percent), keeps the same quality on every model from 0.6B to 14B, and points each flag to one table cell. It pays with abstention: it declines about 28 percent of $C$ and $X$ items, and its strict accuracy is lower than that judge's (76.1 versus 81.7 percent). The regex extractor with the same rules reaches higher recall (78.8 percent) at 11.1 percent false alarms on distractors, partly because its dictionary was built with knowledge of TEST.

These patterns agree with prior work. SciTabAlign finds correct verdicts grounded in the wrong cells [2], and the SciTab error audit attributes half of the errors to grounding [6]; in our verifier, too, the remaining errors are linking errors, not language errors. A linker written after TEST, re-scoring the same cached parses, lifts all seven parsers to 88 to 92 percent recall at unchanged FAR; because it was built after seeing TEST errors, we treat it as a diagnostic only.

## VI. Threats to Validity

**Synthetic and real sentences.** The main benchmark uses LLM-written sentences. The real set (Section V-D) has only 27 contradictions, so its intervals are wide; its tables were extracted by an LLM from page images and checked by one annotator. **Perfect tables.** Systems receive gold tables; table extractors we tested recover only 20 to 33 percent of these cells. **Sample.** TEST has eight papers, so intervals are wide. **Protocol.** Hashes were committed to the repository, not to an external registry; the extension was frozen after the original TEST had been scored once. **Baselines.** The rule-based dictionary saw TEST papers. **Models.** Only local models up to 14B were tested, without a reasoning mode; Qwen2.5-7B only in 4-bit; proprietary judges may behave differently. **Domain.** All papers are Kazakhstan hydrochemistry papers.

## VII. Conclusion

Across seven open-weight models, direct LLM judges of numeric claims are unstable with scale, family and quantization: small judges miss most contradictions, and the stronger ones raise false alarms and miss unit slips. Confidence-based abstention does not fix this, because judges are least confident exactly on contradictions. A neuro-symbolic design in which the model only parses is stable across all models, and a leak-free LoRA-tuned 0.6B parser is non-inferior to an 8B parser while suppressing alarms on out-of-scope numbers. For reviewer-facing tools we recommend small fine-tuned parsers with symbolic checks, with abstention reported next to recall and false alarms. On real prose every system is still weak, mainly because real claims state ranges, rankings and exceedances rather than one value; claim decomposition for such sentences is our next step.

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
