# LLM Judges vs. Neuro-Symbolic Verification of Numeric Claims Against Scientific Tables

Reproducibility package for the paper *"LLM Judges Versus Neuro-Symbolic Verification of Numeric
Claims Against Scientific Tables: Scale, Calibration, and Small-Parser Fine-Tuning"*
(I. D. Korlyakov, A. A. Sharipbay; L. N. Gumilyov Eurasian National University), submitted to
IEEE DG 2027. The manuscript is in [`paper/`](paper/).

This repository is an export of the authors' thesis repository: it contains the benchmark
data, all system predictions, parser outputs, prompts, configurations and the original
pipeline code, plus a small standard-library package that recomputes every number in the
paper's tables. Paper identifiers are pseudonymised (`D01`–`D12` for the 12 benchmark papers, `R01`–`R09` for the nine papers of the real-sentence set).

## Reproduce the tables (no GPU, about one minute)

```bash
python src/reproduce.py
```

Python 3.10+ only, no third-party packages. The script reads `predictions/` and
`confidence/`, recomputes recall, false-alarm rates, unit-slip detection, strict accuracy,
document-level bootstrap intervals (2,000 resamples, seed 20261112), exact McNemar tests,
risk–coverage (E-AURC), ECE and AUROC, compares every value with the number printed in the
paper, and writes [`results/tables.md`](results/tables.md) and `results/metrics.json`.
It exits with code 1 if any value differs.

`python src/make_xlsx.py` (needs `openpyxl`) then writes `results/Research_Experiments.xlsx`: the verdict of every
system on every TEST item and a comparison table in which every count and rate is an Excel formula (COUNTIFS) over
those verdicts, plus exact McNemar tests as formulas (SUMPRODUCT + BINOMDIST).

| Paper | Recomputed from | Code |
|---|---|---|
| Table I (scale, 7 models × judge/verifier, rule baselines) | `predictions/scaling/`, `predictions/frozen/` | `src/metrics.py: system_metrics` |
| Table II (selective prediction at matched coverage) | `confidence/confidence_*.csv`, `predictions/frozen/pred_hybrid.csv` | `src/metrics.py: selective` |
| Table III (parsers inside the verifier, LoRA) | `predictions/finetune/`, `predictions/frozen/` | `src/metrics.py: system_metrics` |
| Δ column of Table III (paired recall difference to the 8B parser, document bootstrap CI) | `predictions/finetune/`, `predictions/frozen/` | `src/metrics.py: paired_diff` |
| Table IV (real sentences, author labels) | `data/real_sentences.csv`, `predictions/real/` | `src/reproduce.py` |
| p-values quoted in Sections V-A–V-C | same | `src/metrics.py: paired, mcnemar_exact` |
| "Correct parses" column of Table III | `pipeline_outputs/parse_accuracy.csv` (not recomputed: needs the knowledge-base lexicons) | `pipeline/claims_bench_finetune.py` |
| Fig. 1 (architecture) | — | `pipeline/plot_arch_vA.py` (matplotlib) |
| Figs. 2–3 (scale; risk–coverage and confidence vs accuracy) | thesis-repository result files (`results_scaling_test.json`, `selective/`) | `pipeline/plot_vA_results.py` (matplotlib) |

## Contents

| Folder | What |
|---|---|
| `data/` | `labels.csv` (item, split, class C/X/D, corruption type), `slots.csv` (target cell, paper, analyte, site, period), `sentences.csv` (544 Russian claim sentences), `gold_cells.csv` (human-verified table cells of the 12 papers) |
| `predictions/` | verdicts of every system: `frozen/` (original pre-registered runs), `scaling/` (7 models as judge `s2` and as parser `s3`, plus 8-bit vs 4-bit control), `finetune/` (Qwen3-0.6B/1.7B zero-shot and LoRA, ablations), `real/` (real-sentence set, one run under `configs/PREREGISTRATION_v4.md`) |
| `confidence/` | verdict-token probabilities of each judge on DEV and TEST; DEV thresholds |
| `parses/` | raw parser outputs (claim tuples) of every verifier run on TEST |
| `configs/` | frozen prompts with SHA-256 hashes, pre-registrations (original and extension), model list with GGUF hashes, LoRA configuration and training data, leak check; `configs/kb/`: knowledge-base tables read by the linker (analytes with unit conversion factors, water bodies with aliases, multilingual equivalence classes) and the regulatory norm table used for norm distractors |
| `pipeline/` | original pipeline scripts as run in the thesis repository (generation, inference via llama.cpp, verification, fine-tuning, scoring) |
| `pipeline_outputs/` | reports produced by the pipeline, for cross-checking |
| `figures/` | figure sources (PNG + SVG) |

## Benchmark in one paragraph

From 142 Kazakhstan hydrochemistry papers, 2,071 table cells of 14 papers were verified by
the author against page images. Claims are split by paper: DEV (4 papers, 134 items) and
TEST (8 papers, 410 items: 160 consistent, 160 corrupted, 90 out-of-scope distractors).
Corruptions are factor changes, digit transpositions and unit-prefix slips; distractors are
regulatory norms, citations, other water bodies and out-of-table years. Sentences were
written in Russian by LLM writers blind to the labels. The protocol was pre-registered before
any system was run (`configs/PREREGISTRATION.md`); the extension with more models,
confidence and fine-tuning was registered before any new TEST prediction
(`configs/PREREGISTRATION_v3.md`).

## Real sentences

`data/real_sentences.csv` lists 201 sentences quoted from nine further published papers (five Russian, two Kazakh,
two English) with the first author's labels (`consistent`, `contradicts`, `abstain`, or `unsure`, excluded). Every
system ran once on them before the labels were checked; the author checked tables and labels against page images
without seeing system outputs, and the labels were hashed before scoring. The sentence texts are not published here,
because quoting them would identify the papers whose text contradicts their own tables; they are available from the
authors for research use.

## Re-running the models (GPU)

The pipeline scripts in `pipeline/` expect the thesis-repository layout and are provided for
transparency. Inference used llama.cpp build b12282 (CUDA 12.4) on an RTX 4060 Ti (16 GB),
temperature 0, seed 42, context 32,768; the GGUF files and their SHA-256 hashes are listed in
`configs/models.csv` (Hugging Face repositories in column `hf_repo`). LoRA fine-tuning used
Python 3.12, PyTorch 2.15 and Transformers 5.22 with the hyper-parameters in
`configs/finetune/config.json` (rank 16, α 32, 3 epochs, learning rate 2e-4, seed 42).
Exact re-generation of LLM outputs can differ across llama.cpp builds and GPUs; the stored
`predictions/` and `parses/` are the outputs analysed in the paper.

## Limitations

The main benchmark sentences are LLM-written (the real-sentence set has only 27 contradictions); all systems receive gold tables (no PDF extraction); TEST has
eight papers, so intervals are wide; all papers come from one domain. See Section V of the paper.

## AI use

LLM assistants (including Anthropic Claude) were used under the authors' supervision for
software development, manuscript drafting and data pre-annotation; all gold values and the
final text were verified by the authors.
