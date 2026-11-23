# Parser x Linker Ablation (`Strict Linker` vs. `Normalized Linker`, CPU Re-Scoring of Cached TEST Outputs)

Zero GPU runs were executed; all LLM/LoRA rows re-score frozen cached JSON outputs (`scaling/` and `finetune/runs/`).

## 1. TEST (n=410) — `Strict Linker` vs. `Normalized Linker`

| System | Strict Recall X | Strict FAR C | Strict FA D | Strict Acc | Norm Recall X | Norm FAR C | Norm FA D | Norm Acc |
|---|---|---|---|---|---|---|---|---|
| regex_glue | 126/160 (78.8% [65.1; 91.2]) | 3.1% | 11.1% | 323/410 (78.8%) | 132/160 (82.5% [68.3; 93.7]) | 3.1% | 12.2% | 341/410 (83.2%) |
| s3_qwen3-1.7b | 115/160 (71.9% [58.9; 85.4]) | 3.1% | 2.2% | 303/410 (73.9%) | 147/160 (91.9% [84.6; 97.4]) | 2.5% | 2.2% | 383/410 (93.4%) |
| s3_qwen3-4b | 110/160 (68.8% [53.0; 84.0]) | 3.1% | 0.0% | 301/410 (73.4%) | 141/160 (88.1% [81.0; 95.0]) | 2.5% | 0.0% | 372/410 (90.7%) |
| s3_qwen2.5-7b | 112/160 (70.0% [56.8; 84.3]) | 2.5% | 2.2% | 299/410 (72.9%) | 142/160 (88.8% [81.2; 94.4]) | 2.5% | 1.1% | 369/410 (90.0%) |
| s3_qwen3-8b | 111/160 (69.4% [53.7; 84.5]) | 3.1% | 0.0% | 307/410 (74.9%) | 142/160 (88.8% [82.5; 95.0]) | 2.5% | 0.0% | 376/410 (91.7%) |
| s3_qwen3-vl-8b (hybrid) | 114/160 (71.2% [54.6; 87.5]) | 3.1% | 0.0% | 312/410 (76.1%) | 143/160 (89.4% [81.8; 96.5]) | 3.1% | 0.0% | 381/410 (92.9%) |
| s3_gemma3-12b | 114/160 (71.2% [55.4; 87.1]) | 3.1% | 0.0% | 310/410 (75.6%) | 145/160 (90.6% [83.9; 97.0]) | 2.5% | 0.0% | 380/410 (92.7%) |
| s3_qwen3-14b | 118/160 (73.8% [59.6; 87.7]) | 3.1% | 0.0% | 319/410 (77.8%) | 147/160 (91.9% [85.9; 97.5]) | 2.5% | 0.0% | 388/410 (94.6%) |
| s3_qwen3_0.6b_zs | 85/160 (53.1% [38.8; 69.8]) | 1.9% | 13.3% | 252/410 (61.5%) | 114/160 (71.2% [65.1; 76.0]) | 2.5% | 15.6% | 315/410 (76.8%) |
| s3_qwen3_0.6b_lora | 112/160 (70.0% [56.7; 84.2]) | 2.5% | 1.1% | 313/410 (76.3%) | 154/160 (96.2% [93.8; 98.3]) | 3.1% | 1.1% | 396/410 (96.6%) |
| s3_qwen3_1.7b_zs | 119/160 (74.4% [61.6; 87.8]) | 3.1% | 2.2% | 310/410 (75.6%) | 148/160 (92.5% [86.5; 97.4]) | 2.5% | 2.2% | 385/410 (93.9%) |
| s3_qwen3_1.7b_lora_25 | 107/160 (66.9% [53.8; 80.0]) | 1.2% | 2.2% | 296/410 (72.2%) | 150/160 (93.8% [89.2; 97.5]) | 2.5% | 2.2% | 391/410 (95.4%) |
| s3_qwen3_1.7b_lora_50 | 110/160 (68.8% [58.4; 79.6]) | 1.2% | 2.2% | 303/410 (73.9%) | 152/160 (95.0% [91.5; 97.7]) | 1.9% | 2.2% | 390/410 (95.1%) |
| s3_qwen3_1.7b_lora_nodist | 113/160 (70.6% [60.4; 82.7]) | 1.2% | 6.7% | 300/410 (73.2%) | 155/160 (96.9% [93.0; 100.0]) | 2.5% | 7.8% | 390/410 (95.1%) |
| s3_qwen3_1.7b_lora | 111/160 (69.4% [57.3; 82.5]) | 1.2% | 3.3% | 299/410 (72.9%) | 154/160 (96.2% [91.1; 100.0]) | 2.5% | 3.3% | 390/410 (95.1%) |

## 2. Exact McNemar Tests on TEST (`detect_X` n=160 and `strict_correct` n=410)

| A | B | Metric | n | A only | B only | Diff | Exact p |
|---|---|---|---|---|---|---|---|
| s3_qwen3-1.7b [Norm] | s3_qwen3-1.7b [Strict] | detect_X | 160 | 32 | 0 | +20.0 pp | 4.66e-10 |
| s3_qwen3-1.7b [Norm] | regex_glue [Norm] | detect_X | 160 | 22 | 7 | +9.4 pp | 0.00813 |
| s3_qwen3-1.7b [Norm] | regex_glue [Norm] | strict_correct | 410 | 56 | 14 | +10.2 pp | 4.3e-07 |
| s3_qwen3-4b [Norm] | s3_qwen3-4b [Strict] | detect_X | 160 | 31 | 0 | +19.4 pp | 9.31e-10 |
| s3_qwen3-4b [Norm] | regex_glue [Norm] | detect_X | 160 | 13 | 4 | +5.6 pp | 0.049 |
| s3_qwen3-4b [Norm] | regex_glue [Norm] | strict_correct | 410 | 39 | 8 | +7.6 pp | 5.54e-06 |
| s3_qwen2.5-7b [Norm] | s3_qwen2.5-7b [Strict] | detect_X | 160 | 30 | 0 | +18.8 pp | 1.86e-09 |
| s3_qwen2.5-7b [Norm] | regex_glue [Norm] | detect_X | 160 | 23 | 13 | +6.2 pp | 0.132 |
| s3_qwen2.5-7b [Norm] | regex_glue [Norm] | strict_correct | 410 | 56 | 28 | +6.8 pp | 0.00299 |
| s3_qwen3-8b [Norm] | s3_qwen3-8b [Strict] | detect_X | 160 | 31 | 0 | +19.4 pp | 9.31e-10 |
| s3_qwen3-8b [Norm] | regex_glue [Norm] | detect_X | 160 | 13 | 3 | +6.2 pp | 0.0213 |
| s3_qwen3-8b [Norm] | regex_glue [Norm] | strict_correct | 410 | 39 | 4 | +8.5 pp | 3.11e-08 |
| s3_qwen3-vl-8b (hybrid) [Norm] | s3_qwen3-vl-8b (hybrid) [Strict] | detect_X | 160 | 29 | 0 | +18.1 pp | 3.73e-09 |
| s3_qwen3-vl-8b (hybrid) [Norm] | regex_glue [Norm] | detect_X | 160 | 14 | 3 | +6.9 pp | 0.0127 |
| s3_qwen3-vl-8b (hybrid) [Norm] | regex_glue [Norm] | strict_correct | 410 | 46 | 6 | +9.8 pp | 1.03e-08 |
| s3_gemma3-12b [Norm] | s3_gemma3-12b [Strict] | detect_X | 160 | 31 | 0 | +19.4 pp | 9.31e-10 |
| s3_gemma3-12b [Norm] | regex_glue [Norm] | detect_X | 160 | 14 | 1 | +8.1 pp | 0.000977 |
| s3_gemma3-12b [Norm] | regex_glue [Norm] | strict_correct | 410 | 42 | 3 | +9.5 pp | 8.65e-10 |
| s3_qwen3-14b [Norm] | s3_qwen3-14b [Strict] | detect_X | 160 | 29 | 0 | +18.1 pp | 3.73e-09 |
| s3_qwen3-14b [Norm] | regex_glue [Norm] | detect_X | 160 | 17 | 2 | +9.4 pp | 0.000729 |
| s3_qwen3-14b [Norm] | regex_glue [Norm] | strict_correct | 410 | 49 | 2 | +11.5 pp | 1.18e-12 |
| s3_qwen3_0.6b_zs [Norm] | s3_qwen3_0.6b_zs [Strict] | detect_X | 160 | 34 | 5 | +18.1 pp | 2.43e-06 |
| s3_qwen3_0.6b_zs [Norm] | regex_glue [Norm] | detect_X | 160 | 16 | 34 | -11.2 pp | 0.0153 |
| s3_qwen3_0.6b_zs [Norm] | regex_glue [Norm] | strict_correct | 410 | 35 | 61 | -6.3 pp | 0.0103 |
| s3_qwen3_0.6b_lora [Norm] | s3_qwen3_0.6b_lora [Strict] | detect_X | 160 | 42 | 0 | +26.2 pp | 4.55e-13 |
| s3_qwen3_0.6b_lora [Norm] | regex_glue [Norm] | detect_X | 160 | 24 | 2 | +13.8 pp | 1.05e-05 |
| s3_qwen3_0.6b_lora [Norm] | regex_glue [Norm] | strict_correct | 410 | 57 | 2 | +13.4 pp | 6.14e-15 |
| s3_qwen3_1.7b_zs [Norm] | s3_qwen3_1.7b_zs [Strict] | detect_X | 160 | 29 | 0 | +18.1 pp | 3.73e-09 |
| s3_qwen3_1.7b_zs [Norm] | regex_glue [Norm] | detect_X | 160 | 23 | 7 | +10.0 pp | 0.00522 |
| s3_qwen3_1.7b_zs [Norm] | regex_glue [Norm] | strict_correct | 410 | 58 | 14 | +10.7 pp | 1.65e-07 |
| s3_qwen3_1.7b_lora_25 [Norm] | s3_qwen3_1.7b_lora_25 [Strict] | detect_X | 160 | 43 | 0 | +26.9 pp | 2.27e-13 |
| s3_qwen3_1.7b_lora_25 [Norm] | regex_glue [Norm] | detect_X | 160 | 23 | 5 | +11.2 pp | 0.000912 |
| s3_qwen3_1.7b_lora_25 [Norm] | regex_glue [Norm] | strict_correct | 410 | 59 | 9 | +12.2 pp | 3.91e-10 |
| s3_qwen3_1.7b_lora_50 [Norm] | s3_qwen3_1.7b_lora_50 [Strict] | detect_X | 160 | 42 | 0 | +26.2 pp | 4.55e-13 |
| s3_qwen3_1.7b_lora_50 [Norm] | regex_glue [Norm] | detect_X | 160 | 23 | 3 | +12.5 pp | 8.8e-05 |
| s3_qwen3_1.7b_lora_50 [Norm] | regex_glue [Norm] | strict_correct | 410 | 58 | 9 | +11.9 pp | 6.81e-10 |
| s3_qwen3_1.7b_lora_nodist [Norm] | s3_qwen3_1.7b_lora_nodist [Strict] | detect_X | 160 | 42 | 0 | +26.2 pp | 4.55e-13 |
| s3_qwen3_1.7b_lora_nodist [Norm] | regex_glue [Norm] | detect_X | 160 | 24 | 1 | +14.4 pp | 1.55e-06 |
| s3_qwen3_1.7b_lora_nodist [Norm] | regex_glue [Norm] | strict_correct | 410 | 57 | 8 | +11.9 pp | 3.16e-10 |
| s3_qwen3_1.7b_lora [Norm] | s3_qwen3_1.7b_lora [Strict] | detect_X | 160 | 43 | 0 | +26.9 pp | 2.27e-13 |
| s3_qwen3_1.7b_lora [Norm] | regex_glue [Norm] | detect_X | 160 | 24 | 2 | +13.8 pp | 1.05e-05 |
| s3_qwen3_1.7b_lora [Norm] | regex_glue [Norm] | strict_correct | 410 | 58 | 9 | +11.9 pp | 6.81e-10 |

## 3. Templated Surface Forms (`sentences_templated.csv`, TEST n=410)

| System | Recall X | FAR C | FA D | Strict Acc |
|---|---|---|---|---|
| s1_regex_templated | 51/160 (31.9% [23.3; 40.4]) | 3.1% | 23.3% | 179/410 (43.7%) |
| s1g_regex_glue_templated | 71/160 (44.4% [35.8; 54.1]) | 1.9% | 8.9% | 214/410 (52.2%) |
| s1g_regex_glue_templated_norm | 75/160 (46.9% [39.6; 55.4]) | 1.9% | 10.0% | 225/410 (54.9%) |
| hybrid_8b_templated_strict | 97/160 (60.6% [46.4; 73.5]) | 1.9% | 0.0% | 267/410 (65.1%) |
| hybrid_8b_templated_norm | 140/160 (87.5% [82.7; 92.5]) | 2.5% | 0.0% | 352/410 (85.9%) |
| s3_qwen3_0.6b_zs_templated_strict | 63/160 (39.4% [28.9; 51.2]) | 1.2% | 12.2% | 198/410 (48.3%) |
| s3_qwen3_0.6b_zs_templated_norm | 115/160 (71.9% [64.7; 78.5]) | 4.4% | 18.9% | 298/410 (72.7%) |
| s3_qwen3_0.6b_lora_templated_strict | 76/160 (47.5% [34.0; 60.8]) | 0.6% | 0.0% | 236/410 (57.6%) |
| s3_qwen3_0.6b_lora_templated_norm | 124/160 (77.5% [72.4; 82.4]) | 1.2% | 0.0% | 322/410 (78.5%) |
| s3_qwen3_1.7b_zs_templated_strict | 78/160 (48.8% [31.6; 65.6]) | 1.9% | 2.2% | 256/410 (62.4%) |
| s3_qwen3_1.7b_zs_templated_norm | 128/160 (80.0% [70.9; 89.0]) | 2.5% | 2.2% | 346/410 (84.4%) |
| s3_qwen3_1.7b_lora_templated_strict | 81/160 (50.6% [37.4; 62.6]) | 0.6% | 1.1% | 241/410 (58.8%) |
| s3_qwen3_1.7b_lora_templated_norm | 124/160 (77.5% [72.4; 82.4]) | 1.9% | 1.1% | 319/410 (77.8%) |

### 3b. Templated Exact McNemar Tests (TEST)

| A | B | Metric | n | A only | B only | Diff | Exact p |
|---|---|---|---|---|---|---|---|
| s3_qwen3_0.6b_zs_templated_norm | s3_qwen3_0.6b_zs_templated_strict | detect_X | 160 | 52 | 0 | +32.5 pp | 4.44e-16 |
| s3_qwen3_0.6b_zs_templated_norm | s1g_regex_glue_templated_norm | detect_X | 160 | 57 | 17 | +25.0 pp | 3.4e-06 |
| s3_qwen3_0.6b_zs_templated_norm | s1g_regex_glue_templated_norm | strict_correct | 410 | 117 | 44 | +17.8 pp | 7.77e-09 |
| s3_qwen3_0.6b_zs_templated_norm | hybrid_8b_templated_norm | detect_X | 160 | 14 | 39 | -15.6 pp | 0.000802 |
| s3_qwen3_0.6b_zs_templated_norm | hybrid_8b_templated_norm | strict_correct | 410 | 35 | 89 | -13.2 pp | 1.34e-06 |
| s3_qwen3_0.6b_lora_templated_norm | s3_qwen3_0.6b_lora_templated_strict | detect_X | 160 | 48 | 0 | +30.0 pp | 7.11e-15 |
| s3_qwen3_0.6b_lora_templated_norm | s1g_regex_glue_templated_norm | detect_X | 160 | 49 | 0 | +30.6 pp | 3.55e-15 |
| s3_qwen3_0.6b_lora_templated_norm | s1g_regex_glue_templated_norm | strict_correct | 410 | 97 | 0 | +23.7 pp | 1.26e-29 |
| s3_qwen3_0.6b_lora_templated_norm | hybrid_8b_templated_norm | detect_X | 160 | 0 | 16 | -10.0 pp | 3.05e-05 |
| s3_qwen3_0.6b_lora_templated_norm | hybrid_8b_templated_norm | strict_correct | 410 | 0 | 30 | -7.3 pp | 1.86e-09 |
| s3_qwen3_1.7b_zs_templated_norm | s3_qwen3_1.7b_zs_templated_strict | detect_X | 160 | 50 | 0 | +31.2 pp | 1.78e-15 |
| s3_qwen3_1.7b_zs_templated_norm | s1g_regex_glue_templated_norm | detect_X | 160 | 66 | 13 | +33.1 pp | 1.08e-09 |
| s3_qwen3_1.7b_zs_templated_norm | s1g_regex_glue_templated_norm | strict_correct | 410 | 143 | 22 | +29.5 pp | 6.31e-23 |
| s3_qwen3_1.7b_zs_templated_norm | hybrid_8b_templated_norm | detect_X | 160 | 11 | 23 | -7.5 pp | 0.0576 |
| s3_qwen3_1.7b_zs_templated_norm | hybrid_8b_templated_norm | strict_correct | 410 | 35 | 41 | -1.5 pp | 0.567 |
| s3_qwen3_1.7b_lora_templated_norm | s3_qwen3_1.7b_lora_templated_strict | detect_X | 160 | 43 | 0 | +26.9 pp | 2.27e-13 |
| s3_qwen3_1.7b_lora_templated_norm | s1g_regex_glue_templated_norm | detect_X | 160 | 49 | 0 | +30.6 pp | 3.55e-15 |
| s3_qwen3_1.7b_lora_templated_norm | s1g_regex_glue_templated_norm | strict_correct | 410 | 96 | 2 | +22.9 pp | 3.06e-26 |
| s3_qwen3_1.7b_lora_templated_norm | hybrid_8b_templated_norm | detect_X | 160 | 0 | 16 | -10.0 pp | 3.05e-05 |
| s3_qwen3_1.7b_lora_templated_norm | hybrid_8b_templated_norm | strict_correct | 410 | 0 | 33 | -8.1 pp | 2.33e-10 |
| s3_qwen3_0.6b_lora_templated_norm | s3_qwen3_0.6b_zs_templated_norm | detect_X | 160 | 32 | 23 | +5.6 pp | 0.281 |
| s3_qwen3_0.6b_lora_templated_norm | s3_qwen3_0.6b_zs_templated_norm | strict_correct | 410 | 78 | 54 | +5.9 pp | 0.0449 |
| s3_qwen3_1.7b_lora_templated_norm | s3_qwen3_1.7b_zs_templated_norm | detect_X | 160 | 20 | 24 | -2.5 pp | 0.652 |
| s3_qwen3_1.7b_lora_templated_norm | s3_qwen3_1.7b_zs_templated_norm | strict_correct | 410 | 32 | 59 | -6.6 pp | 0.00611 |
