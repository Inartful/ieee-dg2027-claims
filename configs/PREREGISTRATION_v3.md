# PREREGISTRATION v3 — Second-Stage ML Upgrade (`claims_bench`)

**Дата заморозки:** 2026-11-19 (до любого запуска новых моделей на TEST).  
**Статус:** Second-stage pre-registration (Amendment / Registration 3 к `PREREGISTRATION.md`).  
**Честное раскрытие:** исходный сплит TEST (`410` пунктов, `8` документов: `D01`, `D03`, `D04`, `D07`, `D09`, `D10`, `D11`, `D12`) уже был оценён один раз в первом этапе (`TEST_SCORED.json` от 2026-11-11). Исходные файлы `TEST_SCORED.json`, `results.json`, `results.md`, `pred_hybrid.csv`, `pred_llm_judge.csv`, `pred_regex.csv`, `slots.csv`, `labels.csv`, `sentences.csv` **не изменяются и не пересчитываются**. Все новые пороги уверенности, адаптеры и гиперпараметры LoRA выбираются **строго на DEV** (`134` пункта, `4` документа: `D02`, `D05`, `D06`, `D08`) или на не-TEST синтетических данных, после чего применяются к TEST однократно.

---

## 1. Замороженные промпты и параметры инференса (`prompts/FROZEN.json`)

- `s2_judge_system.txt` SHA-256: `54226dff46147cf3af3b30f481a73c511ea42c9015064e5cabb7d3667801d18b`
- `s2_judge_user.txt` SHA-256: `b3e1c82651196aea918b4515c7474dff626a252c5d1b34f3e0f52a972988912c`
- `s3_parser_system.txt` SHA-256: `06719e1166cc43397a9ef27e8604c82c34aaae6c30139c35a44fd83cfca2773b`
- `s3_parser_user.txt` SHA-256: `e4c3aea0b3097a5a687213ad069568112afe6efb7219088a00f98924bd4fe81d`
- Параметры `llama-server.exe` (`build 12282`, CUDA RTX 4060 Ti 16 GB): `temperature = 0`, `seed = 42`, `ctx_size = 32768`, `max_tokens = 512`, `logprobs = true`, `top_logprobs = 20`, `--reasoning off --reasoning-budget 0`. Единый пост-парсер ответов (`strip_thinking` + `parse_json_clean`) идентичен для всех моделей и проверяется на DEV до запуска TEST.

---

## 2. WP1 — Сетка моделей, гипотеза RQ1 и метрики

### 2.1. Сетка из 7 локальных моделей (`scaling/models.csv`)

| `model_key` | Семейство | Параметры (B) | Квант | Источник / файл | SHA-256 |
|---|---|---|---|---|---|
| `qwen3-1.7b` | Qwen3 | 1.7 | Q8_0 | `Qwen/Qwen3-1.7B-GGUF` (`Qwen3-1.7B-Q8_0.gguf`) | `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a` |
| `qwen3-4b` | Qwen3 | 4.0 | Q8_0 | `Qwen/Qwen3-4B-GGUF` (`Qwen3-4B-Q8_0.gguf`) | `8c2f07f26af9747e41988551106f149b03eb9b5cb6df636027b6bf6278473300` |
| `qwen3-8b` | Qwen3 | 8.0 | Q8_0 | `Qwen/Qwen3-8B-GGUF` (`Qwen3-8B-Q8_0.gguf`) | `408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6` |
| `qwen3-vl-8b` | Qwen3-VL | 8.0 | Q8_0 | `Qwen/Qwen3-VL-8B-Instruct-GGUF` (`Qwen3VL-8B-Instruct-Q8_0.gguf`, якорь) | `0d264b3941185d00a74f75c4245521dae088ff1efc90ab8d1754e83f5844adb0` |
| `qwen3-14b` | Qwen3 | 14.0 | Q4_K_M | `Qwen/Qwen3-14B-GGUF` (`Qwen3-14B-Q4_K_M.gguf`) | `500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0` |
| `qwen2.5-7b` | Qwen2.5 | 7.0 | Q4_K_M | `bartowski/Qwen2.5-7B-Instruct-GGUF` (лок. `qwen2.5-7b-instruct.Q4_K_M.gguf`) | `aacd3d7fffa5c7a3ddc550fb1d865b1aa5fd71ab3d1337a3e003909efa4e6210` |
| `gemma3-12b` | Gemma-3 | 12.0 | Q4_K_M | `ggml-org/gemma-3-12b-it-GGUF` (`gemma-3-12b-it-Q4_K_M.gguf`) | `7bb69bff3f48a7b642355d64a90e481182a7794707b3133890646b1efa778ff5` |

Каждая модель прогоняется в двух ролях: прямой судья `S2(model)` и парсер гибрида `S3(model)`. Для якоря `qwen3-vl-8b` метрики WP1 фиксируются по замороженным `pred_llm_judge.csv` / `pred_hybrid.csv`, а отдельный прогон `S2(qwen3-vl-8b)` с `logprobs=true` используется для WP2 (с проверкой согласия вердиктов).

### 2.2. Гипотезы и метрики WP1
- **H1a (RQ1):** С ростом числа параметров (1.7B → 14B) и при смене семейства (Qwen3 / Qwen2.5 / Gemma-3) FAR судей `S2` на `C ∪ D` остаётся выше или сопоставим с символьным гибридом `S3`, либо сокращается только на крупнейших моделях (что фиксируется честно).
- **H1b:** Замена парсера в гибриде `S3` с 1.7B до 14B меняет Recall `X` и FAR слабее, чем смена масштаба судьи `S2`, поскольку решение выносится детерминированным верификатором.
- **Метрики:** Recall `X`, FAR `C`, FA `D`, Abstain `X/C/D`, FAR among answered `C`, Strict Accuracy, `parse_failure_rate`; первичный 95% ДИ — кластерный бутстрап по документам (`seed=20261112`, `2000` итераций), вторичный — Клоппер–Пирсон; парный точный McNemar против `hybrid` и `S3(same_model)` по `detect_X` и `false_alarm_C_or_D` с поправкой Холма (отдельно внутри семейства `Qwen3` и по всей сетке).

---

## 3. WP2 — Selective Prediction, гипотеза RQ2 и выбор порогов на DEV

- **Сигнал уверенности судьи `S2`:** из `choices[0].logprobs.content` в позиции токена значения поля `"verdict"` извлекаются `top_logprobs` (`top_logprobs = 20`) для классов `"consistent"`, `"contradicts"`, `"abstain"`. Нормированное распределение `(p_con, p_contra, p_abs)` вычисляется через softmax по лог-вероятностям найденных префиксов классов (или $10^{-12}$, если префикс отсутствует в top-20). Для не-abstain предсказания судьи уверенность равна $s(x) = \max(p_{\text{con}}, p_{\text{contra}})$ (если судья предсказал `abstain`, пункт уже отклонён).
- **Процедура выбора порога $\tau_{\text{DEV}}$ (без доступа к TEST):**
  - Вычисляется целевое покрытие гибрида `S3(qwen3-vl-8b)` на DEV: отдельно покрытие на $C$ ($cov_C^{\text{DEV}}$) и покрытие на $C \cup X$ ($cov_{CX}^{\text{DEV}}$).
  - Для каждого судьи `S2` из WP2 (минимум 3 модели: `qwen3-vl-8b`, `qwen3-8b`, `qwen3-14b`, `gemma3-12b`, `qwen3-4b`, `qwen3-1.7b`, `qwen2.5-7b` — все модели с доступными `logprobs`) на DEV выбирается порог $\tau_{\text{DEV}}$, при котором доля отвеченных пунктов (`pred != "abstain"` и $s(x) \ge \tau_{\text{DEV}}$) максимально близка к целевому покрытию гибрида на DEV (фиксируется в `selective/dev_thresholds.json` до расчёта TEST).
- **Метрики WP2 на TEST:**
  - Сравнение при равном покрытии (применение $\tau_{\text{DEV}}$ к TEST): фактическое покрытие, FAR among answered `C`, Recall `X`, кластерный 95% ДИ и точный тест McNemar на пересечении отвеченных пунктов против гибрида `S3`.
  - Кривые **risk–coverage** при сканировании $\tau \in [0, 1]$ на $C$ (риск ложных тревог) и $C \cup X$ (общая ошибка среди отвеченных); **AURC** и **E-AURC**.
  - Калибровка уверенности: **ECE** (10 эквидистантных бинов) и reliability diagram.
  - **Ключевой тест RQ2:** **AUROC** способности уверенности $s(x)$ отделять верные ответы `consistent` от ложных тревог `contradicts` на классе $C$ (с 95% кластерным ДИ), против бинарного символьного scope-check гибрида.

---

## 4. WP3 — Обучаемый парсер (LoRA), гипотеза RQ3 и протокол без утечки

- **Модели:** `Qwen/Qwen3-0.6B` и `Qwen/Qwen3-1.7B` (HF safetensors, `bfloat16`, LoRA $r=16, \alpha=32$, целевые слои внимания и MLP).
- **Обучающие данные (нулевая утечка TEST):**
  - `experiment/claims_bench/finetune/train.jsonl` (`3200` примеров: `129` из DEV `sentences_templated.csv` + `3071` синтетических примеров по 73 аналитам, 40 вариантам единиц и не-TEST слотам), а также абляционные срезы `train_50.jsonl` (`1600`), `train_25.jsonl` (`800`), `train_nodist.jsonl` (`2627`).
  - Валидация для выбора гиперпараметров (до 3 конфигураций `lr`/`epochs`): `val_dev.jsonl` (`134` DEV-пункта `sentences.csv`).
  - Проверка утечки `_build/claims_bench_leak_check.py` → `leak_check.json` (`status="PASS"`, `0` пересечений по 10 TEST `doc_id`, `1577` TEST `measurement_id`, `820` TEST-предложениям и TEST-уникальным водоёмам/створам).
- **Гипотеза RQ3:** дообученный малый парсер ($\le 1.7\text{B}$ + LoRA) внутри того же символьного верификатора снижает долю отказов гибрида на `C ∪ X` (ниже 27–29 %) и повышает Recall `X` относительно zero-shot парсера той же размерности и prompted `S3(8B)` при удержании `FA D ≈ 0`.
- **Метрики:** точность полей JSON на DEV и TEST (`parse_rate`, `analyte_id`, `values`, `unit`, `kind`, `water_body`, `years`, `flags`, `all_core_fields`), а также конечные метрики `claims_bench` на TEST (`recall_X`, `far_C`, `far_among_answered_C`, `fa_D`, `abstain_X`, `abstain_C`, `strict_correct`, кластерный 95% ДИ, McNemar vs `S1g` и `S3(qwen3-vl-8b)`).

---

## 5. WP4 — Реальные утверждения (Case Study, опционально)

- Набор `experiment/claims_bench/real_claims/real_items.csv`: `25` авторски-верифицированных `contradicts`-срабатываний (`5` `real_contradicts`, `19` `false_alarm_from_paper`, `1` `undecidable` отдельно) + `20` реальных `consistent` утверждений из `experiment/claims/claims.csv`.
- Отчитывается строго как case study с точными долями и 95% ДИ Клоппера–Пирсона (без обобщающих бенчмарк-претензий).
