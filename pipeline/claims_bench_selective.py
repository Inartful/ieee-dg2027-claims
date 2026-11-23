# -*- coding: utf-8 -*-
"""WP2: selective prediction, извлечение уверенности из logprobs, кривые risk-coverage,
AURC/E-AURC, 10-bin ECE и AUROC отделения ложных тревог на классе C.

Подкоманды:
    extract      извлекает logprobs токена вердикта из runs/scaling/s2_*/ -> confidence_*.csv
    calibrate    подбирает пороги tau строго на DEV по покрытию hybrid -> dev_thresholds.json
    evaluate     оценивает TEST (перенос tau_DEV, matched coverage, AURC, ECE, AUROC)
    --self-test  юнит-проверки во временном каталоге (без порчи реальных данных)
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import claims_bench as cb_mod  # noqa: E402
import claims_bench_scaling as scl_mod  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BENCH = os.path.join(ROOT, "experiment", "claims_bench")
RUNS_SCALING = os.path.join(BENCH, "runs", "scaling")
SCALING_DIR = os.path.join(BENCH, "scaling")
SELECTIVE_DIR = os.path.join(BENCH, "selective")

VERDICT_RE = re.compile(r'"verdict"\s*:\s*"\s*(consistent|contradicts|abstain)', re.I)
VERDICT_FALLBACK_RE = re.compile(r'"verdict"\s*:\s*"\s*([a-zA-Z]+)', re.I)

CONF_COLS = [
    "item_id", "split", "doc_id", "label", "pred_verdict",
    "p_consistent", "p_contradicts", "p_abstain",
    "p_raw_verdict", "confidence", "margin", "margin_lp", "entropy", "lp_found",
]


def _classify_token(raw_tok):
    """Классифицирует токен-префикс значения вердикта в один из 3 классов или None."""
    clean = (raw_tok or "").strip().strip('"').strip("'").lower()
    if not clean:
        return None
    if len(clean) >= 4 and "consistent".startswith(clean):
        return "consistent"
    if len(clean) >= 4 and "contradicts".startswith(clean):
        return "contradicts"
    if len(clean) >= 2 and "abstain".startswith(clean):
        return "abstain"
    return None


def find_verdict_token(logprobs_content):
    """Находит объект токена в logprobs.content, с которого начинается значение поля verdict."""
    if not logprobs_content or not isinstance(logprobs_content, list):
        return None, False
    tokens = [str(entry.get("token") or "") for entry in logprobs_content]
    full_str = "".join(tokens)
    matches = list(VERDICT_RE.finditer(full_str))
    if not matches:
        matches = list(VERDICT_FALLBACK_RE.finditer(full_str))
    if not matches:
        return None, False
    target_pos = matches[-1].start(1)
    offset = 0
    for idx, tok in enumerate(tokens):
        end = offset + len(tok)
        if offset <= target_pos < end:
            entry = logprobs_content[idx]
            if isinstance(entry.get("logprob"), (int, float)) or entry.get("top_logprobs"):
                return entry, True
            return None, False
        offset = end
    return None, False


def _log_sum_exp(vals):
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def softmax_logprobs(tok_obj):
    """Извлекает вероятности (p_consistent, p_contradicts, p_abstain), p_raw и margin_lp."""
    if not tok_obj:
        d = {"consistent": -1.0986, "contradicts": -1.0986, "abstain": -1.0986}
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, d

    cand_by_tok = {}
    chosen_tok = str(tok_obj.get("token") or "")
    chosen_lp = float(tok_obj.get("logprob", -30.0))
    cand_by_tok[chosen_tok] = chosen_lp

    for item in (tok_obj.get("top_logprobs") or []):
        if not isinstance(item, dict):
            continue
        t_str = str(item.get("token") or "")
        lp_val = item.get("logprob")
        if isinstance(lp_val, (int, float)):
            if t_str not in cand_by_tok or float(lp_val) > cand_by_tok[t_str]:
                cand_by_tok[t_str] = float(lp_val)

    buckets = {"consistent": [], "contradicts": [], "abstain": []}
    for t_str, lp_val in cand_by_tok.items():
        cls_name = _classify_token(t_str)
        if cls_name is not None:
            buckets[cls_name].append(lp_val)

    all_lps = list(cand_by_tok.values())
    floor_lp = min(all_lps) - 2.0 if all_lps else -25.0

    class_lps = {}
    for cls_name, vals in buckets.items():
        class_lps[cls_name] = _log_sum_exp(vals) if vals else floor_lp

    max_lp = max(class_lps.values())
    exps = {k: math.exp(v - max_lp) for k, v in class_lps.items()}
    z_sum = sum(exps.values())
    probs = {k: v / z_sum for k, v in exps.items()}
    p_raw = min(1.0, max(0.0, math.exp(chosen_lp)))

    sorted_cls_lp = sorted(class_lps.values(), reverse=True)
    margin_lp = sorted_cls_lp[0] - sorted_cls_lp[1]
    return (
        probs["consistent"],
        probs["contradicts"],
        probs["abstain"],
        p_raw,
        margin_lp,
        class_lps,
    )


def _load_labels_slots(bench_dir):
    labels = {r["item_id"]: r for r in cb_mod.read_csv(os.path.join(bench_dir, "labels.csv"))}
    slots = {r["item_id"]: r for r in cb_mod.read_csv(os.path.join(bench_dir, "slots.csv"))}
    return labels, slots


def extract_model_confidences(model_key, runs_dir, labels, slots):
    rows_out = []
    for split in ("dev", "test"):
        split_dir = os.path.join(runs_dir, f"s2_{model_key}", split)
        if not os.path.isdir(split_dir):
            continue
        for path in sorted(glob.glob(os.path.join(split_dir, "*.json"))):
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
            except Exception:
                continue
            iid = data.get("item_id") or os.path.basename(path)[:-5]
            if iid not in labels or iid not in slots:
                continue
            pred_verdict, pf = scl_mod.extract_s2_verdict(data.get("response_text", ""))
            lp_content = (data.get("logprobs") or {}).get("content")
            tok_obj, lp_found_bool = find_verdict_token(lp_content)
            lp_found = 1 if lp_found_bool else 0

            if lp_found_bool:
                p_c, p_cnt, p_a, p_raw, _, class_lps = softmax_logprobs(tok_obj)
            else:
                p_c, p_cnt, p_a = 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
                p_raw = 1.0 / 3.0
                class_lps = {"consistent": -1.0986, "contradicts": -1.0986, "abstain": -1.0986}

            if pred_verdict == "consistent" and not pf:
                conf = p_c
                margin_lp = class_lps["consistent"] - max(class_lps["contradicts"], class_lps["abstain"])
                margin = p_c - max(p_cnt, p_a)
            elif pred_verdict == "contradicts" and not pf:
                conf = p_cnt
                margin_lp = class_lps["contradicts"] - max(class_lps["consistent"], class_lps["abstain"])
                margin = p_cnt - max(p_c, p_a)
            else:
                conf = 0.0
                margin_lp = -100.0
                margin = 0.0

            entropy = 0.0
            for p_val in (p_c, p_cnt, p_a):
                if p_val > 1e-15:
                    entropy -= p_val * math.log(p_val)

            rows_out.append({
                "item_id": iid,
                "split": split,
                "doc_id": slots[iid]["doc_id"],
                "label": labels[iid]["label"],
                "pred_verdict": pred_verdict,
                "p_consistent": f"{p_c:.8f}",
                "p_contradicts": f"{p_cnt:.8f}",
                "p_abstain": f"{p_a:.8f}",
                "p_raw_verdict": f"{p_raw:.8f}",
                "confidence": f"{conf:.8f}",
                "margin": f"{margin:.8f}",
                "margin_lp": f"{margin_lp:.6f}",
                "entropy": f"{entropy:.8f}",
                "lp_found": lp_found,
            })
    rows_out.sort(key=lambda r: r["item_id"])
    return rows_out


def extract_all(bench_dir=BENCH, runs_dir=RUNS_SCALING, scaling_dir=SCALING_DIR, out_dir=SELECTIVE_DIR):
    os.makedirs(out_dir, exist_ok=True)
    labels, slots = _load_labels_slots(bench_dir)
    model_keys = set()
    mcsv = os.path.join(scaling_dir, "models.csv")
    if os.path.exists(mcsv):
        for r in cb_mod.read_csv(mcsv):
            if r.get("model_key"):
                model_keys.add(r["model_key"].strip())
    for d in glob.glob(os.path.join(runs_dir, "s2_*")):
        if os.path.isdir(d):
            model_keys.add(os.path.basename(d)[3:])

    written = []
    for mk in sorted(model_keys):
        rows = extract_model_confidences(mk, runs_dir, labels, slots)
        if not rows:
            continue
        out_csv = os.path.join(out_dir, f"confidence_{mk}.csv")
        cb_mod.write_csv(out_csv, CONF_COLS, rows)
        lp_ok = sum(int(r["lp_found"]) for r in rows)
        dev_n = sum(1 for r in rows if r["split"] == "dev")
        test_n = sum(1 for r in rows if r["split"] == "test")
        print(f"Saved {out_csv}: total={len(rows)} (dev={dev_n}, test={test_n}, lp_found={lp_ok})")
        written.append(out_csv)
    return written


def _composite_score(row):
    """Сортировочный балл уверенности: (answered, confidence, margin_lp)."""
    answered = 1 if row["pred_verdict"] != "abstain" else 0
    return (answered, float(row["confidence"]), float(row["margin_lp"]))


def _pick_dev_threshold(rows, target_cov):
    """Выбирает порог по confidence на DEV, максимально близкий к target_cov."""
    n = len(rows)
    if n == 0:
        return 0.5, 0.0
    ans_confs = sorted(
        (float(r["confidence"]) for r in rows if r["pred_verdict"] != "abstain"),
        reverse=True,
    )
    if not ans_confs:
        return 1.0, 0.0
    max_cov = len(ans_confs) / n
    if max_cov <= target_cov:
        return 0.0, max_cov

    target_k = max(1, min(len(ans_confs), int(round(target_cov * n))))
    cands = sorted(set(ans_confs), reverse=True)
    best_tau = cands[-1]
    best_diff = 1e9
    best_cov = max_cov
    for tau in cands:
        cov = sum(1 for c in ans_confs if c >= tau) / n
        diff = abs(cov - target_cov)
        if diff < best_diff - 1e-12 or (abs(diff - best_diff) <= 1e-12 and cov >= target_cov and best_cov < target_cov):
            best_diff = diff
            best_tau = tau
            best_cov = cov
    # проверка также чуть больше порога (между target_k-1 и target_k)
    if target_k < len(ans_confs) and ans_confs[target_k - 1] > ans_confs[target_k]:
        mid = 0.5 * (ans_confs[target_k - 1] + ans_confs[target_k])
        cov = sum(1 for c in ans_confs if c >= mid) / n
        if abs(cov - target_cov) < best_diff - 1e-12:
            best_tau = mid
            best_cov = cov
    return round(best_tau, 8), round(best_cov, 6)


def calibrate_all(bench_dir=BENCH, out_dir=SELECTIVE_DIR):
    labels, _ = _load_labels_slots(bench_dir)
    hyb = cb_mod.load_preds(os.path.join(bench_dir, "pred_hybrid.csv"))
    dev_cx = [iid for iid, l in labels.items() if l["split"] == "dev" and l["label"] in ("C", "X")]
    dev_c = [iid for iid, l in labels.items() if l["split"] == "dev" and l["label"] == "C"]

    ans_dev_cx = sum(1 for iid in dev_cx if hyb.get(iid) != "abstain")
    ans_dev_c = sum(1 for iid in dev_c if hyb.get(iid) != "abstain")
    cov_dev_cx = ans_dev_cx / len(dev_cx) if dev_cx else 0.0
    cov_dev_c = ans_dev_c / len(dev_c) if dev_c else 0.0

    out = {
        "hybrid_dev": {
            "n_cx": len(dev_cx),
            "answered_cx": ans_dev_cx,
            "cov_dev_cx": round(cov_dev_cx, 6),
            "n_c": len(dev_c),
            "answered_c": ans_dev_c,
            "cov_dev_c": round(cov_dev_c, 6),
        },
        "models": {},
    }

    for path in sorted(glob.glob(os.path.join(out_dir, "confidence_*.csv"))):
        mk = os.path.basename(path)[len("confidence_"):-4]
        rows = cb_mod.read_csv(path)
        rows_cx = [r for r in rows if r["split"] == "dev" and r["label"] in ("C", "X")]
        rows_c = [r for r in rows if r["split"] == "dev" and r["label"] == "C"]
        tau_cx, got_cx = _pick_dev_threshold(rows_cx, cov_dev_cx)
        tau_c, got_c = _pick_dev_threshold(rows_c, cov_dev_c)
        out["models"][mk] = {
            "tau_dev_cx": tau_cx,
            "achieved_dev_cov_cx": got_cx,
            "tau_dev_c": tau_c,
            "achieved_dev_cov_c": got_c,
        }

    dest = os.path.join(out_dir, "dev_thresholds.json")
    with open(dest, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(f"Calibrated DEV thresholds ({len(out['models'])} models) -> {dest}")
    return out


# ------------------------------------------------------------------ метрики selective prediction
def _per_doc(items, docof, docs, didx, num_fn, den_fn=None):
    acc = [[0, 0] for _ in docs]
    for iid in items:
        pos = didx[docof[iid]]
        acc[pos][0] += int(num_fn(iid))
        acc[pos][1] += int(den_fn(iid)) if den_fn is not None else 1
    return [tuple(a) for a in acc]


def _compute_auroc(pairs):
    """Точный AUROC (с учётом связей как 0.5). pairs: [(score_tuple, y_bool)]."""
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _auroc_cluster_ci(pairs_by_doc, docs, samples):
    """Кластерный бутстрап AUROC по документам (2000 итераций)."""
    all_pairs = [p for d in docs for p in pairs_by_doc[d]]
    pt = _compute_auroc(all_pairs)
    if pt is None:
        return None, None, None
    vals = []
    for idx_list in samples:
        sub = []
        for idx in idx_list:
            sub.extend(pairs_by_doc[docs[idx]])
        auc = _compute_auroc(sub)
        if auc is not None:
            vals.append(auc)
    if not vals:
        return pt, pt, pt
    vals.sort()
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(math.ceil(0.975 * (len(vals) - 1)))]
    return pt, lo, hi


def _risk_coverage_stats(rows, err_fn):
    """Считает кривую risk-coverage среди отвеченных + AURC/E-AURC на полном наборе и среди отвеченных."""
    n_total = len(rows)
    if n_total == 0:
        return [], 0.0, 0.0, 0.0
    ordered = sorted(rows, key=_composite_score, reverse=True)
    answered = [r for r in ordered if r["pred_verdict"] != "abstain"]
    n_ans = len(answered)
    curve = []
    if n_ans == 0:
        return curve, 0.0, 0.0, 0.0

    cum_err = 0
    risks_ans = []
    for idx, r in enumerate(answered, 1):
        cum_err += int(err_fn(r))
        risk = cum_err / idx
        cov_total = idx / n_total
        cov_ans = idx / n_ans
        risks_ans.append(risk)
        curve.append({
            "rank": idx,
            "coverage_total": round(cov_total, 6),
            "coverage_answered": round(cov_ans, 6),
            "risk": round(risk, 6),
            "confidence": float(r["confidence"]),
            "margin_lp": float(r["margin_lp"]),
        })

    # Стандартный AURC (Geifman & El-Yaniv): среднее селективных рисков по сетке отвеченных [1..n_ans]
    aurc_answered = sum(risks_ans) / n_ans
    # Оптимальный AURC (оракул, ставящий 0-ошибок в начало среди тех же n_ans отвеченных)
    n_err = sum(int(err_fn(r)) for r in answered)
    n_ok = n_ans - n_err
    oracle_risks = [0.0] * n_ok + [(j - n_ok) / j for j in range(n_ok + 1, n_ans + 1)]
    aurc_oracle = sum(oracle_risks) / n_ans
    e_aurc_answered = max(0.0, aurc_answered - aurc_oracle)
    return curve, aurc_answered, e_aurc_answered, n_ans / n_total


def _compute_ece(rows, expected_map, n_bins=10):
    """10-bin ECE по confidence среди отвеченных пунктов C U X."""
    answered = [r for r in rows if r["pred_verdict"] != "abstain"]
    n_ans = len(answered)
    bins_out = []
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        in_bin = [
            r for r in answered
            if (float(r["confidence"]) >= lo and (float(r["confidence"]) < hi or (b == n_bins - 1 and float(r["confidence"]) <= hi)))
        ]
        cnt = len(in_bin)
        if cnt > 0:
            mean_conf = sum(float(r["confidence"]) for r in in_bin) / cnt
            acc = sum(1 for r in in_bin if r["pred_verdict"] == expected_map[r["label"]]) / cnt
            ece += (cnt / n_ans) * abs(acc - mean_conf)
        else:
            mean_conf = None
            acc = None
        bins_out.append({
            "bin": b + 1,
            "lo": round(lo, 2),
            "hi": round(hi, 2),
            "count": cnt,
            "mean_confidence": None if mean_conf is None else round(mean_conf, 6),
            "accuracy": None if acc is None else round(acc, 6),
        })
    return ece, bins_out


def _eval_operating_point(preds_dict, hyb_preds, labels, docof, docs, didx, samples):
    """Оценка выбранного множества предсказаний на TEST + McNemar на пересечении отвеченных с hybrid."""
    test_ids = sorted(i for i, l in labels.items() if l["split"] == "test")
    c_ids = [i for i in test_ids if labels[i]["label"] == "C"]
    x_ids = [i for i in test_ids if labels[i]["label"] == "X"]
    d_ids = [i for i in test_ids if labels[i]["label"] == "D"]
    cx_ids = c_ids + x_ids

    ans_c = [i for i in c_ids if preds_dict[i] != "abstain"]
    ans_x = [i for i in x_ids if preds_dict[i] != "abstain"]
    ans_cx = ans_c + ans_x

    fa_c = sum(1 for i in ans_c if preds_dict[i] == "contradicts")
    tp_x = sum(1 for i in x_ids if preds_dict[i] == "contradicts")
    fa_d = sum(1 for i in d_ids if preds_dict[i] == "contradicts")

    far_ans_ci = cb_mod.cluster_ci(_per_doc(c_ids, docof, docs, didx, lambda i: preds_dict[i] == "contradicts", lambda i: preds_dict[i] != "abstain"), samples)
    rec_x_ci = cb_mod.cluster_ci(_per_doc(x_ids, docof, docs, didx, lambda i: preds_dict[i] == "contradicts"), samples)
    rec_x_ans_ci = cb_mod.cluster_ci(_per_doc(x_ids, docof, docs, didx, lambda i: preds_dict[i] == "contradicts", lambda i: preds_dict[i] != "abstain"), samples)

    # Пересечение отвеченных с гибридом на C и на C U X
    both_c = [i for i in c_ids if preds_dict[i] != "abstain" and hyb_preds[i] != "abstain"]
    b01_c = sum(1 for i in both_c if preds_dict[i] == "contradicts" and hyb_preds[i] != "contradicts")
    c01_c = sum(1 for i in both_c if hyb_preds[i] == "contradicts" and preds_dict[i] != "contradicts")
    p_mcn_c = cb_mod.mcnemar_exact(b01_c, c01_c)

    both_x = [i for i in x_ids if preds_dict[i] != "abstain" and hyb_preds[i] != "abstain"]
    b01_x = sum(1 for i in both_x if preds_dict[i] == "contradicts" and hyb_preds[i] != "contradicts")
    c01_x = sum(1 for i in both_x if hyb_preds[i] == "contradicts" and preds_dict[i] != "contradicts")
    p_mcn_x = cb_mod.mcnemar_exact(b01_x, c01_x)

    return {
        "cov_c": round(len(ans_c) / len(c_ids), 4),
        "answered_c": len(ans_c),
        "n_c": len(c_ids),
        "cov_x": round(len(ans_x) / len(x_ids), 4),
        "answered_x": len(ans_x),
        "n_x": len(x_ids),
        "cov_cx": round(len(ans_cx) / len(cx_ids), 4),
        "answered_cx": len(ans_cx),
        "n_cx": len(cx_ids),
        "fa_c": fa_c,
        "far_answered_c": round(fa_c / len(ans_c), 4) if ans_c else 0.0,
        "far_answered_c_ci": [round(far_ans_ci[1], 4), round(far_ans_ci[2], 4)],
        "tp_x": tp_x,
        "recall_x": round(tp_x / len(x_ids), 4),
        "recall_x_ci": [round(rec_x_ci[1], 4), round(rec_x_ci[2], 4)],
        "recall_x_answered": round(tp_x / len(ans_x), 4) if ans_x else 0.0,
        "recall_x_answered_ci": [round(rec_x_ans_ci[1], 4), round(rec_x_ans_ci[2], 4)],
        "fa_d": fa_d,
        "n_d": len(d_ids),
        "vs_hybrid_intersection_c": {
            "n_both": len(both_c),
            "judge_only_fa": b01_c,
            "hybrid_only_fa": c01_c,
            "mcnemar_p": round(p_mcn_c, 6),
        },
        "vs_hybrid_intersection_x": {
            "n_both": len(both_x),
            "judge_only_tp": b01_x,
            "hybrid_only_tp": c01_x,
            "mcnemar_p": round(p_mcn_x, 6),
        },
    }


def evaluate_all(bench_dir=BENCH, out_dir=SELECTIVE_DIR):
    labels, slots = _load_labels_slots(bench_dir)
    hyb = cb_mod.load_preds(os.path.join(bench_dir, "pred_hybrid.csv"))
    thr_path = os.path.join(out_dir, "dev_thresholds.json")
    if not os.path.exists(thr_path):
        raise SystemExit(f"Нет {thr_path}: сначала запусти calibrate")
    dev_thr = json.load(open(thr_path, encoding="utf-8"))

    test_ids = sorted(i for i, l in labels.items() if l["split"] == "test")
    docof = {i: slots[i]["doc_id"] for i in test_ids}
    docs = sorted(set(docof.values()))
    didx = {d: idx for idx, d in enumerate(docs)}
    samples = cb_mod.boot_resamples(len(docs))

    hyb_ans_c = sum(1 for i in test_ids if labels[i]["label"] == "C" and hyb[i] != "abstain")
    hyb_ans_cx = sum(1 for i in test_ids if labels[i]["label"] in ("C", "X") and hyb[i] != "abstain")
    hyb_op = _eval_operating_point(hyb, hyb, labels, docof, docs, didx, samples)

    exp_map = {"C": "consistent", "X": "contradicts"}
    res = {
        "split": "test",
        "cluster": {"n_docs": len(docs), "iters": cb_mod.BOOT_ITERS, "seed": cb_mod.BOOT_SEED},
        "hybrid_baseline": hyb_op,
        "models": {},
    }
    curve_rows = []
    bin_rows = []

    for path in sorted(glob.glob(os.path.join(out_dir, "confidence_*.csv"))):
        mk = os.path.basename(path)[len("confidence_"):-4]
        all_rows = cb_mod.read_csv(path)
        t_rows = [r for r in all_rows if r["split"] == "test"]
        if len(t_rows) != len(test_ids):
            continue
        by_id = {r["item_id"]: r for r in t_rows}

        # 1. Без отказа по уверенности (базовый судья)
        base_preds = {i: by_id[i]["pred_verdict"] for i in test_ids}
        base_op = _eval_operating_point(base_preds, hyb, labels, docof, docs, didx, samples)

        # 2. Пререгистрированный перенос tau_dev_cx -> TEST
        tau_cx = float((dev_thr.get("models", {}).get(mk) or {}).get("tau_dev_cx", 0.5))
        tau_preds = {}
        for i in test_ids:
            v = by_id[i]["pred_verdict"]
            c_val = float(by_id[i]["confidence"])
            tau_preds[i] = v if (v != "abstain" and c_val >= tau_cx) else "abstain"
        tau_op = _eval_operating_point(tau_preds, hyb, labels, docof, docs, didx, samples)

        # 3. Matched coverage (точное равенство покрытия hybrid на TEST: k=hyb_ans_c на C и k=hyb_ans_cx на C U X)
        c_rows = [r for r in t_rows if r["label"] == "C"]
        cx_rows = [r for r in t_rows if r["label"] in ("C", "X")]
        top_c_ids = {r["item_id"] for r in sorted(c_rows, key=_composite_score, reverse=True)[:hyb_ans_c] if r["pred_verdict"] != "abstain"}
        top_cx_ids = {r["item_id"] for r in sorted(cx_rows, key=_composite_score, reverse=True)[:hyb_ans_cx] if r["pred_verdict"] != "abstain"}

        matched_c_preds = {
            i: (by_id[i]["pred_verdict"] if (i in top_c_ids or labels[i]["label"] != "C") else "abstain")
            for i in test_ids
        }
        matched_cx_preds = {
            i: (by_id[i]["pred_verdict"] if (i in top_cx_ids or labels[i]["label"] == "D") else "abstain")
            for i in test_ids
        }
        matched_c_op = _eval_operating_point(matched_c_preds, hyb, labels, docof, docs, didx, samples)
        matched_cx_op = _eval_operating_point(matched_cx_preds, hyb, labels, docof, docs, didx, samples)

        # 4. Кривые Risk-Coverage, AURC, E-AURC
        curve_c, aurc_c, e_aurc_c, cov_max_c = _risk_coverage_stats(
            c_rows, lambda r: r["pred_verdict"] == "contradicts"
        )
        curve_cx, aurc_cx, e_aurc_cx, cov_max_cx = _risk_coverage_stats(
            cx_rows, lambda r: r["pred_verdict"] != exp_map[r["label"]]
        )
        for pt in curve_c:
            curve_rows.append({"model_key": mk, "subset": "C", **pt})
        for pt in curve_cx:
            curve_rows.append({"model_key": mk, "subset": "C_or_X", **pt})

        # 5. 10-bin ECE на C U X
        ece_cx, bins = _compute_ece(cx_rows, exp_map, n_bins=10)
        for bn in bins:
            bin_rows.append({"model_key": mk, **bn})

        # 6. AUROC отделения ложных тревог на C
        pairs_by_doc = {d: [] for d in docs}
        for r in c_rows:
            if r["pred_verdict"] in ("consistent", "contradicts"):
                y_ok = 1 if r["pred_verdict"] == "consistent" else 0
                sc = (float(r["confidence"]), float(r["margin_lp"]))
                pairs_by_doc[r["doc_id"]].append((sc, y_ok))
        auc_pt, auc_lo, auc_hi = _auroc_cluster_ci(pairs_by_doc, docs, samples)

        res["models"][mk] = {
            "lp_found_test": sum(int(r["lp_found"]) for r in t_rows),
            "n_test": len(t_rows),
            "tau_dev_cx": tau_cx,
            "base": base_op,
            "tau_dev_transfer": tau_op,
            "matched_cov_c": matched_c_op,
            "matched_cov_cx": matched_cx_op,
            "aurc_c": round(aurc_c, 6),
            "e_aurc_c": round(e_aurc_c, 6),
            "cov_max_c": round(cov_max_c, 4),
            "aurc_cx": round(aurc_cx, 6),
            "e_aurc_cx": round(e_aurc_cx, 6),
            "cov_max_cx": round(cov_max_cx, 4),
            "ece_10bin_cx": round(ece_cx, 6),
            "auroc_c_fa_sep": None if auc_pt is None else round(auc_pt, 4),
            "auroc_c_cluster_ci": None if auc_lo is None else [round(auc_lo, 4), round(auc_hi, 4)],
        }

    with open(os.path.join(out_dir, "risk_coverage.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "risk_coverage.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(format_selective_md(res))
    cb_mod.write_csv(
        os.path.join(out_dir, "risk_coverage_curves.csv"),
        ["model_key", "subset", "rank", "coverage_total", "coverage_answered", "risk", "confidence", "margin_lp"],
        curve_rows,
    )
    cb_mod.write_csv(
        os.path.join(out_dir, "reliability_bins.csv"),
        ["model_key", "bin", "lo", "hi", "count", "mean_confidence", "accuracy"],
        bin_rows,
    )
    print(f"Selective evaluation saved -> {out_dir}/risk_coverage.json/.md ({len(res['models'])} models)")
    return res


def format_selective_md(res):
    hb = res["hybrid_baseline"]
    lines = [
        "# WP2: Selective Prediction — отказ по уверенности vs символьный отказ (`TEST`)",
        "",
        f"Базовый гибрид `hybrid` (S3): покрытие `C` = {hb['answered_c']}/{hb['n_c']} ({100*hb['cov_c']:.1f}%), "
        f"покрытие `C∪X` = {hb['answered_cx']}/{hb['n_cx']} ({100*hb['cov_cx']:.1f}%), "
        f"FAR among answered `C` = {hb['fa_c']}/{hb['answered_c']} = {100*hb['far_answered_c']:.1f}% "
        f"[{100*hb['far_answered_c_ci'][0]:.1f}; {100*hb['far_answered_c_ci'][1]:.1f}], "
        f"Recall `X` = {hb['tp_x']}/{hb['n_x']} = {100*hb['recall_x']:.1f}%.",
        "",
        "| модель | базовый FAR_ans C | tau_dev | tau_cov C | tau FAR_ans C (CI) | matched_cov C FAR_ans (CI) | McNemar vs hybrid (пересеч. C) | AURC C / E-AURC C | AURC CX / E-AURC CX | ECE (10b) | AUROC отд. ЛТ на C (CI) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for mk, m in sorted(res["models"].items()):
        b = m["base"]
        t = m["tau_dev_transfer"]
        mc = m["matched_cov_c"]
        inter = mc["vs_hybrid_intersection_c"]
        auc_s = "-" if m["auroc_c_fa_sep"] is None else (
            f"{m['auroc_c_fa_sep']:.3f} [{m['auroc_c_cluster_ci'][0]:.3f}; {m['auroc_c_cluster_ci'][1]:.3f}]"
        )
        lines.append(
            f"| {mk} | {100*b['far_answered_c']:.1f}% | {m['tau_dev_cx']:.4f} | {100*t['cov_c']:.1f}% | "
            f"{t['fa_c']}/{t['answered_c']}={100*t['far_answered_c']:.1f}% [{100*t['far_answered_c_ci'][0]:.1f}; {100*t['far_answered_c_ci'][1]:.1f}] | "
            f"{mc['fa_c']}/{mc['answered_c']}={100*mc['far_answered_c']:.1f}% [{100*mc['far_answered_c_ci'][0]:.1f}; {100*mc['far_answered_c_ci'][1]:.1f}] | "
            f"n={inter['n_both']}, J={inter['judge_only_fa']}/H={inter['hybrid_only_fa']}, p={inter['mcnemar_p']:.4g} | "
            f"{m['aurc_c']:.4f} / {m['e_aurc_c']:.4f} | {m['aurc_cx']:.4f} / {m['e_aurc_cx']:.4f} | "
            f"{m['ece_10bin_cx']:.4f} | {auc_s} |"
        )
    lines += [
        "",
        "## Сравнение при точно равном покрытии на `C∪X` (230/320) и перенос `tau_dev`",
        "",
        "| модель | matched_cov CX Recall X | matched_cov CX FAR_ans C | tau_dev Recall X | lp_found TEST |",
        "|---|---|---|---|---|",
    ]
    for mk, m in sorted(res["models"].items()):
        mx = m["matched_cov_cx"]
        t = m["tau_dev_transfer"]
        lines.append(
            f"| {mk} | {mx['tp_x']}/{mx['n_x']}={100*mx['recall_x']:.1f}% [{100*mx['recall_x_ci'][0]:.1f}; {100*mx['recall_x_ci'][1]:.1f}] | "
            f"{mx['fa_c']}/{mx['answered_c']}={100*mx['far_answered_c']:.1f}% | "
            f"{t['tp_x']}/{t['n_x']}={100*t['recall_x']:.1f}% | {m['lp_found_test']}/{m['n_test']} |"
        )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ self-test (изолирован в tmp)
def run_self_test():
    # 1. Тест find_verdict_token + softmax_logprobs на разных токенизациях
    v1 = [
        {"token": '{"', "logprob": -0.01, "top_logprobs": []},
        {"token": "ver", "logprob": -0.01, "top_logprobs": []},
        {"token": "dict", "logprob": -0.01, "top_logprobs": []},
        {"token": '":', "logprob": -0.01, "top_logprobs": []},
        {"token": ' "', "logprob": -0.01, "top_logprobs": [{"token": ' "', "logprob": -0.01}]},
        {"token": "consistent", "logprob": -0.05, "top_logprobs": [
            {"token": "consistent", "logprob": -0.05},
            {"token": "contr", "logprob": -3.2},
            {"token": "ab", "logprob": -5.0},
        ]},
        {"token": '"}', "logprob": -0.01, "top_logprobs": []},
    ]
    tok1, ok1 = find_verdict_token(v1)
    assert ok1 and tok1["token"] == "consistent"
    p_c, p_cnt, p_a, p_raw, mlp, _ = softmax_logprobs(tok1)
    assert p_c > 0.90 and p_cnt > p_a and mlp > 3.0 and abs(p_raw - math.exp(-0.05)) < 1e-6

    v2 = [
        {"token": "```json\n{\n", "logprob": -0.1, "top_logprobs": []},
        {"token": '  "verdict": "', "logprob": -0.1, "top_logprobs": []},
        {"token": "contrad", "logprob": -0.2, "top_logprobs": [
            {"token": "contrad", "logprob": -0.2},
            {"token": "cons", "logprob": -2.0},
        ]},
        {"token": 'icts"}', "logprob": -0.01, "top_logprobs": []},
    ]
    tok2, ok2 = find_verdict_token(v2)
    assert ok2 and tok2["token"] == "contrad"
    p_c2, p_cnt2, p_a2, _, _, _ = softmax_logprobs(tok2)
    assert p_cnt2 > p_c2 > p_a2

    # 2. Тест AUROC и risk-coverage/E-AURC
    mock_rows = [
        {"item_id": "t1", "doc_id": "d1", "label": "C", "pred_verdict": "consistent", "confidence": "0.99", "margin_lp": "5.0"},
        {"item_id": "t2", "doc_id": "d1", "label": "C", "pred_verdict": "consistent", "confidence": "0.95", "margin_lp": "3.0"},
        {"item_id": "t3", "doc_id": "d2", "label": "C", "pred_verdict": "contradicts", "confidence": "0.60", "margin_lp": "0.4"},
        {"item_id": "t4", "doc_id": "d2", "label": "C", "pred_verdict": "contradicts", "confidence": "0.55", "margin_lp": "0.2"},
    ]
    _, aurc, e_aurc, cov_max = _risk_coverage_stats(mock_rows, lambda r: r["pred_verdict"] == "contradicts")
    assert cov_max == 1.0 and abs(e_aurc) < 1e-9, f"oracle order should have E-AURC=0, got {e_aurc}"
    auc_perf = _compute_auroc([((float(r["confidence"]), float(r["margin_lp"])), 1 if r["pred_verdict"] == "consistent" else 0) for r in mock_rows])
    assert abs(auc_perf - 1.0) < 1e-9

    # 3. Полный end-to-end прогон в изолированном временном каталоге
    tmp = tempfile.mkdtemp(prefix="sel_st_", dir=os.environ.get("TMP") or tempfile.gettempdir())
    try:
        bdir = os.path.join(tmp, "bench")
        rdir = os.path.join(tmp, "runs")
        sdir = os.path.join(tmp, "scaling")
        odir = os.path.join(tmp, "selective")
        os.makedirs(bdir)
        os.makedirs(sdir)
        cb_mod.write_csv(os.path.join(sdir, "models.csv"), ["model_key"], [{"model_key": "m_test"}])
        slots, labels, hyb_rows = [], [], []
        for idx in range(20):
            sp = "dev" if idx < 10 else "test"
            iid = f"{sp}_{idx:04d}"
            lbl = "C" if idx % 2 == 0 else "X"
            did = f"doc_{(idx % 4) + 1}"
            slots.append({"item_id": iid, "split": sp, "doc_id": did})
            labels.append({"item_id": iid, "split": sp, "label": lbl})
            hv = "abstain" if idx % 5 == 0 else ("consistent" if lbl == "C" else "contradicts")
            hyb_rows.append({"item_id": iid, "verdict": hv})

            s_dir = os.path.join(rdir, "s2_m_test", sp)
            os.makedirs(s_dir, exist_ok=True)
            is_err = (idx in (2, 12))
            pred_v = "contradicts" if (lbl == "X" or is_err) else "consistent"
            lp_ok = -0.9 if is_err else -0.02
            lp_alt = -0.6 if is_err else -4.0
            payload = {
                "item_id": iid,
                "response_text": f'```json\n{{"verdict": "{pred_v}"}}\n```',
                "logprobs": {"content": [
                    {"token": '```json\n{"verdict": "', "logprob": -0.01, "top_logprobs": []},
                    {"token": pred_v, "logprob": lp_ok, "top_logprobs": [
                        {"token": pred_v, "logprob": lp_ok},
                        {"token": "consistent" if pred_v == "contradicts" else "contradicts", "logprob": lp_alt},
                    ]},
                    {"token": '"}\n```', "logprob": -0.01, "top_logprobs": []},
                ]},
            }
            with open(os.path.join(s_dir, f"{iid}.json"), "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
        cb_mod.write_csv(os.path.join(bdir, "slots.csv"), ["item_id", "split", "doc_id"], slots)
        cb_mod.write_csv(os.path.join(bdir, "labels.csv"), ["item_id", "split", "label"], labels)
        cb_mod.write_csv(os.path.join(bdir, "pred_hybrid.csv"), ["item_id", "verdict"], hyb_rows)

        extract_all(bdir, rdir, sdir, odir)
        thr = calibrate_all(bdir, odir)
        assert "m_test" in thr["models"]
        res = evaluate_all(bdir, odir)
        ent = res["models"]["m_test"]
        assert ent["lp_found_test"] == 10 and ent["auroc_c_fa_sep"] == 1.0 and abs(ent["e_aurc_c"]) < 1e-9
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("SELF-TEST PASS: token-locator=OK, softmax-margin=OK, AURC/E-AURC=OK, AUROC=OK, isolated-e2e=OK")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("extract")
    sub.add_parser("calibrate")
    sub.add_parser("evaluate")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if args.cmd == "extract":
        extract_all()
        return 0
    if args.cmd == "calibrate":
        calibrate_all()
        return 0
    if args.cmd == "evaluate":
        evaluate_all()
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
