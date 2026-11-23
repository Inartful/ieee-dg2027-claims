# -*- coding: utf-8 -*-
"""Проверка отсутствия утечки TEST-данных в датасетах WP3 (experiment/claims_bench/finetune/).

Проверяет 5 жёстких инвариантов (exit 1 при любом нарушении):
  1. Ни один doc_id из 10 TEST-документов не встречается в метаданных train*.jsonl и val_dev.jsonl.
  2. Ни один measurement_id из TEST-документов не использован в train*.jsonl и val_dev.jsonl.
  3. Нормализованный текст предложений в train*.jsonl и val_dev.jsonl имеет 0 пересечений
     с предложениями TEST из sentences.csv и sentences_templated.csv.
  4. Ни один уникальный water_body или site, встречающийся в TEST и отсутствующий в DEV/non-TEST,
     не встречается в train*.jsonl или val_dev.jsonl (ни в JSON-таргете, ни в тексте предложения).
  5. val_dev.jsonl и train*.jsonl не пересекаются по нормализованным предложениям.

Запуск:
    python _build/claims_bench_leak_check.py
    python _build/claims_bench_leak_check.py --self-test
"""
import argparse
import csv
import json
import os
import re
import sys
import unicodedata

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.path.join(ROOT, "experiment", "claims_bench")
FT_DIR = os.path.join(BENCH, "finetune")
GOLD = os.path.join(ROOT, "dataset", "regional_expansion", "gold")

FILES = ("train.jsonl", "train_50.jsonl", "train_25.jsonl", "train_nodist.jsonl", "val_dev.jsonl")
REQ_KEYS = {
    "analyte", "values", "unit", "kind", "water_body", "site",
    "years", "is_norm", "is_citation", "is_comparison_other_object",
}


def norm_sent(text):
    s = unicodedata.normalize("NFKC", text or "").lower().strip()
    s = s.replace(",", ".")
    s = re.sub(r"\s+", " ", s)
    return s


def read_csv_semi(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_sentence_from_user_msg(user_content):
    m = re.search(r"Sentence:\s*\n(.*?)\n\s*Reply with JSON only\.", user_content, re.S)
    return m.group(1).strip() if m else user_content.strip()


def load_reference_sets():
    man = json.load(open(os.path.join(BENCH, "manifest.json"), encoding="utf-8"))
    test_docs = set(man["splits"]["test"]["docs"])
    dev_docs = set(man["splits"]["dev"]["docs"])

    meas = read_csv_semi(os.path.join(GOLD, "measurements.csv"))
    wb_csv = read_csv_semi(os.path.join(GOLD, "water_bodies.csv"))
    slots = read_csv_semi(os.path.join(BENCH, "slots.csv"))
    sents = read_csv_semi(os.path.join(BENCH, "sentences.csv"))
    tsents = read_csv_semi(os.path.join(BENCH, "sentences_templated.csv"))

    test_mids = {r["measurement_id"] for r in meas if r["doc_id"] in test_docs}

    test_slot_ids = {r["item_id"] for r in slots if r["split"] == "test" or r["doc_id"] in test_docs}
    test_sents_norm = set()
    for rows in (sents, tsents):
        for r in rows:
            if r["item_id"] in test_slot_ids or r["item_id"].startswith("test_"):
                test_sents_norm.add(norm_sent(r["sentence"]))

    # Водные объекты и створы TEST vs DEV/non-TEST
    dev_slot_wbs = {r["water_body_name"].strip() for r in slots if r["split"] == "dev" and r["water_body_name"].strip()}
    non_test_meas_wbs = {
        r["water_body_raw"].strip() for r in meas if r["doc_id"] not in test_docs and r["water_body_raw"].strip()
    }
    non_test_wb_ids = {r["water_body_id"] for r in meas if r["doc_id"] not in test_docs and r["water_body_id"]}
    test_wb_ids = {r["water_body_id"] for r in meas if r["doc_id"] in test_docs and r["water_body_id"]}

    # Если объект из DEV slots (напр. other_waterbody), включаем его water_body_id и синонимы в множество DEV/non-TEST
    wb_id_all_names = {}
    for r in wb_csv:
        wid = r["water_body_id"]
        names = [r["name_ru"]] + [x.strip() for x in (r.get("synonyms") or "").split(";") if x.strip()]
        wb_id_all_names[wid] = {n for n in names if n}

    dev_slot_wb_low = {w.lower() for w in dev_slot_wbs}
    dev_all_wb_ids = set(non_test_wb_ids)
    for wid, names in wb_id_all_names.items():
        if any(n.lower() in dev_slot_wb_low for n in names):
            dev_all_wb_ids.add(wid)

    dev_nontest_wbs = set(non_test_meas_wbs) | set(dev_slot_wbs)
    for wid in dev_all_wb_ids:
        dev_nontest_wbs.update(wb_id_all_names.get(wid, ()))

    non_test_meas_all = set(non_test_meas_wbs)
    for wid in non_test_wb_ids:
        non_test_meas_all.update(wb_id_all_names.get(wid, ()))

    test_wbs_all = (
        {r["water_body_raw"].strip() for r in meas if r["doc_id"] in test_docs and r["water_body_raw"].strip()}
        | {r["water_body_name"].strip() for r in slots if r["split"] == "test" and r["water_body_name"].strip()}
    )
    test_only_wb_ids = test_wb_ids - dev_all_wb_ids
    dev_nontest_wb_lower = {w.lower() for w in dev_nontest_wbs}
    non_test_meas_wb_lower = {w.lower() for w in non_test_meas_all}

    test_only_wbs = {w for w in test_wbs_all if w.lower() not in dev_nontest_wb_lower}
    for wid in test_only_wb_ids:
        for cand in wb_id_all_names.get(wid, ()):
            if cand.lower() not in dev_nontest_wb_lower:
                test_only_wbs.add(cand)

    # Строгий список для train*: водные объекты 10 TEST-документов, отсутствующие в не-TEST measurements.csv
    test_doc_wbs = {r["water_body_raw"].strip() for r in meas if r["doc_id"] in test_docs and r["water_body_raw"].strip()}
    for wid in (test_wb_ids - non_test_wb_ids):
        test_doc_wbs.update(wb_id_all_names.get(wid, ()))
    test_strict_train_wbs = {w for w in test_doc_wbs if w.lower() not in non_test_meas_wb_lower}

    dev_nontest_sites = (
        {r["site_raw"].strip() for r in meas if r["doc_id"] not in test_docs and r["site_raw"].strip()}
        | {r["site"].strip() for r in slots if r["split"] == "dev" and r["site"].strip()}
        | dev_nontest_wbs
    )
    dev_nontest_sites_lower = {s.lower() for s in dev_nontest_sites}
    test_sites_all = (
        {r["site_raw"].strip() for r in meas if r["doc_id"] in test_docs and r["site_raw"].strip()}
        | {r["site"].strip() for r in slots if r["split"] == "test" and r["site"].strip()}
    )
    test_only_sites = {s for s in test_sites_all if s.lower() not in dev_nontest_sites_lower}

    return {
        "test_docs": test_docs,
        "dev_docs": dev_docs,
        "test_mids": test_mids,
        "test_sents_norm": test_sents_norm,
        "test_only_wbs": sorted(test_only_wbs),
        "test_strict_train_wbs": sorted(test_strict_train_wbs),
        "test_only_sites": sorted(test_only_sites),
    }


def run_checks(datasets, refs):
    """Выполняет все проверки на словаре {filename: [records]} и возвращает отчёт."""
    test_docs = refs["test_docs"]
    test_mids = refs["test_mids"]
    test_sents_norm = refs["test_sents_norm"]
    test_only_wbs_low = {w.lower() for w in refs["test_only_wbs"]}
    test_strict_train_wbs_low = {w.lower() for w in refs["test_strict_train_wbs"]}
    test_only_sites_low = {s.lower() for s in refs["test_only_sites"]}

    # Длинные токены (>= 5 симв.) для подстрочного поиска в тексте предложений
    wb_sub_pats = [
        (w, re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])" + re.escape(w) + r"(?![A-Za-zА-Яа-яЁё0-9])", re.I))
        for w in refs["test_only_wbs"] if len(w) >= 5
    ]
    site_sub_pats = [
        (s, re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])" + re.escape(s) + r"(?![A-Za-zА-Яа-яЁё0-9])", re.I))
        for s in refs["test_only_sites"] if len(s) >= 5
    ]

    v_doc = []
    v_mid = []
    v_sent_test = []
    v_wb_site = []
    v_wb_train_strict = []
    v_schema = []

    file_stats = {}
    val_norms = set()
    train_norms = {}

    for fname, rows in datasets.items():
        file_stats[fname] = len(rows)
        sent_set = set()
        for idx, rec in enumerate(rows):
            msgs = rec.get("messages") or []
            if len(msgs) != 3 or msgs[0].get("role") != "system" or msgs[1].get("role") != "user" or msgs[2].get("role") != "assistant":
                v_schema.append((fname, idx, "bad messages structure"))
                continue
            try:
                tgt = json.loads(msgs[2]["content"])
            except Exception as exc:
                v_schema.append((fname, idx, f"invalid json: {exc}"))
                continue
            if set(tgt.keys()) != REQ_KEYS:
                v_schema.append((fname, idx, f"bad keys: {sorted(tgt.keys())}"))
                continue

            meta = rec.get("meta") or {}
            doc_id = meta.get("doc_id")
            if doc_id in test_docs:
                v_doc.append((fname, idx, doc_id))
            # Также проверяем случайное упоминание TEST doc_id в строковых полях meta
            meta_str = json.dumps({k: v for k, v in meta.items() if k != "sentence"}, ensure_ascii=False)
            for td in test_docs:
                if re.search(rf"(?<![A-Za-z0-9\-]){re.escape(td)}(?![A-Za-z0-9\-])", meta_str):
                    v_doc.append((fname, idx, f"meta_mention:{td}"))

            for mid in meta.get("measurement_ids") or []:
                if mid in test_mids:
                    v_mid.append((fname, idx, mid))

            sent = extract_sentence_from_user_msg(msgs[1]["content"])
            ns = norm_sent(sent)
            sent_set.add(ns)
            if ns in test_sents_norm:
                v_sent_test.append((fname, idx, sent))

            wb_val = (tgt.get("water_body") or "").strip().lower()
            site_val = (tgt.get("site") or "").strip().lower()
            if wb_val and wb_val in test_only_wbs_low:
                v_wb_site.append((fname, idx, f"wb:{wb_val}"))
            if site_val and site_val in test_only_sites_low:
                v_wb_site.append((fname, idx, f"site:{site_val}"))

            if fname.startswith("train") and wb_val and wb_val in test_strict_train_wbs_low:
                v_wb_train_strict.append((fname, idx, f"train_wb:{wb_val}"))

            for orig, pat in wb_sub_pats:
                if pat.search(sent):
                    v_wb_site.append((fname, idx, f"sent_wb:{orig}"))
            for orig, pat in site_sub_pats:
                if pat.search(sent):
                    v_wb_site.append((fname, idx, f"sent_site:{orig}"))

        if fname == "val_dev.jsonl":
            val_norms = sent_set
        elif fname.startswith("train"):
            train_norms[fname] = sent_set

    v_val_train = []
    for fname, tset in train_norms.items():
        overlap = val_norms & tset
        if overlap:
            for s in sorted(overlap)[:10]:
                v_val_train.append((fname, s))

    checks = {
        "no_test_doc_id": {"violations": len(v_doc), "samples": v_doc[:10]},
        "no_test_measurement_id": {"violations": len(v_mid), "samples": v_mid[:10]},
        "no_test_sentence_overlap": {"violations": len(v_sent_test), "samples": v_sent_test[:10]},
        "no_test_only_wb_or_site": {"violations": len(v_wb_site), "samples": v_wb_site[:10]},
        "no_test_wb_in_train_strict": {"violations": len(v_wb_train_strict), "samples": v_wb_train_strict[:10]},
        "no_val_dev_train_overlap": {"violations": len(v_val_train), "samples": v_val_train[:10]},
        "valid_schema": {"violations": len(v_schema), "samples": v_schema[:10]},
    }
    total_violations = sum(c["violations"] for c in checks.values())
    return {
        "status": "PASS" if total_violations == 0 else "FAIL",
        "total_violations": total_violations,
        "files_checked": file_stats,
        "reference_counts": {
            "test_docs": len(test_docs),
            "test_measurement_ids": len(test_mids),
            "test_normalized_sentences": len(test_sents_norm),
            "test_only_water_bodies": len(refs["test_only_wbs"]),
            "test_only_sites": len(refs["test_only_sites"]),
        },
        "checks": checks,
    }


def run_self_test():
    refs = load_reference_sets()
    valid_target = {
        "analyte": "меди", "values": [0.01], "unit": "мг/л", "kind": "value",
        "water_body": None, "site": None, "years": [2020],
        "is_norm": False, "is_citation": False, "is_comparison_other_object": False,
    }

    def mk_rec(sent, doc_id="D02", mids=None, tgt=None):
        t = dict(valid_target, **(tgt or {}))
        return {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": f"Sentence:\n{sent}\n\nReply with JSON only."},
                {"role": "assistant", "content": json.dumps(t, ensure_ascii=False)},
            ],
            "meta": {"doc_id": doc_id, "measurement_ids": mids or []},
        }

    # 1. Чистый набор должен проходить
    clean = {
        "train.jsonl": [mk_rec("Содержание меди составило 0,01 мг/л.")],
        "val_dev.jsonl": [mk_rec("В пробах определена концентрация меди 0,02 мг/л.")],
    }
    r_clean = run_checks(clean, refs)
    assert r_clean["status"] == "PASS", f"Expected clean PASS, got {r_clean}"

    # 2. Утечка test doc_id
    bad_doc = dict(clean, **{"train.jsonl": [mk_rec("Содержание меди 0,01 мг/л.", doc_id=sorted(refs["test_docs"])[0])]})
    assert run_checks(bad_doc, refs)["checks"]["no_test_doc_id"]["violations"] > 0

    # 3. Утечка test measurement_id
    bad_mid = dict(clean, **{"train.jsonl": [mk_rec("Содержание меди 0,01 мг/л.", mids=[sorted(refs["test_mids"])[0]])]})
    assert run_checks(bad_mid, refs)["checks"]["no_test_measurement_id"]["violations"] > 0

    # 4. Утечка предложения TEST (с заменой точки/запятой и лишним пробелом)
    any_test_sent = sorted(refs["test_sents_norm"])[0].replace(".", ",")
    bad_sent = dict(clean, **{"train.jsonl": [mk_rec("  " + any_test_sent.upper() + "  ")]})
    assert run_checks(bad_sent, refs)["checks"]["no_test_sentence_overlap"]["violations"] > 0

    # 5. Утечка TEST-уникального водоёма / створа
    any_test_wb = [w for w in refs["test_only_wbs"] if len(w) >= 5][0]
    bad_wb = dict(clean, **{"train.jsonl": [mk_rec(f"В {any_test_wb} медь 0,01 мг/л.", tgt={"water_body": any_test_wb})]})
    assert run_checks(bad_wb, refs)["checks"]["no_test_only_wb_or_site"]["violations"] > 0

    # 6. Пересечение val_dev и train
    bad_ov = {
        "train.jsonl": [mk_rec("Одинаковое предложение 0,01 мг/л.")],
        "val_dev.jsonl": [mk_rec("Одинаковое предложение 0.01 мг/л.")],
    }
    assert run_checks(bad_ov, refs)["checks"]["no_val_dev_train_overlap"]["violations"] > 0

    print("SELF-TEST PASS: all 5 leak detectors verified")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default=os.path.join(FT_DIR, "leak_check.json"))
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    refs = load_reference_sets()
    datasets = {}
    for fn in FILES:
        p = os.path.join(FT_DIR, fn)
        if not os.path.exists(p):
            print("Missing dataset file:", p, file=sys.stderr)
            return 1
        datasets[fn] = read_jsonl(p)

    report = run_checks(datasets, refs)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print("Leak check status:", report["status"], "| total_violations:", report["total_violations"])
    for cname, info in report["checks"].items():
        print(f"  {cname:30s}: {info['violations']} violations")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
