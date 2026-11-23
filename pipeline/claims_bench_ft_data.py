# -*- coding: utf-8 -*-
"""Генератор обучающего и валидационного датасетов для WP3 (обучаемый парсер S3).

Строго исключает 10 TEST-документов из manifest.json и все TEST-уникальные водные
объекты/створы. Источники: не-TEST строки gold/measurements.csv, DEV-сплит
experiment/claims_bench/slots.csv + sentences.csv (val_dev.jsonl) и
sentences_templated.csv (в train), а также синтетическая генерация по шаблонам
из experiment/claims_bench/finetune/templates_ru.json.

Запуск:
    python _build/claims_bench_ft_data.py
    python _build/claims_bench_ft_data.py --self-test
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.path.join(ROOT, "experiment", "claims_bench")
FT_DIR = os.path.join(BENCH, "finetune")
GOLD = os.path.join(ROOT, "dataset", "regional_expansion", "gold")
KB = os.path.join(ROOT, "kb")
PROMPTS = os.path.join(BENCH, "prompts")

DEFAULT_SEED = 20261119
DEFAULT_TARGET_TRAIN = 3200
REQ_KEYS = (
    "analyte", "values", "unit", "kind", "water_body", "site",
    "years", "is_norm", "is_citation", "is_comparison_other_object",
)
VALID_KINDS = ("value", "max", "range", "bound")


def norm_sent(text):
    """Нормализация предложения для проверки отсутствия дублей и утечек."""
    s = unicodedata.normalize("NFKC", text or "").lower().strip()
    s = s.replace(",", ".")
    s = re.sub(r"\s+", " ", s)
    return s


def read_csv_semi(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read().strip("\n")


def load_resources():
    man = json.load(open(os.path.join(BENCH, "manifest.json"), encoding="utf-8"))
    tmpl_cfg = json.load(open(os.path.join(FT_DIR, "templates_ru.json"), encoding="utf-8"))
    eq_cfg = json.load(open(os.path.join(KB, "equivalence_classes.json"), encoding="utf-8"))
    analytes = read_csv_semi(os.path.join(GOLD, "analytes.csv"))
    norms = read_csv_semi(os.path.join(KB, "norms_pdk.csv"))
    wb_rows = read_csv_semi(os.path.join(GOLD, "water_bodies.csv"))
    meas_rows = read_csv_semi(os.path.join(GOLD, "measurements.csv"))
    slot_rows = read_csv_semi(os.path.join(BENCH, "slots.csv"))
    label_rows = read_csv_semi(os.path.join(BENCH, "labels.csv"))
    sent_rows = read_csv_semi(os.path.join(BENCH, "sentences.csv"))
    tmpl_sent_rows = read_csv_semi(os.path.join(BENCH, "sentences_templated.csv"))
    sys_prompt = read_text(os.path.join(PROMPTS, "s3_parser_system.txt"))
    user_tmpl = read_text(os.path.join(PROMPTS, "s3_parser_user.txt"))
    return {
        "manifest": man,
        "cfg": tmpl_cfg,
        "eq": eq_cfg,
        "analytes": analytes,
        "norms": norms,
        "wb_rows": wb_rows,
        "meas_rows": meas_rows,
        "slot_rows": slot_rows,
        "label_rows": label_rows,
        "sent_rows": sent_rows,
        "tmpl_sent_rows": tmpl_sent_rows,
        "sys_prompt": sys_prompt,
        "user_tmpl": user_tmpl,
    }


def make_messages(sys_prompt, user_tmpl, sentence, target_obj):
    user_msg = user_tmpl.replace("{{SENTENCE}}", sentence)
    assistant_msg = json.dumps(target_obj, ensure_ascii=False)
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": assistant_msg},
    ]


def validate_target_obj(obj, sentence):
    if set(obj.keys()) != set(REQ_KEYS):
        raise ValueError("Invalid keys: %r" % (list(obj.keys()),))
    if obj["kind"] not in VALID_KINDS:
        raise ValueError("Invalid kind: %r" % obj["kind"])
    if not isinstance(obj["values"], list) or not obj["values"]:
        raise ValueError("Empty values: %r" % (obj["values"],))
    if obj["kind"] == "range" and len(obj["values"]) != 2:
        raise ValueError("Range must have 2 values: %r" % (obj["values"],))
    if obj["kind"] != "range" and len(obj["values"]) != 1:
        raise ValueError("Non-range must have 1 value: %r" % (obj["values"],))
    for v in obj["values"]:
        if not isinstance(v, (int, float)):
            raise ValueError("Non-numeric value: %r" % (v,))
    if not isinstance(obj["years"], list) or any(not isinstance(y, int) for y in obj["years"]):
        raise ValueError("Invalid years: %r" % (obj["years"],))
    for bkey in ("is_norm", "is_citation", "is_comparison_other_object"):
        if not isinstance(obj[bkey], bool):
            raise ValueError("Expected bool for %s" % bkey)
    s_low = sentence.lower()
    if obj["analyte"] is not None:
        if obj["analyte"].lower() not in s_low:
            raise ValueError("Analyte %r not found in %r" % (obj["analyte"], sentence))
    if obj["unit"] is not None:
        if obj["unit"].lower() not in s_low:
            raise ValueError("Unit %r not found in %r" % (obj["unit"], sentence))


def build_analyte_catalog(res):
    """Объединяет аналиты из analytes.csv, equivalence_classes.json, norms_pdk.csv и templates_ru.json."""
    cfg = res["cfg"]
    aliases = cfg["analyte_id_aliases"]
    catalog = {}

    for row in res["analytes"]:
        aid = row["canonical_id"]
        catalog[aid] = {
            "aid": aid,
            "name_ru": row["name_ru"],
            "unit_id": row["unit_id"],
            "group": row["group"],
            "formula": row["formula"] if row["formula"] != "-" else "",
            "forms": list(cfg["analyte_forms"].get(aid, [])),
            "norms": [],
        }
        if row["name_ru"]:
            catalog[aid]["forms"].append(row["name_ru"])

    for row in res["norms"]:
        raw_id = row["canonical_id"]
        aid = aliases.get(raw_id, raw_id)
        if aid not in catalog:
            catalog[aid] = {
                "aid": aid,
                "name_ru": row["name_ru"],
                "unit_id": "MGL",
                "group": row["group"] or "inorganic",
                "formula": row["formula"] if row["formula"] != "-" else "",
                "forms": list(cfg["analyte_forms"].get(aid, [])),
                "norms": [],
            }
        entry = catalog[aid]
        if row.get("name_ru"):
            entry["forms"].append(row["name_ru"])
        for syn in (row.get("synonyms") or "").split("|"):
            syn = syn.strip()
            if syn and len(syn) >= 2:
                entry["forms"].append(syn)
        for pkey in ("pdk_fishery", "pdk_drinking"):
            pv = (row.get(pkey) or "").strip()
            if re.fullmatch(r"\d+(?:\.\d+)?", pv):
                entry["norms"].append((float(pv), row["unit_canonical"], pkey))

    for tc in res["eq"].get("term_classes", {}).values():
        aid = aliases.get(tc["canonical_id"], tc["canonical_id"])
        if aid in catalog:
            for sf in tc.get("surface_forms") or []:
                if not sf or sf == "-":
                    continue
                # Исключаем казахские специфические буквы и чисто англоязычные длинные фразы из RU-шаблонов
                if re.search(r"[әғқңөұүһіӘҒҚҢӨҰҮҺІ]", sf):
                    continue
                if re.fullmatch(r"[A-Za-z\s\(\)\-]+", sf) and len(sf) > 6:
                    continue
                catalog[aid]["forms"].append(sf)

    # Очистка и дедупликация форм (сохраняем порядок)
    for aid, info in catalog.items():
        seen = set()
        clean = []
        for frm in info["forms"]:
            f_clean = frm.strip()
            if not f_clean or f_clean.lower() in seen:
                continue
            if re.search(r"[әғқңөұүһіӘҒҚҢӨҰҮҺІ]", f_clean):
                continue
            seen.add(f_clean.lower())
            clean.append(f_clean)
        info["forms"] = clean
    return catalog


def find_exact_slice(sentence, candidates, extend_word=False):
    """Ищет самую длинную подходящую подстроку в предложении (возвращает точный срез)."""
    s_norm = unicodedata.normalize("NFKC", sentence)
    s_low = s_norm.lower()
    ordered = sorted({c for c in candidates if c}, key=len, reverse=True)
    for cand in ordered:
        c_norm = unicodedata.normalize("NFKC", cand).lower()
        idx = s_low.find(c_norm)
        if idx >= 0:
            before_ok = idx == 0 or not s_low[idx - 1].isalnum()
            end_idx = idx + len(c_norm)
            after_ok = end_idx == len(s_low) or not s_low[end_idx].isalnum()
            if len(c_norm) <= 3 and not (before_ok and after_ok):
                continue
            if not extend_word and not (before_ok and after_ok):
                continue
            if extend_word and len(c_norm) >= 4:
                while end_idx < len(s_norm) and (s_norm[end_idx].isalnum() or s_norm[end_idx] == "-"):
                    end_idx += 1
            if len(s_norm) == len(sentence):
                return sentence[idx:end_idx]
            return s_norm[idx:end_idx]
    return None


def extract_analyte_from_sent(sentence, aid, catalog, slot_name_ru):
    info = catalog.get(aid, {})
    cands = list(info.get("forms", []))
    if slot_name_ru:
        cands.append(slot_name_ru)
    found = find_exact_slice(sentence, cands, extend_word=True)
    if found:
        return found
    # Фоллбэк: поиск по основе слов
    s_low = sentence.lower()
    for cand in sorted(cands, key=len, reverse=True):
        parts = [re.escape(w[:max(4, len(w) - 2)]) + r"[а-яёa-z0-9]*" for w in cand.lower().split() if len(w) >= 3]
        if not parts:
            continue
        pat = r"\s+".join(parts)
        m = re.search(pat, s_low)
        if m:
            return sentence[m.start():m.end()]
    return slot_name_ru or aid


def extract_unit_from_sent(sentence, val_str, unit_list):
    """Извлекает точную единицу измерения, как она написана в предложении."""
    # 1. Ищем сразу после числа (с точкой или запятой)
    v_esc = re.escape(val_str).replace(r"\.", r"[.,]")
    unit_alt = "|".join(re.escape(u) for u in sorted(unit_list, key=len, reverse=True))
    m = re.search(rf"{v_esc}\s*({unit_alt})(?![A-Za-zА-Яа-яЁё0-9])", sentence, re.I)
    if m:
        return m.group(1)
    # 2. Общий поиск в предложении (на случай инверсии)
    found = find_exact_slice(sentence, unit_list)
    return found


def extract_wb_from_sent(sentence, wb_slot, wb_variants, wb_csv_rows):
    if not wb_slot:
        return None
    cands = [wb_slot] + list(wb_variants.get(wb_slot, []))
    for r in wb_csv_rows:
        names = [r["name_ru"]] + [x.strip() for x in (r.get("synonyms") or "").split(";") if x.strip()]
        if wb_slot in names or wb_slot.lower() in [n.lower() for n in names]:
            cands.extend(names)
    found = find_exact_slice(sentence, cands)
    if found:
        return found
    # Морфологический фоллбэк: например "Ынтымакском водохранилище" / "каналах сточных вод"
    tokens = [w for w in re.findall(r"[A-Za-zА-Яа-яЁё0-9\-]+", wb_slot) if len(w) >= 3]
    if tokens:
        last_tok = tokens[-1]
        if last_tok == "вдхр" and len(tokens) >= 2:
            stem_main = tokens[0][:max(4, len(tokens[0]) - 2)]
            m = re.search(rf"(?:[А-ЯЁа-яё]+\s+)?{re.escape(stem_main)}[а-яё]*\s+водохранилищ[а-яё]*", sentence, re.I)
            if m:
                return m.group(0)
        stem_pat = r".{0,25}".join(re.escape(t[:max(4, len(t) - 2)]) + r"[а-яёa-z]*" for t in tokens)
        m = re.search(stem_pat, sentence, re.I)
        if m:
            return m.group(0)
    return None


def extract_site_from_sent(sentence, wb_slot, site_slot, site_phrases):
    if not site_slot or site_slot.strip() == (wb_slot or "").strip():
        return None
    # Если есть явный код станции в скобках вроде (Brazh 3)
    m_code = re.search(r"\b(Brazh\s+\d+)\b", sentence)
    if m_code and m_code.group(1).lower() in site_slot.lower():
        return m_code.group(1)
    cands = [site_slot] + list(site_phrases)
    # Проверяем только те фразы, которые реально относятся к site_slot
    relevant = [c for c in cands if c.lower()[:4] in site_slot.lower() or site_slot.lower()[:4] in c.lower()]
    if not relevant:
        relevant = [site_slot]
    found = find_exact_slice(sentence, relevant)
    if found:
        return found
    return None


def extract_years_from_sent(sentence, slot_kind):
    if slot_kind == "norm":
        return []
    # Убираем цитатные конструкции вида [Автор, 2021] или (Автор, 2014), чтобы не брать год публикации как год пробы
    cleaned = re.sub(r"\[[^\]]*\]", " ", sentence)
    cleaned = re.sub(r"\([^()]*[A-Za-zА-Яа-яЁё][^()]*\b(?:19|20)\d{2}[a-zа-я]?\s*\)", " ", cleaned)
    yrs = set()
    for m in re.finditer(r"\b((?:19|20)\d{2})\s*[–—\-]\s*((?:19|20)\d{2})\s*гг?\b", cleaned):
        y0, y1 = int(m.group(1)), int(m.group(2))
        if 1950 <= y0 <= y1 <= 2030 and (y1 - y0) <= 15:
            for yr in range(y0, y1 + 1):
                yrs.add(yr)
    for m in re.finditer(r"\b((?:19|20)\d{2})\b", cleaned):
        yr = int(m.group(1))
        if 1950 <= yr <= 2030:
            yrs.add(yr)
    return sorted(yrs)


def parse_num_val(val_str):
    v = float(val_str)
    return int(v) if v.is_integer() and "." not in val_str else v


def build_dev_target(sentence, slot, label_row, catalog, res):
    cfg = res["cfg"]
    sk = slot["slot_kind"]
    val = parse_num_val(slot["value_to_express"])
    unit = extract_unit_from_sent(sentence, slot["value_to_express"], cfg["unit_extract_order"])
    analyte = extract_analyte_from_sent(sentence, slot["analyte_id"], catalog, slot["analyte_name_ru"])
    wb = extract_wb_from_sent(sentence, slot["water_body_name"], cfg["wb_prepositional_variants"], res["wb_rows"])
    if wb and slot["water_body_name"] and wb.lower().startswith("старом"):
        wb = slot["water_body_name"]
    site = extract_site_from_sent(sentence, slot["water_body_name"], slot["site"], cfg["dev_site_phrases"])
    years = extract_years_from_sent(sentence, sk)
    kind = "max" if sk == "own_max" else "value"
    target = {
        "analyte": analyte,
        "values": [val],
        "unit": unit,
        "kind": kind,
        "water_body": wb,
        "site": site,
        "years": years,
        "is_norm": sk == "norm",
        "is_citation": sk == "citation",
        "is_comparison_other_object": sk == "other_waterbody",
    }
    validate_target_obj(target, sentence)
    return target


def fmt_number(val, rng, decimals=None):
    """Форматирует число с вариацией точка/запятая."""
    if decimals is None:
        if val >= 100:
            s = f"{val:.1f}" if abs(val - round(val)) > 1e-6 else f"{int(round(val))}"
        elif val >= 1:
            s = f"{val:.2f}".rstrip("0").rstrip(".")
        elif val >= 0.01:
            s = f"{val:.3f}".rstrip("0").rstrip(".")
        else:
            s = f"{val:.5f}".rstrip("0").rstrip(".")
    else:
        s = f"{val:.{decimals}f}".rstrip("0").rstrip(".")
    if not s or s == "-0":
        s = "0"
    num_val = int(s) if "." not in s else float(s)
    disp = s.replace(".", ",") if (rng.random() < 0.72 and "." in s) else s
    return num_val, disp


def choose_unit_and_value(aid, info, base_val, rng, cfg):
    """Выбирает единицу измерения (включая конверсии, квалификаторы формы и т.д.)."""
    uid = info["unit_id"]
    if aid in cfg["units_special"]:
        unit = rng.choice(cfg["units_special"][aid])
        return unit, base_val

    if uid == "MGEQ_L":
        unit = rng.choice(cfg["units_hardness"])
        return unit, base_val

    roll = rng.random()
    if aid in cfg["nitrogen_analytes"] and roll < 0.32:
        unit = rng.choice(cfg["units_nitrogen"])
        return unit, base_val
    if aid in cfg["oxygen_demand_analytes"] and roll < 0.55:
        unit = rng.choice(cfg["units_oxygen_demand"])
        return unit, base_val
    if info["group"] in cfg["solid_capable_groups"] and roll < 0.08:
        unit = rng.choice(cfg["units_solid"])
        if unit.startswith("г/"):
            return unit, base_val * 0.001
        if unit.startswith("мкг/"):
            return unit, base_val * 1000.0
        return unit, base_val

    if uid == "MCGL" or (base_val < 0.05 and rng.random() < 0.45):
        unit = rng.choice(cfg["units_mass_mcg_l"])
        return unit, base_val * 1000.0
    if uid == "G_L" or (base_val >= 100.0 and rng.random() < 0.45):
        unit = rng.choice(cfg["units_mass_g_l"])
        return unit, base_val * 0.001
    unit = rng.choice(cfg["units_mass_mg_l"])
    return unit, base_val


def render_location(wb_form, site_str, rng):
    """Собирает естественные локативные вставки без утечки TEST-объектов."""
    if site_str and rng.random() < 0.65:
        loc_in = f"в {wb_form} ({site_str})" if rng.random() < 0.5 else f"на участке {site_str} ({wb_form})"
        loc_prep = f"В {wb_form} ({site_str})" if rng.random() < 0.5 else f"На створе {site_str} ({wb_form})"
        loc_gen = f"из {wb_form} ({site_str})"
        site_paren = f", {site_str}"
        used_site = site_str
    else:
        loc_in = f"в {wb_form}" if rng.random() < 0.7 else f"в воде {wb_form}"
        loc_prep = f"В {wb_form}" if rng.random() < 0.7 else f"В воде {wb_form}"
        loc_gen = f"из {wb_form}"
        site_paren = ""
        used_site = None
    return loc_in, loc_prep, loc_gen, site_paren, used_site


def render_period(years_list, rng):
    if not years_list or rng.random() < 0.14:
        return "", "", "", []
    if len(years_list) >= 2:
        y0, y1 = years_list[0], years_list[-1]
        p_in = f" в {y0}–{y1} гг."
        p_cap = f"В {y0}–{y1} гг. "
        p_comma = f", {y0}–{y1} гг."
        return p_in, p_cap, p_comma, list(range(y0, y1 + 1))
    yr = years_list[0]
    mode = rng.random()
    if mode < 0.55:
        return f" в {yr} г.", f"В {yr} г. ", f", {yr} г.", [yr]
    if mode < 0.8:
        months = ["июле", "августе", "сентябре", "мае", "октябре"]
        mon = rng.choice(months)
        return f" в {mon} {yr} г.", f"В {mon} {yr} г. ", f", {mon} {yr} г.", [yr]
    day = rng.randint(10, 28)
    mon_num = rng.randint(5, 10)
    return f" {day:02d}.{mon_num:02d}.{yr}", f"{day:02d}.{mon_num:02d}.{yr} ", f", {day:02d}.{mon_num:02d}.{yr}", [yr]


def generate_dataset(seed=DEFAULT_SEED, target_train=DEFAULT_TARGET_TRAIN):
    rng = random.Random(seed)
    res = load_resources()
    cfg = res["cfg"]
    man = res["manifest"]
    test_docs = set(man["splits"]["test"]["docs"])
    catalog = build_analyte_catalog(res)

    # Строго не-TEST измерения
    non_test_meas = [r for r in res["meas_rows"] if r["doc_id"] not in test_docs]
    test_meas = [r for r in res["meas_rows"] if r["doc_id"] in test_docs]

    non_test_wb_ids = {r["water_body_id"] for r in non_test_meas if r["water_body_id"]}
    test_wb_ids = {r["water_body_id"] for r in test_meas if r["water_body_id"]}
    non_test_wb_raw = {r["water_body_raw"] for r in non_test_meas if r["water_body_raw"].strip()}
    test_wb_raw = {r["water_body_raw"] for r in test_meas if r["water_body_raw"].strip()}
    non_test_sites = {r["site_raw"] for r in non_test_meas if r["site_raw"].strip()}
    test_sites = {r["site_raw"] for r in test_meas if r["site_raw"].strip()}

    # Дополнительно учитываем TEST slots (чтобы не взять в генерацию ни один TEST-уникальный объект)
    test_slot_wbs = {r["water_body_name"] for r in res["slot_rows"] if r["split"] == "test" and r["water_body_name"].strip()}
    test_slot_sites = {r["site"] for r in res["slot_rows"] if r["split"] == "test" and r["site"].strip()}
    forbidden_wb_ids = test_wb_ids - non_test_wb_ids
    forbidden_wb_names = (test_wb_raw | test_slot_wbs) - non_test_wb_raw
    forbidden_sites = (test_sites | test_slot_sites) - non_test_sites

    # Пул не-TEST водных объектов и их безопасных створов
    doc_wb_pool = defaultdict(list)
    wb_sites_pool = defaultdict(set)
    doc_years_pool = defaultdict(set)
    aid_meas_pool = defaultdict(list)

    for r in non_test_meas:
        doc = r["doc_id"]
        wb_id = r["water_body_id"]
        wb_raw = r["water_body_raw"].strip()
        if wb_id in forbidden_wb_ids or wb_raw in forbidden_wb_names or not wb_raw:
            continue
        site = r["site_raw"].strip()
        if site in forbidden_sites or site == wb_raw:
            site = ""
        doc_wb_pool[doc].append((wb_id, wb_raw))
        if site:
            wb_sites_pool[wb_raw].add(site)
        if r.get("year", "").isdigit():
            doc_years_pool[doc].add(int(r["year"]))

        val_f = None
        if r.get("value_mg_l", "").strip():
            try:
                val_f = float(r["value_mg_l"])
            except ValueError:
                val_f = None
        elif r.get("value", "").strip():
            try:
                val_f = float(r["value"])
            except ValueError:
                val_f = None
        if val_f is not None and val_f > 0:
            aid_meas_pool[r["analyte_id"]].append({
                "doc_id": doc,
                "measurement_id": r["measurement_id"],
                "wb_id": wb_id,
                "wb_raw": wb_raw,
                "site": site,
                "year": int(r["year"]) if r.get("year", "").isdigit() else 2023,
                "val_mg_l": val_f,
            })

    safe_wbs = sorted({(wb_id, wb_raw) for lst in doc_wb_pool.values() for wb_id, wb_raw in lst})
    safe_docs = sorted(doc_wb_pool.keys())

    # 1. val_dev.jsonl (строго 134 DEV-пункта из sentences.csv)
    slots_by_id = {r["item_id"]: r for r in res["slot_rows"] if r["split"] == "dev"}
    labels_by_id = {r["item_id"]: r for r in res["label_rows"] if r["split"] == "dev"}
    sents_by_id = {r["item_id"]: r["sentence"] for r in res["sent_rows"] if r["item_id"].startswith("dev_")}
    tsents_by_id = {r["item_id"]: r["sentence"] for r in res["tmpl_sent_rows"] if r["item_id"].startswith("dev_")}

    val_dev_records = []
    val_dev_norms = set()
    for iid in sorted(slots_by_id):
        sent = sents_by_id[iid]
        slot = slots_by_id[iid]
        lab = labels_by_id[iid]
        target = build_dev_target(sent, slot, lab, catalog, res)
        mids = [m for m in (lab.get("source_measurement_ids") or "").split("|") if m]
        rec = {
            "messages": make_messages(res["sys_prompt"], res["user_tmpl"], sent, target),
            "meta": {
                "source": "dev_sentences",
                "item_id": iid,
                "doc_id": slot["doc_id"],
                "analyte_id": slot["analyte_id"],
                "slot_kind": slot["slot_kind"],
                "kind": target["kind"],
                "unit": target["unit"],
                "is_distractor": target["is_norm"] or target["is_citation"] or target["is_comparison_other_object"],
                "measurement_ids": mids,
                "sentence": sent,
                "target": target,
            },
        }
        val_dev_records.append(rec)
        val_dev_norms.add(norm_sent(sent))

    # 2. DEV-часть sentences_templated.csv (в train, кроме пересечений с TEST-водоёмами и val_dev)
    train_records = []
    seen_train_norms = set(val_dev_norms)
    skipped_templ = []
    for iid in sorted(slots_by_id):
        sent = tsents_by_id[iid]
        slot = slots_by_id[iid]
        lab = labels_by_id[iid]
        # Исключаем other_waterbody-дистракторы из templated, если их водоём встречается в TEST-доках/слотах
        if slot["water_body_name"].strip() in forbidden_wb_names:
            skipped_templ.append((iid, slot["water_body_name"]))
            continue
        ns = norm_sent(sent)
        if ns in seen_train_norms:
            continue
        target = build_dev_target(sent, slot, lab, catalog, res)
        mids = [m for m in (lab.get("source_measurement_ids") or "").split("|") if m]
        train_records.append({
            "messages": make_messages(res["sys_prompt"], res["user_tmpl"], sent, target),
            "meta": {
                "source": "dev_templated",
                "item_id": iid,
                "doc_id": slot["doc_id"],
                "analyte_id": slot["analyte_id"],
                "slot_kind": slot["slot_kind"],
                "kind": target["kind"],
                "unit": target["unit"],
                "is_distractor": target["is_norm"] or target["is_citation"] or target["is_comparison_other_object"],
                "measurement_ids": mids,
                "sentence": sent,
                "target": target,
            },
        })
        seen_train_norms.add(ns)

    # 3. Синтетическая генерация (покрытие всех аналитов, 4 kind, всех единиц, дистракторов и лишних чисел)
    all_aids = sorted(catalog.keys())
    # Сложные аналиты из posthoc.md получают повышенный вес при выборке (читаются из JSON-конфига)
    priority_aids = [a for a in cfg.get("priority_analytes", []) if a in catalog]

    # Сбалансированное расписание категорий: гарантируем минимум по 15 примеров на каждый из 73 аналитов
    category_weights = [
        ("own_value", 0.34),
        ("own_max", 0.18),
        ("own_range", 0.13),
        ("own_bound", 0.13),
        ("norm", 0.08),
        ("citation", 0.07),
        ("other_object", 0.04),
        ("other_year", 0.03),
    ]
    cat_names, cat_probs = zip(*category_weights)

    # Формируем очередь аналитов: сначала по 16 проходов по всем 73 аналитам (~1168), далее взвешенная выборка с упором на сложные
    aid_queue = []
    for _ in range(16):
        shuffled = list(all_aids)
        rng.shuffle(shuffled)
        aid_queue.extend(shuffled)
    while len(aid_queue) < target_train + 800:
        if rng.random() < 0.52 and priority_aids:
            aid_queue.append(rng.choice(priority_aids))
        else:
            aid_queue.append(rng.choice(all_aids))

    synth_idx = 0
    q_pos = 0
    attempts = 0
    max_attempts = target_train * 12

    while len(train_records) < target_train and attempts < max_attempts:
        attempts += 1
        aid = aid_queue[q_pos % len(aid_queue)]
        q_pos += 1
        info = catalog[aid]
        cat = rng.choices(cat_names, cat_probs)[0]

        # Некоторые физические/индексные аналиты не имеют норм ПДК — подменяем категорию
        if cat == "norm" and not info["norms"] and info["unit_id"] not in ("MGL", "MCGL", "G_L", "MGEQ_L"):
            cat = "own_value"

        analyte_str = rng.choice(info["forms"]) if info["forms"] else info["name_ru"]

        # Выбор документа, водоёма, створа, базового значения и периода (строго не-TEST)
        pool = aid_meas_pool.get(aid, [])
        if pool and rng.random() < 0.72:
            m_row = rng.choice(pool)
            doc_id = m_row["doc_id"]
            wb_raw = m_row["wb_raw"]
            site_cand = m_row["site"]
            base_val = m_row["val_mg_l"] * rng.uniform(0.6, 1.6)  # лёгкая вариация, чтобы не зубрить точные DEV-числа
            mids = [m_row["measurement_id"]]
            base_year = m_row["year"]
        else:
            doc_id = rng.choice(safe_docs)
            _, wb_raw = rng.choice(doc_wb_pool[doc_id])
            sites_for_wb = sorted(wb_sites_pool.get(wb_raw, ()))
            site_cand = rng.choice(sites_for_wb) if sites_for_wb else ""
            lo_r, hi_r = cfg["fallback_ranges_mg_l"].get(aid, [0.005, 1.5])
            base_val = rng.uniform(lo_r, hi_r)
            mids = []
            yrs_doc = sorted(doc_years_pool.get(doc_id, {2023}))
            base_year = rng.choice(yrs_doc)

        wb_vars = cfg["wb_prepositional_variants"].get(wb_raw, [wb_raw])
        wb_str = rng.choice(wb_vars)

        # Норматив
        if cat == "norm":
            if info["norms"]:
                nv, nu, _ = rng.choice(info["norms"])
                unit_str = nu.replace("мг/дм3", rng.choice(cfg["units_mass_mg_l"]))
                val_num, val_disp = fmt_number(nv, rng)
            else:
                unit_str, u_val = choose_unit_and_value(aid, info, base_val, rng, cfg)
                val_num, val_disp = fmt_number(u_val, rng)
            norm_lbl = rng.choice(cfg["norm_labels"])
            tmpl = rng.choice(cfg["templates"]["norm"])
            sent = tmpl.format(
                analyte=analyte_str,
                val=val_disp,
                unit=unit_str,
                norm_label=norm_lbl,
                norm_label_cap=norm_lbl[0].upper() + norm_lbl[1:],
            )
            target = {
                "analyte": analyte_str,
                "values": [val_num],
                "unit": unit_str,
                "kind": "value",
                "water_body": None,
                "site": None,
                "years": [],
                "is_norm": True,
                "is_citation": False,
                "is_comparison_other_object": False,
            }
            slot_kind = "norm"

        elif cat == "citation":
            unit_str, u_val = choose_unit_and_value(aid, info, base_val, rng, cfg)
            val_num, val_disp = fmt_number(u_val, rng)
            loc_in, _, _, _, used_site = render_location(wb_str, site_cand, rng)
            cite = rng.choice(cfg["citations"])
            tmpl = rng.choice(cfg["templates"]["citation"])
            sent = tmpl.format(analyte=analyte_str, val=val_disp, unit=unit_str, wb=wb_str, loc_in=loc_in, cite=cite)
            target = {
                "analyte": analyte_str,
                "values": [val_num],
                "unit": unit_str,
                "kind": "value",
                "water_body": wb_str,
                "site": used_site,
                "years": [],
                "is_norm": False,
                "is_citation": True,
                "is_comparison_other_object": False,
            }
            slot_kind = "citation"

        elif cat == "other_object":
            # Другой не-TEST водоём из другого не-TEST документа
            other_cands = [(d, w) for d in safe_docs if d != doc_id for _, w in doc_wb_pool[d]]
            _, other_wb_raw = rng.choice(other_cands) if other_cands else (doc_id, wb_raw)
            other_wb_str = rng.choice(cfg["wb_prepositional_variants"].get(other_wb_raw, [other_wb_raw]))
            unit_str, u_val = choose_unit_and_value(aid, info, base_val, rng, cfg)
            val_num, val_disp = fmt_number(u_val, rng)
            p_in, _, p_comma, yrs_out = render_period([base_year], rng)
            tmpl = rng.choice(cfg["templates"]["other_object"])
            sent = tmpl.format(
                analyte=analyte_str, val=val_disp, unit=unit_str,
                wb=other_wb_str, period_in=p_in, period_comma=p_comma,
            )
            target = {
                "analyte": analyte_str,
                "values": [val_num],
                "unit": unit_str,
                "kind": "value",
                "water_body": other_wb_str,
                "site": None,
                "years": yrs_out,
                "is_norm": False,
                "is_citation": False,
                "is_comparison_other_object": True,
            }
            slot_kind = "other_waterbody"

        elif cat == "other_year":
            old_year = rng.randint(1992, 2015)
            unit_str, u_val = choose_unit_and_value(aid, info, base_val, rng, cfg)
            val_num, val_disp = fmt_number(u_val, rng)
            tmpl = rng.choice(cfg["templates"]["other_year"])
            sent = tmpl.format(analyte=analyte_str, val=val_disp, unit=unit_str, wb=wb_str, old_year=old_year)
            target = {
                "analyte": analyte_str,
                "values": [val_num],
                "unit": unit_str,
                "kind": "value",
                "water_body": wb_str,
                "site": None,
                "years": [old_year],
                "is_norm": False,
                "is_citation": False,
                "is_comparison_other_object": False,
            }
            slot_kind = "other_year"

        elif cat == "own_range":
            unit_str, u_val = choose_unit_and_value(aid, info, base_val, rng, cfg)
            v1 = u_val * rng.uniform(0.55, 0.85)
            v2 = u_val * rng.uniform(1.15, 1.9)
            n1, d1 = fmt_number(v1, rng)
            n2, d2 = fmt_number(v2, rng)
            if n1 >= n2:
                n2, d2 = fmt_number(n1 * 1.35 + 0.01, rng)
            loc_in, loc_prep, loc_gen, site_paren, used_site = render_location(wb_str, site_cand, rng)
            yr_span = [base_year - 1, base_year] if rng.random() < 0.35 else [base_year]
            p_in, p_cap, p_comma, yrs_out = render_period(yr_span, rng)
            extra = (", " + rng.choice(cfg["extra_clauses"])) if rng.random() < 0.28 else ""
            tmpl = rng.choice(cfg["templates"]["range"])
            sent = tmpl.format(
                analyte=analyte_str, val1=d1, val2=d2, unit=unit_str,
                wb=wb_str, loc_in=loc_in, loc_prep=loc_prep, loc_gen=loc_gen,
                site_paren=site_paren, period_in=p_in, period_cap=p_cap, period_comma=p_comma,
                extra_comma=extra,
            )
            target = {
                "analyte": analyte_str,
                "values": [n1, n2],
                "unit": unit_str,
                "kind": "range",
                "water_body": wb_str,
                "site": used_site,
                "years": yrs_out,
                "is_norm": False,
                "is_citation": False,
                "is_comparison_other_object": False,
            }
            slot_kind = "own_range"

        else:
            # own_value, own_max, own_bound
            kind_map = {"own_value": "value", "own_max": "max", "own_bound": "bound"}
            kind = kind_map[cat]
            unit_str, u_val = choose_unit_and_value(aid, info, base_val, rng, cfg)
            val_num, val_disp = fmt_number(u_val, rng)
            loc_in, loc_prep, loc_gen, site_paren, used_site = render_location(wb_str, site_cand, rng)
            yr_span = [base_year - 2, base_year] if (kind == "max" and rng.random() < 0.4) else [base_year]
            p_in, p_cap, p_comma, yrs_out = render_period(yr_span, rng)
            extra = (", " + rng.choice(cfg["extra_clauses"])) if rng.random() < 0.30 else ""
            tmpl = rng.choice(cfg["templates"][kind])
            sent = tmpl.format(
                analyte=analyte_str, val=val_disp, unit=unit_str,
                wb=wb_str, loc_in=loc_in, loc_prep=loc_prep, loc_gen=loc_gen,
                site_paren=site_paren, period_in=p_in, period_cap=p_cap, period_comma=p_comma,
                extra_comma=extra,
            )
            target = {
                "analyte": analyte_str,
                "values": [val_num],
                "unit": unit_str,
                "kind": kind,
                "water_body": wb_str,
                "site": used_site,
                "years": yrs_out,
                "is_norm": False,
                "is_citation": False,
                "is_comparison_other_object": False,
            }
            slot_kind = cat

        sent = re.sub(r"\s+", " ", sent).replace(" ,", ",").replace(" .", ".").strip()
        ns = norm_sent(sent)
        if ns in seen_train_norms:
            continue
        validate_target_obj(target, sent)
        seen_train_norms.add(ns)
        synth_idx += 1
        train_records.append({
            "messages": make_messages(res["sys_prompt"], res["user_tmpl"], sent, target),
            "meta": {
                "source": "synthetic",
                "item_id": f"synth_{synth_idx:04d}",
                "doc_id": doc_id,
                "analyte_id": aid,
                "slot_kind": slot_kind,
                "kind": target["kind"],
                "unit": target["unit"],
                "is_distractor": target["is_norm"] or target["is_citation"] or target["is_comparison_other_object"],
                "measurement_ids": mids,
                "sentence": sent,
                "target": target,
            },
        })

    # 4. Стратифицированные подвыборки train_50, train_25 и train_nodist
    train_25, train_50 = stratified_nested_subsets(train_records, rng)
    train_nodist = [
        r for r in train_records
        if not (r["meta"]["target"]["is_norm"]
                or r["meta"]["target"]["is_citation"]
                or r["meta"]["target"]["is_comparison_other_object"])
    ]

    return {
        "train": train_records,
        "train_50": train_50,
        "train_25": train_25,
        "train_nodist": train_nodist,
        "val_dev": val_dev_records,
        "skipped_templated": skipped_templ,
        "all_catalog_aids": all_aids,
    }


def stratified_nested_subsets(records, rng):
    """Вложенные стратифицированные подвыборки 25% и 50% по (kind, is_distractor, slot_kind)."""
    buckets = defaultdict(list)
    for idx, r in enumerate(records):
        m = r["meta"]
        key = (m["kind"], m["is_distractor"], m["slot_kind"])
        buckets[key].append(idx)

    idx_25 = set()
    idx_50 = set()
    for key in sorted(buckets):
        idxs = list(buckets[key])
        rng.shuffle(idxs)
        n50 = max(1, int(round(len(idxs) * 0.50)))
        n25 = max(1, int(round(len(idxs) * 0.25)))
        idx_25.update(idxs[:n25])
        idx_50.update(idxs[:n50])

    # Подгоняем точные размеры до 25% и 50%
    target_25 = int(round(len(records) * 0.25))
    target_50 = int(round(len(records) * 0.50))
    all_shuffled = list(range(len(records)))
    rng.shuffle(all_shuffled)
    for idx in all_shuffled:
        if len(idx_25) < target_25 and idx not in idx_25:
            idx_25.add(idx)
        if len(idx_50) < target_50 and idx not in idx_50:
            idx_50.add(idx)
    while len(idx_25) > target_25:
        drop_cand = sorted(idx_25)[-1]
        idx_25.remove(drop_cand)
    idx_50 |= idx_25
    while len(idx_50) > target_50:
        cand = sorted(idx_50 - idx_25)
        if not cand:
            break
        idx_50.remove(cand[-1])

    sub_25 = [records[i] for i in sorted(idx_25)]
    sub_50 = [records[i] for i in sorted(idx_50)]
    return sub_25, sub_50


def verify_dev_compatibility(val_dev_records):
    """Прогоняет val_dev таргеты через s3_claim + verify_claim (с G1/G2) на DEV."""
    sys.path.insert(0, HERE)
    import claims as cl_mod  # noqa: E402
    import claims_bench_systems as cbs_mod  # noqa: E402

    gold = cl_mod.load_gold()
    labels = {r["item_id"]: r["label"] for r in read_csv_semi(os.path.join(BENCH, "labels.csv")) if r["split"] == "dev"}
    counts = Counter()
    reason_counts = Counter()
    mismatches = []

    for rec in val_dev_records:
        m = rec["meta"]
        iid = m["item_id"]
        doc = m["doc_id"]
        sent = m["sentence"]
        tgt = m["target"]
        claim = cbs_mod.s3_claim(doc, sent, tgt)
        res = cl_mod.verify_claim(claim, gold)
        v = res["verdict"]
        if v == "abstain_far":
            v = "contradicts"
        if v == "contradicts" and claim.get("kind") == "value" and cbs_mod.rounded_match(doc, sent, claim):
            v = "consistent"
        pred = cbs_mod.map_verdict(v)
        exp = {"C": "consistent", "X": "contradicts", "D": "abstain"}[labels[iid]]
        counts[(exp, pred)] += 1
        reason_counts[v] += 1
        if pred != exp:
            mismatches.append({"item_id": iid, "analyte_id": m["analyte_id"], "exp": exp, "pred": pred, "reason": v})

    n_x = sum(v for (e, _), v in counts.items() if e == "contradicts")
    n_c = sum(v for (e, _), v in counts.items() if e == "consistent")
    n_d = sum(v for (e, _), v in counts.items() if e == "abstain")
    tp_x = counts[("contradicts", "contradicts")]
    fp_c = counts[("consistent", "contradicts")]
    fp_d = counts[("abstain", "contradicts")]
    strict = sum(v for (e, p), v in counts.items() if e == p)
    return {
        "n": len(val_dev_records),
        "strict": strict,
        "recall_x": round(tp_x / n_x, 4) if n_x else 0.0,
        "far_c": round(fp_c / n_c, 4) if n_c else 0.0,
        "fa_d": round(fp_d / n_d, 4) if n_d else 0.0,
        "tp_x": tp_x, "n_x": n_x, "fp_c": fp_c, "n_c": n_c, "fp_d": fp_d, "n_d": n_d,
        "reason_counts": dict(reason_counts),
        "mismatches": mismatches,
    }


def summarize_split(records):
    kinds = Counter(r["meta"]["kind"] for r in records)
    slots = Counter(r["meta"]["slot_kind"] for r in records)
    sources = Counter(r["meta"]["source"] for r in records)
    analytes = Counter(r["meta"]["analyte_id"] for r in records)
    units = Counter(r["meta"]["unit"] for r in records)
    flags = {
        "is_norm": sum(1 for r in records if r["meta"]["target"]["is_norm"]),
        "is_citation": sum(1 for r in records if r["meta"]["target"]["is_citation"]),
        "is_comparison_other_object": sum(1 for r in records if r["meta"]["target"]["is_comparison_other_object"]),
        "is_distractor": sum(1 for r in records if r["meta"]["is_distractor"]),
    }
    return {
        "n": len(records),
        "sources": dict(sources),
        "kinds": dict(kinds),
        "slot_kinds": dict(slots),
        "flags": flags,
        "unique_analytes": len(analytes),
        "min_per_analyte": min(analytes.values()) if analytes else 0,
        "max_per_analyte": max(analytes.values()) if analytes else 0,
        "top_analytes": analytes.most_common(15),
        "units": dict(units.most_common()),
    }


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_self_test():
    data_a = generate_dataset(seed=DEFAULT_SEED, target_train=300)
    data_b = generate_dataset(seed=DEFAULT_SEED, target_train=300)
    assert len(data_a["val_dev"]) == 134, f"Expected 134 val_dev, got {len(data_a['val_dev'])}"
    assert len(data_a["train"]) == 300
    assert len(data_a["train_50"]) == 150
    assert len(data_a["train_25"]) == 75
    # Детерминированность
    assert [r["meta"]["sentence"] for r in data_a["train"]] == [r["meta"]["sentence"] for r in data_b["train"]]
    # Отсутствие пересечений val_dev и train
    val_norms = {norm_sent(r["meta"]["sentence"]) for r in data_a["val_dev"]}
    trn_norms = {norm_sent(r["meta"]["sentence"]) for r in data_a["train"]}
    assert not (val_norms & trn_norms), "Overlap between val_dev and train"
    # Отсутствие дистракторов в train_nodist
    assert all(
        not (r["meta"]["target"]["is_norm"] or r["meta"]["target"]["is_citation"] or r["meta"]["target"]["is_comparison_other_object"])
        for r in data_a["train_nodist"]
    )
    # Проверка совместимости val_dev с s3_claim + verify_claim
    compat = verify_dev_compatibility(data_a["val_dev"])
    assert compat["n"] == 134 and compat["fa_d"] == 0.0, f"Unexpected DEV compat: {compat}"
    print("SELF-TEST PASS: val_dev=134, train=300, determinism=OK, dev_compat_strict=%d/134" % compat["strict"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--target-train", type=int, default=DEFAULT_TARGET_TRAIN)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    os.makedirs(FT_DIR, exist_ok=True)
    data = generate_dataset(seed=args.seed, target_train=args.target_train)
    dev_compat = verify_dev_compatibility(data["val_dev"])

    write_jsonl(os.path.join(FT_DIR, "train.jsonl"), data["train"])
    write_jsonl(os.path.join(FT_DIR, "train_50.jsonl"), data["train_50"])
    write_jsonl(os.path.join(FT_DIR, "train_25.jsonl"), data["train_25"])
    write_jsonl(os.path.join(FT_DIR, "train_nodist.jsonl"), data["train_nodist"])
    write_jsonl(os.path.join(FT_DIR, "val_dev.jsonl"), data["val_dev"])

    summary = {
        "seed": args.seed,
        "target_train": args.target_train,
        "catalog_analytes_total": len(data["all_catalog_aids"]),
        "skipped_dev_templated_with_test_wb": data["skipped_templated"],
        "splits": {
            "train": summarize_split(data["train"]),
            "train_50": summarize_split(data["train_50"]),
            "train_25": summarize_split(data["train_25"]),
            "train_nodist": summarize_split(data["train_nodist"]),
            "val_dev": summarize_split(data["val_dev"]),
        },
        "dev_verifier_compatibility": dev_compat,
    }
    with open(os.path.join(FT_DIR, "data_summary.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("Generated WP3 FT dataset in", FT_DIR)
    for sp, st in summary["splits"].items():
        print(f"  {sp:14s}: n={st['n']:4d}, unique_analytes={st['unique_analytes']}, kinds={st['kinds']}")
    print("  val_dev verifier compat:", f"strict={dev_compat['strict']}/134, recall_X={dev_compat['recall_x']}, FAR_C={dev_compat['far_c']}, FA_D={dev_compat['fa_d']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
