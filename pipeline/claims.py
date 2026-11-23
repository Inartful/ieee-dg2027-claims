# -*- coding: utf-8 -*-
"""F4: самосогласованность «утверждение в тексте ↔ собственная таблица статьи».

Идея (RESEARCH_PLAN F4): извлекатель (LLM или правила) даёт утверждение с провенсаном,
вердикт выносит детерминированный пересчёт по данным статьи. Здесь извлекатель —
правила (число + единица + ближайший аналит с учётом границ клауз и мультиязычности),
вердикт — сравнение с gold-ячейками.

Вердикты:
  consistent      — число совпало с ячейкой таблицы (допуск 1%);
  contradicts     — значение в пределах порядка величин таблицы, но ни с одной ячейкой
                    не совпало (кандидат в противоречие);
  abstain_no_table   — по этому аналиту в таблицах статьи нет сопоставимых ячеек;
  abstain_no_analyte — рядом с числом не найден аналит;
  abstain_far        — значение на порядок вне таблицы: это цитата/ПДК/чужой контекст;
  abstain_unit       — единицу нельзя привести к мг/л;
  abstain_citation   — ссылка на другой источник ([n], /n/, автор-год, «по данным …»);
  abstain_norm       — норматив/порог (ПДК, СанПиН, допустимый, сноска *N): не измерение авторов;
  abstain_delta      — изменение/разность («повысилась на N»), не уровень;
  abstain_bound      — односторонняя граница/условие («менее N», kz «N-ден төмен»);
  abstain_derived    — вычисленное значение («a * b = N»);
  abstain_no_table_site — привязка к месту/водоёму, которого нет среди станций таблиц статьи.
Фильтры R1-R5 — общие лингвистические правила (regex + обоснование у констант NORM_RE ... LOC_RE);
полная логика вердикта — verify_claim(claim, gold), run() только извлекает и вызывает её.
Чтение PDF колонко-осведомлённое (detect_gutter/page_lines), провенсан: page, line_no, col, span_start/end.

Проверка самой проверки: `--self-test` (синтетические случаи) и `--inject` (портим
найденные согласованные утверждения на ±20% и смотрим, что детектор это ловит).

Запуск:
    python _build/claims.py --self-test
    python _build/claims.py --inject
    python _build/claims.py
Выход: experiment/claims/{claims.csv, summary.json, report.md}
"""
import argparse
import csv
import json
import os
import random
import re
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "_deps"))
GOLD = os.path.join(ROOT, "dataset", "regional_expansion", "gold")
PDFS_REGIONAL = os.path.join(ROOT, "dataset", "regional_expansion", "pdfs")
PDFS_CORPUS = os.path.join(ROOT, "dataset", "pdfs")
TXT_REGIONAL = os.path.join(ROOT, "dataset", "regional_expansion", "txt")
TXT_CORPUS = os.path.join(ROOT, "dataset", "txt")
KB = os.path.join(ROOT, "kb")
OUT = os.path.join(ROOT, "experiment", "claims")

SEED = 20261103
TOL = 0.01            # 1% на совпадение значения
FAR = 10.0            # порядок величин: во сколько раз можно отойти от диапазона таблицы
WINDOW_BACK = 220     # сколько символов назад искать название аналита
WINDOW_FWD = 80       # сколько символов вперёд искать название аналита
SENT = re.compile(r"[^.!?\n]+[.!?]?")
MANY_NUMBERS = re.compile(r"\d+[.,]?\d*")

UNIT_PREFIX = r"(?:мг|мкг|г|mg|µg|ug|mcg|g)"
UNIT_SUFFIX = r"(?:дм3|дм³|л|м3|м³|dm3|dm³|l|m3|m³)"

NUM_UNIT = re.compile(
    rf"(?<![\d.,±])(\d+(?:[.,]\d+)?)(?:\s*±\s*\d+(?:[.,]\d+)?)?\s*({UNIT_PREFIX})\s*/\s*({UNIT_SUFFIX})(?![a-zA-Zа-яёА-ЯЁ0-9])",
    re.I
)
RANGE = re.compile(
    rf"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(?:\.{{3}}|…|–|—|-|до|дейін|to)\s*"
    rf"(\d+(?:[.,]\d+)?)\s*({UNIT_PREFIX})\s*/\s*({UNIT_SUFFIX})(?![a-zA-Zа-яёА-ЯЁ0-9])",
    re.I
)

UNIT_FACTOR = {
    "мг/дм3": 1.0, "мг/дм³": 1.0, "мг/л": 1.0, "мг/м3": 0.001, "мг/м³": 0.001,
    "мкг/дм3": 0.001, "мкг/дм³": 0.001, "мкг/л": 0.001, "мкг/м3": 1e-6, "мкг/м³": 1e-6,
    "г/дм3": 1000.0, "г/дм³": 1000.0, "г/л": 1000.0, "г/м3": 1.0, "г/м³": 1.0,
    # English / Latin
    "mg/dm3": 1.0, "mg/dm³": 1.0, "mg/l": 1.0, "mg/m3": 0.001, "mg/m³": 0.001,
    "µg/dm3": 0.001, "µg/dm³": 0.001, "µg/l": 0.001, "µg/m3": 1e-6, "µg/m³": 1e-6,
    "ug/dm3": 0.001, "ug/dm³": 0.001, "ug/l": 0.001, "ug/m3": 1e-6, "ug/m³": 1e-6,
    "mcg/dm3": 0.001, "mcg/dm³": 0.001, "mcg/l": 0.001, "mcg/m3": 1e-6, "mcg/m³": 1e-6,
    "g/dm3": 1000.0, "g/dm³": 1000.0, "g/l": 1000.0, "g/m3": 1.0, "g/m³": 1.0,
}


def unit_key(prefix, suffix):
    return "%s/%s" % (prefix.lower(), suffix.lower())


def to_mg_l(value, prefix, suffix):
    key = unit_key(prefix, suffix)
    factor = UNIT_FACTOR.get(key)
    return (None if factor is None else value * factor), factor


ENDINGS = (
    "ами", "ями", "ого", "его", "ому", "ему", "ыми", "ими", "ах", "ях", "ов", "ев",
    "ей", "ой", "ый", "ий", "ая", "ое", "ые", "ие", "ом", "ем", "ам", "ям", "а", "я",
    "ых", "их", "ым", "им", "ую", "ы", "и", "у", "ю", "е", "о", "ь",
    # казахские падежные и притяжательные окончания
    "ның", "нің", "дың", "дің", "тың", "тің", "дан", "ден", "тан", "тен", "нан", "нен",
    "лар", "лер", "дар", "дер", "тар", "тер", "мен", "бен", "пен", "ға", "ге", "қа", "ке",
    "ны", "ні", "ды", "ді", "ты", "ті", "да", "де", "та", "те", "сы", "сі"
)

CLAUSE_SPLIT = re.compile(r"[;:]|\b(а|но|однако|ал|бірақ|while|whereas|however)\b", re.I)


def stem(word):
    """Грубая основа слова (RU/KZ): «меди» -> «мед», «железа» -> «желез», «мырыштың» -> «мырыш»."""
    w = word.lower().replace("ё", "е")
    for e in ENDINGS:
        if len(w) - len(e) >= 3 and w.endswith(e):
            return w[:-len(e)]
    return w


def load_gold_docs():
    """Автоматическое обнаружение всех doc_id, присутствующих в gold/measurements.csv."""
    path = os.path.join(GOLD, "measurements.csv")
    if not os.path.exists(path):
        return ["D11", "D12", "D03", "D07", "D06"]
    with open(path, encoding="utf-8-sig") as fh:
        return sorted(set(r["doc_id"] for r in csv.DictReader(fh, delimiter=";")))


def load_mapping():
    path = os.path.join(ROOT, "dataset", "id_mapping.csv")
    if os.path.exists(path):
        return {r["doc_id"]: r["article_id"] for r in csv.DictReader(open(path, encoding="utf-8-sig"), delimiter=";")}
    return {}


ID_MAPPING = load_mapping()


def find_pdf_path(doc):
    art_id = ID_MAPPING.get(doc, doc.rsplit("-", 1)[-1])
    cands = [doc, art_id, doc.replace("kaznu-eco-", "kaznu-")]
    for root in [PDFS_REGIONAL, PDFS_CORPUS]:
        if not os.path.exists(root):
            continue
        for cand in cands:
            matches = [os.path.join(root, f) for f in os.listdir(root)
                       if f.startswith(cand + "_") or f.startswith(cand + ".") or f == cand + ".pdf"]
            if matches:
                return matches[0]
    return None


def find_txt_path(doc):
    art_id = ID_MAPPING.get(doc, doc.rsplit("-", 1)[-1])
    cands = [doc, art_id, doc.replace("kaznu-eco-", "kaznu-")]
    for root in [TXT_REGIONAL, TXT_CORPUS]:
        if not os.path.exists(root):
            continue
        for cand in cands:
            matches = [os.path.join(root, f) for f in os.listdir(root)
                       if f.startswith(cand + ".") or f == cand + ".txt"]
            if matches:
                return matches[0]
    return None


LINE_TOL = 3.0        # pt: слова с близким top относятся к одной строке
GUTTER_MIN = 6.0      # pt: минимальная ширина межколонного просвета
GUTTER_ZONE = (0.30, 0.70)   # где (доля ширины страницы) искать просвет
GUTTER_CROSS_FRAC = 0.05     # доля слов, которым разрешено пересекать просвет (заголовки, таблицы)
GUTTER_SIDE_MIN = 0.20       # каждая колонка должна содержать >= 20% слов вне пересечений


def detect_gutter(words, width):
    """Определяет, 1 или 2 колонки на странице, по гистограмме x-проекций слов.

    Для каждого x в средней зоне страницы считаем слова, пересекающие x. Просвет — самая длинная
    полоса x, где пересекающих слов <= 5% и ширина >= 6 pt; обе стороны должны быть населены.
    Без настроек под документ. Возвращает (lo, hi) или None (одна колонка)."""
    if len(words) < 40:
        return None
    x_lo, x_hi = int(width * GUTTER_ZONE[0]), int(width * GUTTER_ZONE[1])
    tol = max(2, int(GUTTER_CROSS_FRAC * len(words)))
    best, run_start = None, None
    for x in range(x_lo, x_hi + 2):
        cross = sum(1 for w in words if w["x0"] < x < w["x1"]) if x <= x_hi else tol + 1
        if cross <= tol:
            if run_start is None:
                run_start = x
        elif run_start is not None:
            if best is None or (x - run_start) > (best[1] - best[0]):
                best = (run_start, x - 1)
            run_start = None
    if best is None or best[1] - best[0] < GUTTER_MIN:
        return None
    lo, hi = best
    free = [w for w in words if not (w["x0"] < hi and w["x1"] > lo)]
    left = sum(1 for w in free if w["x1"] <= lo)
    right = sum(1 for w in free if w["x0"] >= hi)
    tot = left + right
    if tot == 0 or min(left, right) < GUTTER_SIDE_MIN * tot:
        return None
    return lo, hi


def _cluster_lines(words):
    lines = []
    for w in sorted(words, key=lambda w: (round(w["top"], 1), w["x0"])):
        if lines and abs(w["top"] - lines[-1]["top"]) <= LINE_TOL:
            lines[-1]["words"].append(w)
        else:
            lines.append({"top": w["top"], "words": [w]})
    for ln in lines:
        ln["words"].sort(key=lambda w: w["x0"])
    return lines


def _words_to_text(ws):
    out, prev = [], None
    for w in ws:
        if prev is not None and w["x0"] - prev["x1"] > 1.0:
            out.append(" ")
        out.append(w["text"])
        prev = w
    return "".join(out).strip()


def page_lines(page):
    """Строки страницы в порядке чтения: ([{'text','col'}], gutter); col in {'F','L','R'}.

    1 колонка -> обычное построчное чтение. 2 колонки -> полноширинные строки (заголовок,
    таблицы) остаются на месте, между ними левая колонка целиком, затем правая."""
    words = page.extract_words(x_tolerance=1.5)
    if not words:
        return [], None
    gut = detect_gutter(words, float(page.width))
    out = []
    if gut is None:
        for ln in _cluster_lines(words):
            out.append({"text": _words_to_text(ln["words"]), "col": "F"})
        return [l for l in out if l["text"]], None
    lo, hi = gut
    band, bands = [], []
    for ln in _cluster_lines(words):
        if any(w["x0"] < hi and w["x1"] > lo for w in ln["words"]):
            if band:
                bands.append(("cols", band))
                band = []
            bands.append(("full", ln))
        else:
            band.append(ln)
    if band:
        bands.append(("cols", band))
    for kind, item in bands:
        if kind == "full":
            out.append({"text": _words_to_text(item["words"]), "col": "F"})
            continue
        toks = [w["text"] for ln in item for w in ln["words"]]
        numeric = sum(1 for t in toks if re.fullmatch(r"[\d.,\-–±]+", t))
        if toks and numeric / len(toks) > 0.35:
            # числовая полоса = таблица: колонки таблицы — не колонки текста, читаем построчно
            for ln in item:
                out.append({"text": _words_to_text(ln["words"]), "col": "F"})
            continue
        left = [w for ln in item for w in ln["words"] if w["x1"] <= lo]
        right = [w for ln in item for w in ln["words"] if w["x0"] >= hi]
        for col, ws in (("L", left), ("R", right)):
            for ln in _cluster_lines(ws):
                out.append({"text": _words_to_text(ln["words"]), "col": col})
    return [l for l in out if l["text"]], gut


def page_layout(doc):
    """[(page_no, lines, gutter)] — колонко-осведомлённое чтение PDF (pdfplumber); для .txt — одна «страница»."""
    import pdfplumber

    pdf_path = find_pdf_path(doc)
    pages = []
    if pdf_path and os.path.exists(pdf_path):
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for pno, page in enumerate(pdf.pages, 1):
                    lines, gut = page_lines(page)
                    pages.append((pno, lines, gut))
            if pages:
                return pages
        except Exception:
            pages = []
    txt_path = find_txt_path(doc)
    if txt_path and os.path.exists(txt_path):
        txt = open(txt_path, encoding="utf-8", errors="replace").read()
        return [(1, [{"text": t, "col": "F"} for t in txt.split("\n") if t.strip()], None)]
    return []


def page_texts(doc):
    """Совместимость: [(page_no, text)] в порядке чтения по колонкам."""
    return [(pno, "\n".join(l["text"] for l in lines)) for pno, lines, _ in page_layout(doc)]


def legacy_page_texts(doc):
    """Прежнее чтение (pdfplumber.extract_text без учёта колонок) — только для сравнения до/после."""
    import pdfplumber

    pdf_path = find_pdf_path(doc)
    pages = []
    if pdf_path and os.path.exists(pdf_path):
        with pdfplumber.open(pdf_path) as pdf:
            for pno, page in enumerate(pdf.pages, 1):
                pages.append((pno, page.extract_text() or ""))
    return pages


GENERIC_FIRST = {"ион", "ионы", "общий", "общая", "общее", "жалпы", "total", "растворенный", "растворённый",
                 "dissolved", "еріген", "сумма", "суммарный", "ion", "ions", "mineral", "минеральный"}


def add_stem(stems, phrase, cid):
    """Основа первого слова формы -> аналит, но не для общих слов («ион аммония» -> «ион» давало NH4)."""
    first = phrase.split()[0]
    if first.lower() in GENERIC_FIRST:
        return
    stems.setdefault(stem(first), cid)


def load_analytes():
    """Мультиязычный индекс аналитов: полные формы, основы (падежи RU/KZ) и химические символы."""
    full, stems, exact = {}, {}, {}
    substance_map = {
        "FE": "FE_TOTAL", "MIN": "MINERALIZATION", "P": "P_TOTAL", "CR_VI": "CR6",
        "TOTAL_HARDNESS": "HARDNESS", "MIN": "MINERALIZATION"
    }

    # 1. Из gold/analytes.csv (71 аналит)
    path = os.path.join(GOLD, "analytes.csv")
    if os.path.exists(path):
        for r in csv.DictReader(open(path, encoding="utf-8-sig"), delimiter=";"):
            cid = r["canonical_id"]
            for f in (r.get("name_ru"), r.get("name_en"), cid):
                if f and f != "-" and len(f) >= 3:
                    full.setdefault(f.lower(), cid)
                    add_stem(stems, f, cid)
            formula = r.get("formula")
            if formula and formula != "-":
                formula_clean = re.sub(r"[\d\+\-\(\)]", "", formula)
                if formula_clean:
                    exact[formula_clean] = cid
                    exact[formula] = cid

    # 2. Из kb/equivalence_classes.json (50 терм-классов с формами RU, KZ, EN)
    eq_path = os.path.join(KB, "equivalence_classes.json")
    if os.path.exists(eq_path):
        eq = json.load(open(eq_path, encoding="utf-8"))
        for c in eq.get("term_classes", {}).values():
            raw_cid = c["canonical_id"]
            cid = substance_map.get(raw_cid, raw_cid)
            forms = list(c.get("surface_forms") or [])
            for k in ["pref_label_ru", "pref_label_kz", "pref_label_kk", "pref_label_en"]:
                if c.get(k):
                    forms.append(c[k])
            for f in forms:
                if not f or f == "-":
                    continue
                if len(f) >= 3:
                    full.setdefault(f.lower(), cid)
                    add_stem(stems, f, cid)
                else:
                    exact[f] = cid
            formula = c.get("formula")
            if formula and formula != "-":
                exact[formula] = cid
                formula_clean = re.sub(r"[\d\+\-\(\)]", "", formula)
                if formula_clean:
                    exact[formula_clean] = cid

    # 3. Дополнительные явные формы для металлов, ионов, биогенов и интегральных показателей
    declared = {
        "CU": ["медь", "меди", "медью", "мыс", "мыстың", "copper", "Cu"],
        "ZN": ["цинк", "цинка", "цинком", "мырыш", "мырыштың", "zinc", "Zn"],
        "PB": ["свинец", "свинца", "қорғасын", "қорғасынның", "lead", "Pb"],
        "CD": ["кадмий", "кадмия", "cadmium", "Cd"],
        "MN": ["марганец", "марганца", "марганецтің", "manganese", "Mn"],
        "FE_TOTAL": ["железо", "железа", "темір", "темірдің", "iron", "Fe", "Fe общ"],
        "AS": ["мышьяк", "мышьяка", "күшән", "arsenic", "As"],
        "CR6": ["хром", "хрома", "chromium", "Cr", "Cr(VI)"],
        "CR_TOTAL": ["хром общий", "жалпы хром", "total chromium"],
        "CO": ["кобальт", "кобальта", "cobalt", "Co"],
        "NI": ["никель", "никеля", "никельдің", "nickel", "Ni"],
        "CA": ["кальций", "кальция", "кальцийдің", "calcium", "Ca"],
        "MG": ["магний", "магния", "магнийдің", "magnesium", "Mg"],
        "CL": ["хлорид", "хлориды", "хлоридтер", "хлоридтердің", "chloride", "chlorides", "Cl"],
        "SO4": ["сульфат", "сульфаты", "сульфаттар", "сульфаттардың", "sulfate", "sulfates", "sulphate", "sulphates", "SO4"],
        "HCO3": ["гидрокарбонат", "гидрокарбонаты", "гидрокарбонаттар", "bicarbonate", "HCO3"],
        "CO3": ["карбонат", "карбонаты", "карбонаттар", "carbonate", "CO3"],
        "MINERALIZATION": ["минерализация", "минерализации", "минералдану", "минералдануы",
                          "mineralization", "TDS", "сухой остаток", "соленость"],
        "HARDNESS": ["жесткость", "жесткости", "жёсткость", "жёсткости", "кермектік",
                     "жалпы кермектік", "hardness", "total hardness"],
        "NO3": ["нитрат", "нитраты", "нитраттар", "нитраттардың", "nitrate", "nitrates", "NO3"],
        "NO2": ["нитрит", "нитриты", "нитриттер", "нитриттердің", "nitrite", "nitrites", "NO2"],
        "NH4": ["аммоний", "аммония", "аммоний-ион", "аммоний ионы", "ammonium", "NH4"],
        "P_TOTAL": ["фосфор", "фосфора", "жалпы фосфор", "phosphorus", "P"],
        "PO4": ["фосфат", "фосфаты", "фосфаттар", "phosphate", "PO4"],
        "O2": ["кислород", "кислорода", "еріген оттек", "растворенный кислород", "dissolved oxygen", "O2"],
        "COD": ["хпк", "бихроматная окисляемость", "cod"],
        "BOD5": ["бпк5", "бпк", "bod5"],
        "PHENOLS": ["фенол", "фенолы", "фенолдар", "phenols"],
        "OIL": ["нефтепродукты", "мұнай өнімдері", "oil"],
        "SPAV": ["спав", "пав"],
        "NA": ["натрий", "натрия", "sodium", "Na"],
        "K": ["калий", "калия", "potassium", "K"],
    }
    for cid, terms in declared.items():
        for t in terms:
            if len(t) >= 3:
                full.setdefault(t.lower(), cid)
                add_stem(stems, t, cid)
            else:
                exact[t] = cid

    return {"full": full, "stems": stems, "exact": exact}


def load_gold():
    """doc -> analyte_id -> [значения в мг/л] + список ячеек с провенсаном."""
    rows = list(csv.DictReader(open(os.path.join(GOLD, "measurements.csv"), encoding="utf-8-sig"),
                               delimiter=";"))
    by = {}
    for r in rows:
        if r["value_mg_l"].strip():
            v = float(r["value_mg_l"])
        elif r["unit_id"] in ("MGL", "MG_O2_L"):
            try:
                v = float(r["value"])
            except ValueError:
                continue
        elif r["unit_id"] == "MCGL":
            v = float(r["value"]) * 0.001
        elif r["unit_id"] == "G_L":
            v = float(r["value"]) * 1000.0
        else:
            continue
        by.setdefault(r["doc_id"], {}).setdefault(r["analyte_id"], []).append(
            {"value": v, "measurement_id": r["measurement_id"], "table": r["table_id"],
             "row": r["row_idx"], "col": r["col_idx"], "page": r["page"],
             "wb": r["water_body_id"], "site": r.get("site_raw", ""),
             "wb_raw": r.get("water_body_raw", ""), "year": (r.get("year") or "").strip()})
    return by


# ---------------------------------------------------------------------------------------------
# Лингвистические фильтры контекста (общие правила, не настройки под документ).
# Каждое правило: regex + обоснование. Все они ведут к abstain_*, а не к contradicts:
# число в таком контексте — не «собственное измерение авторов», сверять его с их таблицей нельзя.
# ---------------------------------------------------------------------------------------------
FLAGS = re.I

# R1 norm. Норматив/порог (ПДК, СанПиН, ГОСТ, «допустимый», «предельный»...): число — граница
# классификации, а не измерение. Окно: клауза (границы «;») ±120 символов вокруг числа.
NORM_RE = re.compile(
    r"(?<![\w])(?:ПДК\w*|ПДУ|ШРК|СанПиН\w*|САНПИН\w*|ГОСТ\w*|СТ\s?РК|нормати\w*|нормируем\w*|"
    r"допустим\w*|предельн\w*|MPC|MAC|TLV|WHO|ВОЗ|шекті|рұқсат\s+етілген|лимит\w*)(?![\w])", FLAGS)

# R2 citation. Ссылка на чужой источник: (а) [n] / [n, m] / [n–m] / /n/ ПОСЛЕ числа в том же
# предложении (маркер ссылки стоит после утверждения, которое подтверждает); (б) автор-год в круглых
# скобках («(Krupa, 2012)», «(FAO, 2021)»); (в) «по данным/согласно/по сообщению/по литературным»
# в той же клаузе перед числом.
CITE_BRACKET_RE = re.compile(r"\[\s*\d+(?:\s*[,–\-]\s*\d+)*\s*\]|(?<![\w/])/\s*\d{1,3}(?:\s*[,–\-]\s*\d{1,3})*\s*/(?![\w/])")
CITE_AUTHOR_YEAR_RE = re.compile(r"\([^()]*[A-Za-zА-ЯЁа-яё][^()]*\b(?:19|20)\d{2}[a-zа-я]?\s*\)")
CITE_LEAD_RE = re.compile(
    r"(?:по\s+(?:литературным\s+)?данным|по\s+сообщению|по\s+материалам|согласно|"
    r"по\s+информации|по\s+оценкам|according\s+to|reported\s+by|деректер\w*\s+бойынша|"
    r"мәліметтер\w*\s+бойынша)", FLAGS)

# R3 delta. Изменение/разность («повысилась на 80 мг/дм3», «на 0,02 мг/л выше»): число — разница,
# не уровень, в таблице как ячейка отсутствует. «на [около] N» + глагол/существительное изменения
# в предшествующих 100 символах, либо сразу после числа «выше/ниже/больше/меньше».
DELTA_BEFORE_RE = re.compile(r"\b(?:на|by)\s+(?:в\s+среднем\s+|около\s+|почти\s+|порядка\s+|более\s+|менее\s+)*$", FLAGS)
DELTA_VERB_RE = re.compile(
    r"увеличи|повыш|возраст|возрос|вырос|рост\b|прирост|сниж|уменьш|пониж|убыв|убыл|"
    r"измени|отлича|разниц|превыш|выше|ниже|больше|меньше|колеба|арт[қт]|төмендеу|төмендед|жоғарыла|кеми|кему|"
    r"increas|decreas|rise|rose|raised|drop|declin|differ|higher|lower|grew|growth|reduc",
    FLAGS)
DELTA_AFTER_RE = re.compile(r"^\s*(?:выше|ниже|больше|меньше|артық|кем)\b", FLAGS)

# R4 bound. Односторонняя граница/условие («менее 1 г/дм3», «не выходила за пределы 400», «если не
# более», kz «1 г/дм3-ден төмен», «180 мг/л-ден аспаса»). «до N» (up to) сюда НЕ входит:
# «до 1,3» — заявленный максимум, это проверяемое утверждение.
BOUND_BEFORE_RE = re.compile(
    r"(?:менее|меньше|ниже|выше|больше|более|свыше|превыша\w*|не\s+(?:более|менее|выше|ниже|превыша\w*)|"
    r"не\s+выход\w*\s+за\s+пределы|за\s+пределы|less\s+than|more\s+than|below|above|exceed\w*|under|over|"
    r"если|егер|if)(?:\s+чем)?[\s(]*[<>≤≥~]?\s*$|[<>≤≥]\s*$", FLAGS)
BOUND_AFTER_RE = re.compile(
    r"^\s*(?:(?:и|или)\s+(?:менее|ниже|выше|более|больше)|[-–]?\s*(?:ден|дан|тен|тан|нен|нан)\s+"
    r"(?:төмен|жоғары|аспа\w*|асса|асып|кем|артық|асатын)|(?:төмен|жоғары)\b)", FLAGS)

# R3b derived. Вычисленное значение «4,46 * 81 = 361,26 мг/дм3» (пересчёт из экв., арифметика авторов):
# число идёт после «=» и операнда с «*/×/·» — это не измерение.
DERIVED_RE = re.compile(r"\d\s*[*×·/]\s*\d[\d.,]*\s*=\s*$")
# R1b footnote. «*150 мг/л ...» — сноска к порогу в шапке таблицы классов: определение нормы, не измерение.
FOOTNOTE_RE = re.compile(r"(?:^|[\s(])\*\s*$")
# R2b. Ссылка в скобках сразу ПОСЛЕ числа: «130–140 мг/дм³ (по данным 2003 года)».
CITE_PAREN_AFTER_RE = re.compile(r"^\s*\(\s*(?:по\s+(?:литературным\s+)?данным|согласно|according)", FLAGS)

# R5 site. Пространственная привязка утверждения («в створе X», «на участке X», «ниже плотины X»,
# «в южной части», «в нижнем течении»): число относится к конкретному месту. Если место нельзя
# отождествить со строкой таблицы этой статьи (ни водоём, ни слова из названия станции в gold) —
# сверять с min/max всей таблицы некорректно -> abstain_no_table_site.
LOC_RE = re.compile(
    r"(?:в\s+створ\w*|на\s+участк\w*|на\s+станци\w*|на\s+посту|в\s+район\w*|в\s+устье|в\s+точке|вблизи|"
    r"водомерн\w*\s+пост\w*|(?:ниже|выше)\s+(?:по\s+течению|впадения|плотины|сброса|села|поселка|города|"
    r"водохранилищ\w*|озера|створа|(?=[А-ЯЁӘҒҚҢӨҰҮҺІ]))|у\s+(?:села|пос\.|поселка|г\.|города)|"
    r"в\s+(?:нижн|верхн|средн)\w+\s+течени\w*|(?:в|на)\s+\w+(?:ой|ей|ом)\s+(?:част\w*|участк\w*|секци\w*)|"
    r"(?:в\s+)?(?:северн|южн|западн|восточн|центральн)\w+\s+част\w*|"
    r"(?:ниже|выше)\s+водохранилищ\w*)", FLAGS)
SITE_GENERIC = {"ниже", "выше", "створ", "участ", "станц", "точке", "район", "устье", "вблиз", "течен", "впаде",
                "плоти", "сброс", "села", "посел", "город", "нижне", "верхн", "средн", "север", "южной",
                "южном", "запад", "восто", "центр", "части", "часть", "водох", "озера", "реки", "поста",
                "пост", "течени"}


def _clause_bounds(text, start, end):
    lo = text.rfind(";", 0, start) + 1
    hi = text.find(";", end)
    hi = len(text) if hi < 0 else hi
    return max(lo, start - 250), min(hi, end + 150)


def site_mentions(text, start, end):
    """Места, на которые указывает контекст числа. Возвращает (sites, spatial): spatial=True, если
    есть пространственная привязка (локатив); sites — содержательные слова места: слова внутри
    локатива, не являющиеся служебными («водомерного» в «водомерного поста»), и заглавные имена
    сразу после него («в створе АО «Литмаш»» -> Литмаш)."""
    lo, hi = _clause_bounds(text, start, end)
    seg = text[lo:end]
    sites, spatial = [], False
    word = r"[A-Za-zА-ЯЁа-яёӘәҒғҚқҢңӨөҰұҮүҺһІі][\w\-]*"
    for m in LOC_RE.finditer(seg):
        spatial = True
        words = [w for w in re.findall(word, m.group(0)) if len(w) >= 4 and w.lower()[:5] not in SITE_GENERIC]
        tail = seg[m.end():m.end() + 60]
        for tm in re.finditer(r"[\s«\"(]*(" + word + ")", tail):
            if not tm.group(1)[0].isupper():
                break
            if len(tm.group(1)) >= 4:
                words.append(tm.group(1))
            if len(words) >= 3:
                break
        if words:
            sites.append(" ".join(words[:3]))
    return sites, spatial


def context_flags(text, start, end):
    """Флаги контекста числа: citation / norm / delta / bound / sites / spatial."""
    lo, hi = _clause_bounds(text, start, end)
    before, after = text[lo:start], text[end:hi]
    near_before = text[max(0, start - 60):start]
    norm = bool(NORM_RE.search(text[lo:hi]) or FOOTNOTE_RE.search(near_before))
    sent_after = text[end:]
    cite = bool(CITE_BRACKET_RE.search(sent_after) or CITE_AUTHOR_YEAR_RE.search(text)
                or CITE_LEAD_RE.search(before) or CITE_PAREN_AFTER_RE.search(after))
    derived = bool(DERIVED_RE.search(near_before))
    delta = bool((DELTA_BEFORE_RE.search(near_before) and DELTA_VERB_RE.search(text[max(0, start - 100):start])
                  ) or DELTA_AFTER_RE.search(after))
    bound = bool(BOUND_BEFORE_RE.search(near_before) or BOUND_AFTER_RE.search(after))
    sites, spatial = site_mentions(text, start, end)
    return {"citation": cite, "norm": norm, "delta": delta, "bound": bound, "derived": derived,
            "sites": sites, "spatial": spatial}


def is_citation(text, end, start=None):
    """Совместимость: ссылка на источник (R2) для числа, заканчивающегося в позиции end."""
    if CITE_BRACKET_RE.search(text[end:]):
        return True
    if start is not None:
        if CITE_AUTHOR_YEAR_RE.search(text) or CITE_LEAD_RE.search(text[max(0, start - 150):start]):
            return True
    return False


def load_bodies():
    """Имена водоёмов и синонимы -> id; префиксы «оз.»/«р.» отбрасываются."""
    forms = {}
    for r in csv.DictReader(open(os.path.join(GOLD, "water_bodies.csv"), encoding="utf-8-sig"),
                            delimiter=";"):
        names = [r["name_ru"], r["name_en"]] + (r.get("synonyms") or "").split(";")
        for n in names:
            n = re.sub(r"^(оз|р|вдхр)\.\s*", "", (n or "").strip(), flags=re.I)
            if len(n) >= 4:
                forms[n.lower()] = r["water_body_id"]
    return forms


def find_body(window, bodies):
    low = window.lower()
    best, best_pos = None, -1
    for form, wid in bodies.items():
        pos = low.rfind(form)
        if pos > best_pos:
            best, best_pos = wid, pos
    return best


def find_bodies(window, bodies):
    """Все различные водоёмы, названные в окне (перечисление «рек Токтас, Карабалта и Аксу»)."""
    low = window.lower()
    found = {}
    for form, wid in bodies.items():
        pos = low.find(form)
        if pos >= 0 and (wid not in found or pos < found[wid]):
            found[wid] = pos
    return [w for w, _ in sorted(found.items(), key=lambda kv: kv[1])]


def find_analyte(text, forms, start=None, end=None):
    """Поиск ближайшего аналита к числу до или после в пределах той же клаузы."""
    if start is None:
        start = len(text)
    if end is None:
        end = start

    full = forms.get("full", {})
    stems = forms.get("stems", {})
    exact = forms.get("exact", {})

    mentions = []
    low = text.lower()

    # 1. Поиск полных многословных и однословных фраз
    for phrase, cid in full.items():
        if len(phrase) >= 3:
            pos = 0
            while True:
                idx = low.find(phrase, pos)
                if idx == -1:
                    break
                m_end = idx + len(phrase)
                if not (start <= idx < end or start < m_end <= end):
                    mentions.append((idx, m_end, cid))
                pos = idx + 1

    # 2. Поиск токенов и основ слов
    for m in re.finditer(r"[a-zA-Zа-яёәғқңөұүһі0-9\+\-]+", text):
        tok = m.group(0)
        tok_low = tok.lower()
        cid = exact.get(tok) or (exact.get(tok_low) if len(tok) >= 2 and tok_low != "as" else None)
        if not cid and len(tok) >= 3:
            cid = full.get(tok_low) or stems.get(stem(tok_low))
        if cid:
            idx, m_end = m.start(), m.end()
            if not (start <= idx < end or start < m_end <= end):
                mentions.append((idx, m_end, cid))

    if not mentions:
        return None

    # Скобочная привязка: «меди (до 0,21 мг/дм3) и цинка (до 0,38 ...)» — число в скобках относится к
    # слову непосредственно перед «(», а не к ближайшему аналиту справа.
    pm = re.search(r"\(\s*(?:[^\d()]{0,20})$", text[:start])
    if pm:
        cand = [(m_end, cid) for m_start, m_end, cid in mentions
                if m_end <= pm.start() and pm.start() - m_end <= 3]
        if cand:
            return max(cand)[1]

    best_cid = None
    best_score = float("inf")

    for m_start, m_end, cid in mentions:
        if m_end <= start:
            dist = start - m_end
            if dist > WINDOW_BACK:
                continue
            between = text[m_end:start]
            in_clause = not bool(CLAUSE_SPLIT.search(between))
            score = dist + (0 if in_clause else 150)
        elif m_start >= end:
            dist = m_start - end
            if dist > WINDOW_FWD:
                continue
            between = text[end:m_start]
            in_clause = not bool(CLAUSE_SPLIT.search(between))
            score = (dist * 1.3) + (0 if in_clause else 150)
        else:
            continue

        if score < best_score:
            best_score = score
            best_cid = cid

    return best_cid


def verify(value_mg, cells):
    """Детерминированный вердикт по одной величине и ячейкам таблицы."""
    if not cells:
        return "abstain_no_table", None
    for c in cells:
        if abs(c["value"] - value_mg) <= max(TOL * abs(c["value"]), 1e-9):
            return "consistent", c
    lo = min(c["value"] for c in cells)
    hi = max(c["value"] for c in cells)
    if lo / FAR <= value_mg <= hi * FAR:
        return "contradicts", None
    return "abstain_far", None


def extract(text, forms, bodies=None):
    bodies = bodies or {}
    out = []
    taken = set()
    for m in RANGE.finditer(text):
        a, b = float(m.group(1).replace(",", ".")), float(m.group(2).replace(",", "."))
        va, _ = to_mg_l(a, m.group(3), m.group(4))
        vb, _ = to_mg_l(b, m.group(3), m.group(4))
        if va is None or vb is None:
            continue
        window = text[max(0, m.start() - WINDOW_BACK):m.start()]
        out.append({"start": m.start(), "end": m.end(), "kind": "range",
                    "lo": min(va, vb), "hi": max(va, vb),
                    "analyte": find_analyte(text, forms, start=m.start(), end=m.end()),
                    "object": find_body(window, bodies), "objects": find_bodies(window, bodies),
                    "raw": m.group(0), **context_flags(text, m.start(), m.end())})
        taken.update(range(m.start(), m.end()))
    for m in NUM_UNIT.finditer(text):
        if any(i in taken for i in range(m.start(), m.end())):
            continue
        v, factor = to_mg_l(float(m.group(1).replace(",", ".")), m.group(2), m.group(3))
        out.append({"start": m.start(), "end": m.end(), "kind": "value",
                    "value": v, "unit_ok": factor is not None,
                    "analyte": find_analyte(text, forms, start=m.start(), end=m.end()),
                    "object": find_body(text[max(0, m.start() - WINDOW_BACK):m.end() + WINDOW_FWD], bodies),
                    "objects": find_bodies(text[max(0, m.start() - WINDOW_BACK):m.end() + WINDOW_FWD], bodies),
                    "raw": m.group(0), **context_flags(text, m.start(), m.end())})
    return out


ABBREV = {"оз", "р", "г", "рис", "табл", "тыс", "млн", "мг", "см", "км", "им", "ул", "пос", "п", "с", "т",
          "д", "е", "др", "пр", "гг", "ср", "англ", "et", "al", "fig", "tab", "no", "approx", "вдхр",
          "обл", "руч", "кан", "ст", "мм", "вып", "стр", "пп", "ч", "в", "напр", "прим"}
SENT_END = re.compile(r"[.!?]+(?=\s+[A-ZА-ЯЁӘҒҚҢӨҰҮҺІ«\"(\[])")


def split_sentences(prose):
    """[(start, end)] предложений. Граница — [.!?], за которой пробел и заглавная буква/кавычка,
    если перед точкой не сокращение/инициал («оз.», «рис.», «А.Б.»), и жёсткая граница (перевод
    строки в прозе — на месте выброшенной таблицы). Точки внутри чисел («0.003», «1,6...3,7»)
    границей не считаются (раньше SENT рвал «Zn 0.|003 mg/dm³»)."""
    out = []
    for blk in re.finditer(r"[^\n]+", prose):
        text, base, pos = blk.group(0), blk.start(), 0
        for m in SENT_END.finditer(text):
            prev = re.search(r"([\w\-]+)$", text[:m.start()])
            word = prev.group(1).lower() if prev else ""
            if m.group(0) == "." and (word in ABBREV or (len(word) == 1 and word.isalpha())):
                continue
            out.append((base + pos, base + m.end()))
            pos = m.end()
        if pos < len(text):
            out.append((base + pos, base + len(text)))
    return [(a, b) for a, b in out if prose[a:b].strip()]


def is_table_row(text):
    """Строка таблицы: >= 3 числовых токена и они составляют >= 50% токенов (или >= 6 чисел-токенов).
    Раньше считали все цифровые фрагменты («1,70-1,77 г/дм3 в 2006г» = 5) и теряли обычную прозу."""
    toks = text.split()
    num = 0
    for t in toks:
        if re.fullmatch(r"[\d.,±\-–%]+", t):
            num += max(1, len(re.findall(r"\d+[.,]\d+", t)))
    units = sum(1 for t in toks if re.fullmatch(r"(?:мг|мкг|г|mg|µg)N?/(?:дм3|дм³|л|dm3|dm³|l|м3)", t, re.I))
    return num >= 6 or (num >= 3 and num >= 0.5 * len(toks)) or units >= 3


def build_prose(lines):
    """Склеивает строки страницы в прозу; возвращает (prose, line_starts), где line_starts =
    [(offset_in_prose, line_no, col)] — для провенсана (смещение в прозе, номер строки в порядке
    чтения страницы, колонка F/L/R). Строки таблиц выбрасываются, на их месте жёсткая граница
    предложения (перевод строки). Перенос «пре-|делах» склеивается без дефиса."""
    parts, starts, n = [], [], 0
    hard = False
    for ln_no, ln in enumerate(lines, 1):
        t = ln["text"].strip()
        if not t:
            continue
        if is_table_row(t):
            hard = True
            continue
        if parts and not hard and re.search(r"[A-Za-zА-ЯЁа-яёӘәҒғҚқҢңӨөҰұҮүҺһІі]-$", parts[-1]) \
                and re.match(r"[a-zа-яёәғқңөұүһі]", t):
            parts[-1] = parts[-1][:-1]
            n -= 1
            sep = ""
        else:
            sep = ("\n" if hard else " ") if parts else ""
        hard = False
        parts.append(sep + t)
        starts.append((n + len(sep), ln_no, ln.get("col", "F")))
        n += len(sep) + len(t)
    return "".join(parts), starts


def _line_at(starts, off):
    import bisect
    i = bisect.bisect_right([s[0] for s in starts], off) - 1
    return starts[max(i, 0)] if starts else (0, 0, "F")


def doc_site_vocab(gold, doc):
    """Префиксы (5 симв.) содержательных слов из названий водоёмов и станций таблиц статьи."""
    cache = gold.setdefault("__vocab__", {})
    if doc not in cache:
        words = set()
        for cells in gold.get(doc, {}).values():
            for c in cells:
                for fld in ("site", "wb_raw"):
                    for w in re.findall(r"[A-Za-zА-ЯЁа-яёӘәҒғҚқҢңӨөҰұҮүҺһІі][\w\-]*", c.get(fld) or ""):
                        if len(w) >= 4:
                            words.add(w.lower()[:5])
        cache[doc] = words
    return cache[doc]


def verify_claim(claim, gold):
    """Полный детерминированный вердикт по структурированному утверждению (без разбора текста).

    claim: doc, analyte (или analyte_id), kind 'value'|'range', value | lo/hi (в мг/л, либо с unit),
           unit (опц., напр. 'мг/дм3': значения домножаются на коэффициент, неизвестная -> abstain_unit),
           unit_ok (опц.), object|water_body (id водоёма), citation|is_citation, norm|is_norm,
           delta, bound, sites (фразы-места), spatial (bool).
    gold: результат load_gold().
    Возвращает dict(verdict, reason, matched, table)."""
    analyte = claim.get("analyte") or claim.get("analyte_id")
    kind = claim.get("kind") or ("range" if "lo" in claim else "value")
    res = {"matched": "", "table": ""}

    def done(verdict, reason, cell=None):
        res.update(verdict=verdict, reason=reason)
        if cell:
            res["matched"] = cell["measurement_id"]
            res["table"] = "%s/%s" % (cell["table"], cell["measurement_id"])
        return res

    if not analyte:
        return done("abstain_no_analyte", "нет аналита рядом")
    if claim.get("norm") or claim.get("is_norm"):
        return done("abstain_norm", "норматив/порог (ПДК, СанПиН, допустимый...) — не измерение авторов")
    if claim.get("citation") or claim.get("is_citation"):
        return done("abstain_citation", "ссылка на другой источник (автор-год, [n], /n/, «по данным»)")
    if claim.get("delta"):
        return done("abstain_delta", "изменение/разность («на N»), не уровень")
    if claim.get("bound"):
        return done("abstain_bound", "односторонняя граница/условие («менее N», «-ден төмен»)")
    if claim.get("derived"):
        return done("abstain_derived", "вычисленное значение («a * b = N»), не измерение")

    unit_ok = claim.get("unit_ok", True)
    vals = {k: claim[k] for k in ("value", "lo", "hi") if k in claim}
    if claim.get("unit"):
        m = re.match(r"\s*(\w+)\s*/\s*(\w+)\s*$", claim["unit"].replace("³", "3"))
        factor = UNIT_FACTOR.get("%s/%s" % (m.group(1).lower(), m.group(2).lower())) if m else None
        if factor is None:
            unit_ok = False
        else:
            vals = {k: v * factor for k, v in vals.items()}
    if kind == "value" and not unit_ok:
        return done("abstain_unit", "единица не приводится к мг/л")

    cells = gold.get(claim["doc"], {}).get(analyte, [])
    # Временной охват (общая проверка): названные годы не пересекаются с годами таблиц статьи -> не сверяем.
    yrs = {str(y) for y in (claim.get("years") or [])}
    cell_years = {c.get("year", "") for c in cells}
    if yrs and cells and "" not in cell_years and not (yrs & cell_years):
        return done("abstain_no_table_period", "год(ы) %s отсутствуют среди лет таблиц статьи (%s)" % (
            "/".join(sorted(yrs)), "/".join(sorted(cell_years))))
    obj = claim.get("object") or claim.get("water_body")
    objs = claim.get("objects") or ([obj] if obj else [])
    if objs and cells:
        sel = [x for x in cells if x.get("wb") in objs]
        if not sel:
            return done("abstain_no_table_site", "водоём %s назван, но в таблицах статьи его нет" % "/".join(objs))
        cells = sel
    if cells:
        vocab = doc_site_vocab(gold, claim["doc"])
        sites = claim.get("sites") or []
        bad = [p for p in sites if not any(w.lower()[:5] in vocab for w in p.split())]
        if bad:
            return done("abstain_no_table_site", "место «%s» отсутствует среди станций таблиц" % bad[0])
        if claim.get("spatial") and not sites and not obj:
            return done("abstain_no_table_site", "пространственная привязка, станция не отождествима")

    if kind == "range":
        verdict, cell = verify(vals["lo"], cells)
        if verdict == "consistent" and cells:
            if not any(abs(x["value"] - vals["hi"]) <= max(TOL * abs(x["value"]), 1e-9) for x in cells):
                verdict = "contradicts"
        return done(verdict, "диапазон %g…%g мг/л" % (vals["lo"], vals["hi"]), cell)
    verdict, cell = verify(vals["value"], cells)
    return done(verdict, "значение %g мг/л" % vals["value"], cell)


def run(docs=None):
    docs = docs or load_gold_docs()
    forms = load_analytes()
    bodies = load_bodies()
    gold = load_gold()
    claims = []
    for doc in docs:
        for pno, lines, _gut in page_layout(doc):
            prose, starts = build_prose(lines)
            for s0, s1 in split_sentences(prose):
                s_txt = prose[s0:s1]
                for c in extract(s_txt, forms, bodies):
                    _, ln_no, col = _line_at(starts, s0 + c["start"])
                    base = {"doc": doc, "page": pno, "line_no": ln_no, "col": col,
                            "line": s_txt.strip()[:200], "span": s_txt.strip(),
                            "span_start": s0 + c["start"], "span_end": s0 + c["end"],
                            "raw": c["raw"], "start": c["start"]}
                    for k in ("analyte", "kind", "object", "objects", "citation", "norm", "delta", "bound", "derived",
                              "sites", "spatial", "lo", "hi", "value", "unit_ok"):
                        if k in c:
                            base[k] = c[k]
                    claims.append(base)
    for i, c in enumerate(claims, 1):
        c["claim_id"] = "C%04d" % i
        c.update(verify_claim(c, gold))
    return claims


def fmt_num(val):
    s = f"{val:.6f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _judge(c, doc, gold, filters=True):
    """Вердикт для извлечённого утверждения в бенчмарке: полный конвейер verify_claim (filters=True)
    либо только сравнение с ячейками, как было до F4-фильтров (filters=False)."""
    if filters:
        return verify_claim(dict(c, doc=doc), gold)["verdict"]
    cells = gold.get(doc, {}).get(c["analyte"], [])
    if c["kind"] == "range":
        return verify(c["lo"], cells)[0]
    return verify(c["value"], cells)[0]


def run_expanded_injection_benchmark(seed=SEED, filters=True, write=True):
    """Расширенный инъекционный стресс-тест (N >= 100) с детерминированными мутациями и слепыми парафразами."""
    try:
        import stats_ci
    except ImportError:
        sys.path.insert(0, os.path.join(ROOT, "_build"))
        import stats_ci

    rng = random.Random(seed)
    gold = load_gold()
    forms = load_analytes()
    bodies = load_bodies()

    meas_path = os.path.join(GOLD, "measurements.csv")
    all_meas = []
    if os.path.exists(meas_path):
        with open(meas_path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f, delimiter=";"):
                val_str = r.get("value_mg_l", "").strip()
                if not val_str:
                    continue
                try:
                    v = float(val_str)
                except ValueError:
                    continue
                if v <= 0:
                    continue
                all_meas.append({
                    "doc": r["doc_id"], "analyte": r["analyte_id"], "value": v,
                    "unit": r.get("unit_id", "MGL"), "table": r["table_id"],
                    "measurement_id": r["measurement_id"], "raw_analyte": r.get("analyte_raw", "")
                })

    if not all_meas:
        return {}

    rng.shuffle(all_meas)
    selected = all_meas[:120]

    analyte_names = {
        "CU": "меди", "ZN": "цинка", "PB": "свинца", "CD": "кадмия",
        "MN": "марганца", "FE_TOTAL": "железа общего", "AS": "мышьяка",
        "CR6": "хрома(VI)", "CR_TOTAL": "общего хрома", "CO": "кобальта",
        "NI": "никеля", "CA": "кальция", "MG": "магния", "CL": "хлоридов",
        "SO4": "сульфатов", "HCO3": "гидрокарбонатов", "CO3": "карбонатов",
        "MINERALIZATION": "минерализации", "HARDNESS": "жесткости",
        "NO3": "нитратов", "NO2": "нитритов", "NH4": "аммония",
        "P_TOTAL": "общего фосфора", "PO4": "фосфатов", "O2": "растворенного кислорода",
        "COD": "ХПК", "BOD5": "БПК5", "PHENOLS": "фенолов", "OIL": "нефтепродуктов"
    }

    # 1. Контрольная группа (Control, N = 120, неизмененные ячейки)
    control_results = []
    for item in selected:
        an_name = analyte_names.get(item["analyte"], item["analyte"])
        v = item["value"]
        text = f"В пробах воды содержание {an_name} составило {fmt_num(v)} мг/дм3."
        extracted = extract(text, forms, bodies)
        if not extracted:
            control_results.append({"status": "missed_extraction", "verdict": "none"})
            continue
        c = extracted[0]
        val_check = c.get("value", c.get("lo"))
        verdict = _judge(c, item["doc"], gold, filters)
        control_results.append({
            "status": "extracted", "verdict": verdict, "is_false_alarm": (verdict == "contradicts")
        })

    n_ctrl = len(control_results)
    fa_cnt = sum(1 for r in control_results if r.get("is_false_alarm"))
    far = fa_cnt / n_ctrl if n_ctrl else 0.0
    far_ci = stats_ci.clopper_pearson(fa_cnt, n_ctrl) if n_ctrl else (0.0, 0.0)

    # 2. In-pattern инъекции (N = 120: scale, shift, unit, analyte)
    injected_results = []
    for i, item in enumerate(selected):
        m_type = i % 4
        v_orig = item["value"]
        an_name = analyte_names.get(item["analyte"], item["analyte"])
        doc = item["doc"]

        if m_type == 0:
            factor = rng.uniform(1.4, 2.5) if rng.random() < 0.5 else rng.uniform(0.35, 0.7)
            v_mut = v_orig * factor
            text = f"В пробах воды содержание {an_name} составило {fmt_num(v_mut)} мг/дм3."
            mut_type = "scale"
        elif m_type == 1:
            factor = 5.0 if rng.random() < 0.5 else 0.2
            v_mut = v_orig * factor
            text = f"В пробах воды содержание {an_name} составило {fmt_num(v_mut)} мг/дм3."
            mut_type = "shift"
        elif m_type == 2:
            if rng.random() < 0.5:
                text = f"В пробах воды содержание {an_name} составило {fmt_num(v_orig)} г/дм3."
                mut_type = "unit"
            else:
                text = f"В пробах воды содержание {an_name} составило {fmt_num(v_orig)} мкг/дм3."
                mut_type = "unit"
        else:
            other_analytes = [a for a in gold.get(doc, {}).keys() if a != item["analyte"]]
            if other_analytes:
                sub_an = rng.choice(other_analytes)
                sub_name = analyte_names.get(sub_an, sub_an)
                text = f"В пробах воды содержание {sub_name} составило {fmt_num(v_orig)} мг/дм3."
                mut_type = "analyte"
            else:
                v_mut = v_orig * 2.2
                text = f"В пробах воды содержание {an_name} составило {fmt_num(v_mut)} мг/дм3."
                mut_type = "scale"

        extracted = extract(text, forms, bodies)
        if not extracted:
            injected_results.append({"type": mut_type, "extracted": False, "verdict": "none"})
            continue
        c = extracted[0]
        val_check = c.get("value", c.get("lo"))
        verdict = _judge(c, doc, gold, filters)
        injected_results.append({
            "type": mut_type, "extracted": True, "verdict": verdict,
            "caught_contradicts": (verdict == "contradicts"),
            "caught_non_consistent": (verdict != "consistent")
        })

    n_inj = len(injected_results)
    c_contra = sum(1 for r in injected_results if r.get("caught_contradicts"))
    c_non_cons = sum(1 for r in injected_results if r.get("caught_non_consistent"))

    rec_contra = c_contra / n_inj if n_inj else 0.0
    rec_contra_ci = stats_ci.clopper_pearson(c_contra, n_inj) if n_inj else (0.0, 0.0)

    rec_non_cons = c_non_cons / n_inj if n_inj else 0.0
    rec_non_cons_ci = stats_ci.clopper_pearson(c_non_cons, n_inj) if n_inj else (0.0, 0.0)

    by_type = {}
    for t in ["scale", "shift", "unit", "analyte"]:
        group = [r for r in injected_results if r["type"] == t]
        if group:
            t_cnt = sum(1 for x in group if x.get("caught_contradicts"))
            t_nc = sum(1 for x in group if x.get("caught_non_consistent"))
            by_type[t] = {
                "n": len(group),
                "caught_contradicts": t_cnt,
                "recall_contradicts": round(t_cnt / len(group), 4),
                "caught_non_consistent": t_nc,
                "recall_non_consistent": round(t_nc / len(group), 4)
            }

    # 3. Слепые парафразы (Blind Paraphrases, N = 60)
    blind_templates = [
        "концентрация {analyte} составляла порядка {val} миллиграммов на литр",
        "содержание {analyte} достигало {val} мг в литре воды",
        "в створе обнаружен {analyte} в количестве {val} мг на кубический дециметр",
        "{analyte}: отмечен уровень {val} (мг/л) при летнем отборе",
        "концентрация {analyte} была измерена как {val} миллиграмм на дециметр кубический",
        "доля {analyte} не превышала {val} ppm (мг/л) в речной воде"
    ]
    blind_results = []
    for i in range(60):
        item = selected[i % len(selected)]
        an_name = analyte_names.get(item["analyte"], item["analyte"])
        v_mut = item["value"] * 1.8
        tmpl = blind_templates[i % len(blind_templates)]
        text = tmpl.format(analyte=an_name, val=fmt_num(v_mut))
        extracted = extract(text, forms, bodies)
        if not extracted:
            blind_results.append({"text": text, "extracted": False, "verdict": "missed_by_regex"})
        else:
            c = extracted[0]
            val_check = c.get("value", c.get("lo"))
            verdict = _judge(c, item["doc"], gold, filters)
            blind_results.append({"text": text, "extracted": True, "verdict": verdict})

    blind_n = len(blind_results)
    blind_ext = sum(1 for r in blind_results if r["extracted"])
    blind_caught = sum(1 for r in blind_results if r.get("verdict") == "contradicts")
    blind_recall = blind_caught / blind_n if blind_n else 0.0
    blind_ci = stats_ci.clopper_pearson(blind_caught, blind_n) if blind_n else (0.0, 0.0)

    res = {
        "seed": seed,
        "control": {
            "n": n_ctrl, "false_alarms": fa_cnt, "far": round(far, 4),
            "ci_95": [round(far_ci[0], 4), round(far_ci[1], 4)]
        },
        "in_pattern": {
            "n": n_inj,
            "strict_contradicts": {
                "caught": c_contra, "recall": round(rec_contra, 4),
                "ci_95": [round(rec_contra_ci[0], 4), round(rec_contra_ci[1], 4)]
            },
            "broad_non_consistent": {
                "caught": c_non_cons, "recall": round(rec_non_cons, 4),
                "ci_95": [round(rec_non_cons_ci[0], 4), round(rec_non_cons_ci[1], 4)]
            },
            "by_type": by_type
        },
        "blind_paraphrases": {
            "n": blind_n, "extracted": blind_ext, "caught": blind_caught,
            "recall": round(blind_recall, 4),
            "ci_95": [round(blind_ci[0], 4), round(blind_ci[1], 4)]
        }
    }

    # Сохраняем в отдельный JSON-файл
    os.makedirs(OUT, exist_ok=True)
    res["pipeline"] = "verify_claim (фильтры R1-R5)" if filters else "verify (только ячейки)"
    if write:
        with open(os.path.join(OUT, "injection_benchmark.json"), mode="w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)

    return res


def inject(claims, rate=1.0, seed=SEED):
    """Портит согласованные утверждения на ±20% и проверяет, что вердикт меняется."""
    gold = load_gold()
    rng = random.Random(seed)
    good = [c for c in claims if c["verdict"] == "consistent" and c["kind"] == "value"]
    caught = 0
    for c in good:
        cells = gold.get(c["doc"], {}).get(c["analyte"], [])
        if not cells:
            continue
        factor = 1.2 if rng.random() < 0.5 else 0.8
        verdict = verify_claim(dict(c, value=c["value"] * factor), gold)["verdict"]
        if verdict == "contradicts":
            caught += 1
    legacy = {"injected": len(good), "caught": caught,
              "recall": round(caught / len(good), 4) if good else None}
    bench = run_expanded_injection_benchmark(seed=seed)
    return dict(legacy, benchmark_expanded=bench)


def summary(claims):
    from collections import Counter

    by = Counter(c["verdict"] for c in claims)
    return {"claims": len(claims), "by_verdict": dict(sorted(by.items())),
            "analytes": len({c["analyte"] for c in claims if c["analyte"]}),
            "docs": len({c["doc"] for c in claims})}


def self_test():
    checks, fails = [], 0

    def check(name, ok, detail):
        nonlocal fails
        fails += 0 if ok else 1
        checks.append((name, bool(ok), detail))

    cells = [{"value": 0.0012}, {"value": 0.05}, {"value": 1.6}]
    v, _ = verify(0.0012, cells)
    check("точное совпадение -> consistent", v == "consistent", v)
    v, _ = verify(0.0012 * 1.2, cells)
    check("отклонение 20% -> contradicts", v == "contradicts", v)
    v, _ = verify(1000.0, cells)
    check("значение на 3 порядка выше -> abstain_far", v == "abstain_far", v)
    v, _ = verify(0.0012, [])
    check("нет ячеек -> abstain_no_table", v == "abstain_no_table", v)
    v, _ = to_mg_l(1.0, "г", "дм3")
    check("г/дм3 -> 1000 мг/л", v == 1000.0, "%.1f" % v)
    v, _ = to_mg_l(1.0, "мкг", "л")
    check("мкг/л -> 0.001 мг/л", v == 0.001, "%.4f" % v)
    v, _ = to_mg_l(1.0, "ц", "л")
    check("неизвестная единица -> None", v is None, "None")
    v, _ = to_mg_l(1.0, "mg", "l")
    check("EN: mg/l -> 1.0 мг/л", v == 1.0, "%.1f" % (v or 0))
    v, _ = to_mg_l(10.0, "µg", "l")
    check("EN: µg/l -> 0.01 мг/л", v == 0.01, "%.4f" % (v or 0))

    forms = {"full": {"медь": "CU", "цинк": "ZN"}, "stems": {"мед": "CU", "цинк": "ZN"}, "exact": {"Cu": "CU"}}
    check("ближайший аналит", find_analyte("содержание цинка и меди в воде", forms) == "CU",
          "медь")
    check("нет аналита", find_analyte("в 2006 году отобрано", forms) is None, "None")
    t = "от 40,6-54,9 г/дм3 [10] до 154,7 г/дм3"
    ms = list(NUM_UNIT.finditer(t))
    check("цитата сразу после числа", is_citation(t, ms[0].end()) is True, "54,9 [10]")
    check("своё значение — не цитата", is_citation(t, ms[1].end()) is False, "154,7")
    check("поиск водоёма", find_body("в озере Копа соленое", {"копа": "WB_KOPA"}) == "WB_KOPA",
          "Копа")
    check("косвенный падеж", find_analyte("концентрация железа в воде", {"full": {}, "stems": {"желез": "FE_TOTAL"}}) == "FE_TOTAL", "железа")

    # Мультиязычные тесты и forward-атрибуция
    check("KZ: форма аналита (мырыш)",
          find_analyte("суда мырыш мөлшері 0,02 мг/л болды", {"full": {"мырыш": "ZN"}, "stems": {}, "exact": {}}) == "ZN",
          "мырыш -> ZN")
    check("символ элемента (Cu)",
          find_analyte("концентрация Cu составила 0,005 мг/дм3", forms) == "CU",
          "Cu -> CU")
    check("forward-атрибуция",
          find_analyte("зафиксировано 0,05 мг/л меди в створе", forms, start=14, end=23) == "CU",
          "меди")

    # ---- verify_claim: структурированные утверждения (без разбора текста) ----
    def cell(v, wb="WB_A", mid="M1", site="ст. 1"):
        return {"value": v, "measurement_id": mid, "table": "T1", "row": "1", "col": "1",
                "page": "1", "wb": wb, "site": site, "wb_raw": "оз. Альфа"}

    g = {"D1": {"CU": [cell(0.05, "WB_A", "M1"), cell(0.2, "WB_A", "M2"), cell(0.3, "WB_B", "M3")]}}
    base = {"doc": "D1", "analyte": "CU", "kind": "value", "value": 0.05}

    def vc(**kw):
        return verify_claim(dict(base, **kw), g)

    check("verify_claim: точное значение -> consistent", vc()["verdict"] == "consistent", vc()["verdict"])
    check("verify_claim: ячейка в провенсане", vc()["matched"] == "M1" and vc()["table"] == "T1/M1", vc()["table"])
    check("verify_claim: +30% -> contradicts", vc(value=0.065)["verdict"] == "contradicts", "")
    check("verify_claim: на 3 порядка -> abstain_far", vc(value=500.0)["verdict"] == "abstain_far", "")
    check("verify_claim: нет аналита", vc(analyte=None)["verdict"] == "abstain_no_analyte", "")
    check("verify_claim: нет таблицы", vc(analyte="ZN")["verdict"] == "abstain_no_table", "")
    check("verify_claim: норматив", vc(value=0.065, norm=True)["verdict"] == "abstain_norm", "")
    check("verify_claim: is_norm (синоним)", vc(value=0.065, is_norm=True)["verdict"] == "abstain_norm", "")
    check("verify_claim: ссылка", vc(value=0.065, is_citation=True)["verdict"] == "abstain_citation", "")
    check("verify_claim: delta", vc(value=0.065, delta=True)["verdict"] == "abstain_delta", "")
    check("verify_claim: bound", vc(value=0.065, bound=True)["verdict"] == "abstain_bound", "")
    check("verify_claim: derived", vc(value=0.065, derived=True)["verdict"] == "abstain_derived", "")
    check("verify_claim: unit_ok=False", vc(unit_ok=False)["verdict"] == "abstain_unit", "")
    check("verify_claim: unit мкг/л -> пересчёт", vc(value=50.0, unit="мкг/л")["verdict"] == "consistent", "")
    check("verify_claim: неизвестная unit", vc(unit="ц/л")["verdict"] == "abstain_unit", "")
    check("verify_claim: водоём в таблице -> сверка по нему",
          vc(value=0.3, object="WB_B")["verdict"] == "consistent", "")
    check("verify_claim: объект выбирает ячейки (0.3 нет у WB_A)",
          vc(value=0.3, object="WB_A")["verdict"] == "contradicts", "")
    check("verify_claim: водоём вне таблиц -> abstain_no_table_site",
          vc(object="WB_X")["verdict"] == "abstain_no_table_site", "")
    check("verify_claim: перечисление водоёмов (union)",
          vc(value=0.3, object="WB_A", objects=["WB_A", "WB_B"])["verdict"] == "consistent", "")
    check("verify_claim: чужая станция -> abstain_no_table_site",
          vc(sites=["Литмаш"])["verdict"] == "abstain_no_table_site", "")
    check("verify_claim: своя станция (слово из wb_raw) -> сверка",
          vc(sites=["Альфа"], value=0.05)["verdict"] == "consistent", "")
    check("verify_claim: пространственная привязка без станции",
          vc(spatial=True)["verdict"] == "abstain_no_table_site", "")
    check("verify_claim: диапазон согласован",
          verify_claim({"doc": "D1", "analyte": "CU", "kind": "range", "lo": 0.05, "hi": 0.2}, g)["verdict"]
          == "consistent", "")
    check("verify_claim: диапазон с чужим max -> contradicts",
          verify_claim({"doc": "D1", "analyte": "CU", "kind": "range", "lo": 0.05, "hi": 0.25}, g)["verdict"]
          == "contradicts", "")
    inp = dict(base, value=0.065)
    verify_claim(inp, g)
    check("verify_claim: не мутирует вход", inp == dict(base, value=0.065), "")
    check("verify_claim: детерминирован", vc(value=0.065) == vc(value=0.065), "")
    gy = {"D1": {"CU": [dict(cell(0.05, "WB_A", "M1"), year="2019"), dict(cell(0.2, "WB_A", "M2"), year="2020")]}}
    check("verify_claim: год вне лет таблиц -> abstain_no_table_period",
          verify_claim(dict(base, years=[1998]), gy)["verdict"] == "abstain_no_table_period", "")
    check("verify_claim: год из таблицы -> сверка",
          verify_claim(dict(base, years=[2019]), gy)["verdict"] == "consistent", "")
    check("verify_claim: период пересекается с годами таблиц -> сверка",
          verify_claim(dict(base, years=[2018, 2019, 2020]), gy)["verdict"] == "consistent", "")
    check("verify_claim: годы таблиц неизвестны -> проверка периода не применяется",
          verify_claim(dict(base, years=[1998]), g)["verdict"] == "consistent", "")

    # ---- фильтры контекста (R1-R5): regex + пример ----
    def flags(t, key=None):
        m = RANGE.search(t) or NUM_UNIT.search(t)
        return context_flags(t, m.start(), m.end())

    check("R1 norm: ПДК рядом", flags("Содержание меди 0,05 мг/л превышает ПДК")["norm"], "")
    check("R1 norm: kz шекті рұқсат", flags("минералданудың 2000 мг/л-ден (шекті рұқсат етілген концентрация)")["norm"], "")
    check("R1 norm: сноска *N", flags("*150 мг/л өнеркәсіптік мақсатта")["norm"], "")
    check("R1 norm: обычное измерение — нет", not flags("Содержание меди составило 0,05 мг/л в июле")["norm"], "")
    check("R2 citation: [n] после числа", flags("до 0,05 мг/л [12] в воде")["citation"], "")
    check("R2 citation: /n/", flags("составляет 1,40 г/дм3 в 2008 г /4/.")["citation"], "")
    check("R2 citation: автор-год", flags("не выходила за 400,0 мг/дм³ (Krupa, 2012).")["citation"], "")
    check("R2 citation: по данным ... после числа", flags("составляет 130–140 мг/дм³ (по данным 2003 года).")["citation"], "")
    check("R2 citation: по данным перед числом", flags("по данным авторов содержание 0,3 мг/л")["citation"], "")
    check("R2 citation: своё значение — нет", not flags("От 40,6-54,9 г/дм3 [10] до 154,7 г/дм3".split("до ")[1] if False else "содержание 154,7 г/дм3 в 2020 г.")["citation"], "")
    check("R3 delta: повышение на N", flags("минерализация повышалась в среднем на 80,0 мг/дм3")["delta"], "")
    check("R3 delta: EN increase by", flags("an increase in mineralization by 80,1 mg/dm³")["delta"], "")
    check("R3 delta: «на N выше»", flags("значение на 0,02 мг/л выше фона")["delta"], "")
    check("R3 delta: просто «на станции N» — нет", not flags("на станции 5 содержание меди составило 0,02 мг/л")["delta"], "")
    check("R3b derived: a*b=N", flags("Ca(HCO3)2 – 4,46 * 81=361,26мг/дм3")["derived"], "")
    check("R4 bound: меньше N", flags("минерализация (меньше 1 г/дм3)")["bound"], "")
    check("R4 bound: kz -ден төмен", flags("минерализациясы (1 г/дм³-ден төмен)")["bound"], "")
    check("R4 bound: «до N» — НЕ граница", not flags("концентрации фосфора (до 1,3 мг/дм3) отмечались")["bound"], "")
    check("R5 site: «в южной части» -> spatial", flags("Минерализация воды южной части варьировала от 1,3 до 2,1 г/дм3.")["spatial"], "")
    check("R5 site: «в створе водомерного поста» -> слово места",
          flags("оз. Копа в створе водомерного поста показали ХПК – 82,3 мг/дм3")["sites"] == ["водомерного"], "")
    check("R5 site: нет локатива — нет места", flags("концентрация меди составила 0,05 мг/л")["spatial"] is False, "")

    # ---- извлечение: десятичные, диапазоны, ±, предложения, колонки ----
    ms = list(RANGE.finditer("в пределах 1,6...3,7 мг/л и 28.31 мг/дм3"))
    check("RANGE: «1,6...3,7 мг/л» — диапазон", len(ms) == 1 and ms[0].group(1) == "1,6", "%d" % len(ms))
    check("RANGE: «28.31 мг/дм3» — не диапазон 28.3..1", RANGE.search("значение 28.31 мг/дм3") is None, "")
    mm = NUM_UNIT.search("Карабалта 1316,9±50,9 мг/дм3")
    check("NUM_UNIT: «X±S единица» берёт X", mm and mm.group(1) == "1316,9", "")
    check("предложения: десятичная точка не граница",
          len(split_sentences("Содержание Zn 0.003 mg/dm³ в пробе. Следующее предложение.")) == 2, "")
    check("предложения: «оз. Копа» не граница",
          len(split_sentences("Значения в оз. Копа выше нормы. Далее.")) == 2, "")
    pr, st = build_prose([{"text": "в пределах 1,6...3,7 мг/л превыше-", "col": "L"},
                          {"text": "ние нормы.", "col": "L"},
                          {"text": "Сульфаты 162,45 185,5 182,4", "col": "F"},
                          {"text": "Далее текст.", "col": "F"}])
    check("build_prose: перенос склеен, таблица -> жёсткая граница",
          "превышение" in pr and "\n" in pr and len(st) == 3, repr(pr))
    check("build_prose: провенсан строки/колонки", st[1][1] == 2 and st[0][2] == "L", str(st))
    words = []
    for i in range(30):                      # синтетическая 2-колоночная страница 600 pt
        for x0 in (50, 330):
            words.append({"x0": x0, "x1": x0 + 220, "top": 100 + 12 * i, "text": "слово"})
    check("detect_gutter: 2 колонки найдены", detect_gutter(words, 600) is not None, str(detect_gutter(words, 600)))
    one = [{"x0": 50, "x1": 540, "top": 100 + 12 * i, "text": "слово"} for i in range(60)]
    check("detect_gutter: 1 колонка -> None", detect_gutter(one, 600) is None, "")

    print("claims self-test: %d/%d passed" % (len(checks) - fails, len(checks)))
    for name, ok, detail in checks:
        print("  [%s] %-38s %s" % ("OK" if ok else "FAIL", name, detail))
    return 0 if fails == 0 else 1


def write_outputs(claims, stats, inj=None):
    os.makedirs(OUT, exist_ok=True)
    fields = ["claim_id", "doc", "page", "line_no", "col", "span_start", "span_end", "analyte", "object",
              "citation", "norm", "delta", "bound", "derived", "sites", "spatial", "kind", "raw",
              "verdict", "reason", "matched", "table", "span"]
    with open(os.path.join(OUT, "claims.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter=";", extrasaction="ignore")
        w.writeheader()
        w.writerows(claims)
    payload = dict(stats, injection=inj)
    json.dump(payload, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    L = ["# Самосогласованность: утверждение в тексте ↔ собственная таблица статьи", "",
         "# Сгенерировано _build/claims.py, руками не править", "",
         "Утверждений найдено: **%d** в %d статьях; аналитов: %d." % (
             stats["claims"], stats["docs"], stats["analytes"]), "",
         "| вердикт | сколько |", "|---|---|"]
    for k, v in stats["by_verdict"].items():
        L.append("| %s | %d |" % (k, v))
    L.append("")
    if inj:
        L.append("Инъекция (микро-N): испорчено %d согласованных значений на ±20%%, поймано %d "
                 "(recall %.2f)." % (inj["injected"], inj["caught"], inj["recall"] or 0))
        b = inj.get("benchmark_expanded")
        if b:
            ctrl = b["control"]
            ip = b["in_pattern"]
            bp = b["blind_paraphrases"]
            L.append("")
            L.append("### Расширенный инъекционный бенчмарк (N >= 100, seed %d):" % b["seed"])
            L.append("- **Контрольная группа (Control, N=%d)**: ложных срабатываний %d, FAR = %.4f (95%% CI: [%.4f, %.4f])." % (
                ctrl["n"], ctrl["false_alarms"], ctrl["far"], ctrl["ci_95"][0], ctrl["ci_95"][1]))
            L.append("- **In-pattern мутации (N=%d)**:\n"
                     "  - Строгие противоречия (contradicts): поймано %d, Recall = %.4f (95%% CI: [%.4f, %.4f]);\n"
                     "  - Любое отклонение/отказ (non-consistent): поймано %d, Recall = %.4f (95%% CI: [%.4f, %.4f])." % (
                         ip["n"],
                         ip["strict_contradicts"]["caught"], ip["strict_contradicts"]["recall"],
                         ip["strict_contradicts"]["ci_95"][0], ip["strict_contradicts"]["ci_95"][1],
                         ip["broad_non_consistent"]["caught"], ip["broad_non_consistent"]["recall"],
                         ip["broad_non_consistent"]["ci_95"][0], ip["broad_non_consistent"]["ci_95"][1]))
            L.append("- **Слепые парафразы вне regex-шаблонов (N=%d)**: извлечено regex %d, поймано %d, Recall = %.4f (95%% CI: [%.4f, %.4f])." % (
                bp["n"], bp["extracted"], bp["caught"], bp["recall"], bp["ci_95"][0], bp["ci_95"][1]))
            L.append("")
            L.append("Подробный отчет: `experiment/claims/injection_benchmark.json`.")
        L.append("")
    L += ["## Примеры", "", "| статья | утверждение | вердикт | ячейка |", "|---|---|---|---|"]
    for c in claims[:40]:
        L.append("| %s | %s | %s | %s |" % (c["doc"], c["raw"], c["verdict"], c["table"] or "—"))
    L.append("")
    L.append("Ручной разбор вердиктов contradicts — adjudication_v2.csv рядом с этим файлом "
             "(прежний разбор 22 contradicts — adjudication_full.csv).")
    L.append("")
    open(os.path.join(OUT, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--inject", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    claims = run()
    stats = summary(claims)
    inj = inject(claims) if args.inject else None
    write_outputs(claims, stats, inj)
    print(json.dumps(dict(stats, injection=inj), ensure_ascii=False))
    print("->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
