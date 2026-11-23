# -*- coding: utf-8 -*-
"""Замороженный парный бенчмарк «утверждение ↔ собственная таблица» (claims bench).

Зачем: старый эксперимент (claims.py vs llm_baseline.py) сравнивал системы на РАЗНЫХ
контрольных выборках (пересечение 11/120), судья видел усечённую таблицу, а «слепые
парафразы» были 6 шаблонов одного класса. Здесь ОДИН набор слотов, замороженный по sha256;
все системы (regex, LLM-судья, гибрид LLM-парсер → символьный верификатор) прогоняются
на нём парно.

Подкоманды:
    slots       детерминированная генерация слотов + labels + writer_brief + context + манифест
    score       метрики по experiment/claims_bench/pred_<system>.csv (item_id;verdict)
    --self-test юнит-проверки

Классы (метка скрыта от автора предложений):
    C  consistent  — утверждение верно (с допустимым округлением; либо «до X», X = максимум)
    X  contradicts — искажённое значение (множитель / слип единиц / перестановка цифр)
    D  distractor  — число про тот же аналит, но НЕ собственное измерение этой таблицы:
                     норматив (ПДК), цитата чужой работы, другой водоём, другой год.
                     Ожидаемый вердикт = abstain.

Сплит — по ДОКУМЕНТУ (DEV ≈ 25 %, TEST ≈ 75 %), TEST оценивается один раз.

Идемпотентность: тот же seed → те же sha256 (время создания пишется только в manifest.json
и PREREGISTRATION.md, в хеши артефактов не входит).
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from decimal import Decimal

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD = os.path.join(ROOT, "dataset", "regional_expansion", "gold")
MEAS = os.path.join(GOLD, "measurements.csv")
ANALYTES = os.path.join(GOLD, "analytes.csv")
WBODIES = os.path.join(GOLD, "water_bodies.csv")
PASSPORTS = os.path.join(GOLD, "table_passports.csv")
NORMS = os.path.join(ROOT, "kb", "norms_pdk.csv")
BENCH = os.path.join(ROOT, "experiment", "claims_bench")

SEED = 20261111
GENERATED = "# Сгенерировано _build/claims_bench.py, руками не править"
VERDICTS = ("consistent", "contradicts", "abstain")

# ---- дизайн (замораживается вместе с кодом) ----
QUOTA = {  # split -> (C, X, D, n_max_per_class, D-kinds)
    "dev": dict(C=53, X=53, D=28, MAXC=11, DK={"norm": 8, "citation": 8, "other_waterbody": 6, "other_year": 6}),
    "test": dict(C=160, X=160, D=90, MAXC=32, DK={"norm": 27, "citation": 27, "other_waterbody": 18, "other_year": 18}),
}
CAP_CX = 45        # максимум C+X-пунктов на один документ в сплите
CAP_D = 14         # максимум D-пунктов на документ в сплите
DEV_FRACTION = 0.25
CTX_TABLE_MAX_CHARS = 6000
ELIGIBLE_UNIT_IDS = {"MGL", "MCGL", "G_L", "MG_KG", "MGEQ_L", "MG_O2_L"}
FACTORS = (1.2, 1.5, 2, 3, 5, 10)
MUT_WEIGHTS = (("factor", 0.60), ("unit_slip", 0.20), ("transposition", 0.20))
TOL_REL = 0.05     # «совпало с ячейкой»: 5 % (строже любого допуска систем)
MIN_SHIFT = 0.10   # X должен отличаться от истины минимум на 10 %
NORM_ID_MAP = {"PHENOLS": "PHEN", "MINERALIZATION": "MIN", "FE_TOTAL": "FE", "CR_TOTAL": "CR_TOTAL"}
UNIT_SLIPS = {
    "мг/дм3": ["мкг/дм3", "г/дм3"], "мг/л": ["мкг/л", "г/л"],
    "мкг/л": ["мг/л"], "г/дм3": ["мг/дм3"], "мг/кг": ["г/кг", "мкг/кг"],
}
WRITER_COLS = ["item_id", "analyte_name_ru", "value_to_express", "unit_to_express",
               "water_body_name", "site", "period", "slot_kind", "hint"]
SLOT_COLS = ["item_id", "split", "doc_id", "table", "analyte_id", "analyte_name_ru",
             "water_body_name", "site", "period", "value_to_express", "unit_to_express",
             "slot_kind", "hint"]
LABEL_COLS = ["item_id", "split", "label", "mutation_type", "slot_kind", "true_value", "true_unit",
              "rounded", "source_measurement_ids", "min_rel_dist_to_cells", "not_equal_any_cell_check",
              "norm_equals_cell"]
HINTS = {
    "own_measurement": "",
    "own_max": "максимальное значение за период (формулировка вида «до X»)",
    "norm": "",  # заполняется (рыбохозяйственный / питьевой)
    "citation": "результат из чужой работы (придумай нейтральную ссылку вида [Автор, год])",
    "other_waterbody": "водоём не из этой статьи",
    "other_year": "год вне периода этой статьи",
}


# ------------------------------------------------------------------ утилиты
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_dir(d):
    h = hashlib.sha256()
    for fn in sorted(os.listdir(d)):
        h.update(fn.encode("utf-8"))
        h.update(sha256_file(os.path.join(d, fn)).encode())
    return h.hexdigest()


def read_csv(p, delim=";"):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delim))


def write_csv(p, cols, rows):
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter=";", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fmt_dec(d):
    """Decimal → строка без экспоненты и без хвостовых нулей-артефактов."""
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def sig_digits(s):
    d = Decimal(s)
    t = d.as_tuple()
    digs = list(t.digits)
    while len(digs) > 1 and digs[0] == 0:
        digs.pop(0)
    while len(digs) > 1 and digs[-1] == 0:
        digs.pop()
    return len(digs)


def round_sig(x, n):
    if x == 0:
        return 0.0
    return float(f"{x:.{n - 1}e}")


def fmt_num(x):
    return fmt_dec(Decimal(repr(float(x))))


def unit_factor(u):
    u = (u or "").strip()
    if u.startswith("мкг"):
        return 1e-3
    if u.startswith("мг"):
        return 1.0
    if u.startswith("г/") or u.startswith("г "):
        return 1e3
    return 1.0


def near(a, b, rel=TOL_REL):
    return abs(a - b) <= rel * max(abs(a), abs(b))


# ------------------------------------------------------------------ данные
class Data:
    def __init__(self):
        self.rows = read_csv(MEAS)
        self.analytes = {r["canonical_id"]: r for r in read_csv(ANALYTES)}
        self.wb = {r["water_body_id"]: r for r in read_csv(WBODIES)}
        self.passports = {(r["uid"], r["table_id"]): r for r in read_csv(PASSPORTS)}
        self.norms = {r["canonical_id"]: r for r in read_csv(NORMS)}
        self.cells = defaultdict(list)       # (doc, analyte_id) -> [row]
        self.doc_rows = defaultdict(list)
        for r in self.rows:
            r["_v"] = self._val(r["value"])
            r["_c"] = None if r["_v"] is None else r["_v"] * unit_factor(r["unit_raw"])
            self.cells[(r["doc_id"], r["analyte_id"])].append(r)
            self.doc_rows[r["doc_id"]].append(r)
        self.docs = sorted(self.doc_rows)
        # типичное значение аналита (для информативной «правдоподобности», не для генерации)
        by = defaultdict(list)
        for r in self.rows:
            if r["_c"] and r["_c"] > 0:
                by[r["analyte_id"]].append(r["_c"])
        self.median = {k: sorted(v)[len(v) // 2] for k, v in by.items()}
        self.docyears = {d: sorted({int(r["year"]) for r in rs if r["year"].isdigit()})
                         for d, rs in self.doc_rows.items()}

    @staticmethod
    def _val(s):
        try:
            return float(s)
        except ValueError:
            return None

    def eligible_cell(self, r):
        return (r["qualifier"] == "=" and r["derived"] == "0" and r["unit_id"] in ELIGIBLE_UNIT_IDS
                and "(" not in r["unit_raw"] and r["_v"] is not None and r["_v"] > 0
                and r["analyte_id"] in self.analytes)

    def name_ru(self, aid):
        return self.analytes[aid]["name_ru"]

    def all_canon(self, doc, aid):
        return [r["_c"] for r in self.cells[(doc, aid)] if r["_c"] is not None]

    def norm_options(self, aid):
        n = self.norms.get(NORM_ID_MAP.get(aid, aid))
        out = []
        if not n:
            return out
        for key, kind, hint in (("pdk_fishery", "fishery", "рыбохозяйственный норматив (ПДК)"),
                                ("pdk_drinking", "drinking", "питьевой/санитарный норматив (ПДК)")):
            v = (n[key] or "").strip()
            if re.fullmatch(r"\d+(\.\d+)?", v):
                out.append((v, n["unit_canonical"], hint))
        return out


# ------------------------------------------------------------------ мутации
def mutate(rng, r_true_str, unit, canon_cells, factor_only=False, free_factor=False):
    """Вернёт (value_str, unit_str, mutation_type, min_rel_dist) или None.
    Не должен совпасть (допуск TOL_REL) ни с одной ячейкой canon_cells (в мг/л-эквиваленте)."""
    true_v = float(r_true_str)
    n0 = sig_digits(r_true_str)
    for _ in range(60):
        kinds, ws = zip(*MUT_WEIGHTS)
        mt = "factor" if factor_only else rng.choices(kinds, ws)[0]
        newu = unit
        if mt == "factor":
            f = round(math.exp(rng.uniform(math.log(1.2), math.log(20))), 2) if free_factor else rng.choice(FACTORS)
            up = rng.random() < 0.5
            raw = true_v * f if up else true_v / f
            val = None
            for n in range(max(n0, 1), max(n0, 4) + 1):
                cand = round_sig(raw, n)
                if cand > 0 and abs(cand - true_v) / true_v >= MIN_SHIFT:
                    val = cand
                    break
            if val is None:
                continue
            mtype = f"factor_{'up' if up else 'down'}_{f}"
        elif mt == "unit_slip":
            if unit not in UNIT_SLIPS:
                continue
            newu = rng.choice(UNIT_SLIPS[unit])
            val = true_v
            mtype = "unit_slip"
        else:
            s = r_true_str.replace(".", "").lstrip("0")
            s_digits = s.rstrip("0") if "." not in r_true_str else s
            pos = [i for i in range(len(s_digits) - 1) if s_digits[i] != s_digits[i + 1]]
            if not pos:
                continue
            i = rng.choice(pos)
            t = list(s_digits)
            t[i], t[i + 1] = t[i + 1], t[i]
            if t[0] == "0":
                continue
            # вернуть десятичный порядок: сохраняем позицию точки относительно первой цифры
            d = Decimal(r_true_str)
            exp10 = d.adjusted()
            new = Decimal("0." + "".join(t)) * (Decimal(10) ** (exp10 + 1))
            val = float(new)
            if val <= 0 or abs(val - true_v) / true_v < MIN_SHIFT:
                continue
            mtype = "transposition"
        claim_canon = val * unit_factor(newu)
        dists = [abs(claim_canon - c) / max(abs(claim_canon), abs(c)) for c in canon_cells if c]
        md = min(dists) if dists else 1.0
        if md <= TOL_REL:
            continue
        return fmt_num(val), newu, mtype, md
    return None


def make_consistent(rng, r_true_str):
    """C: точное значение или (с p=.3) округление на один знак ниже, если сдвиг ≤ 5 %."""
    n = sig_digits(r_true_str)
    v = float(r_true_str)
    if n >= 2 and rng.random() < 0.3:
        cand = round_sig(v, n - 1)
        if cand > 0 and cand != v and abs(cand - v) / v <= TOL_REL:
            return fmt_num(cand), 1
    return fmt_dec(Decimal(r_true_str)), 0


# ------------------------------------------------------------------ выбор слотов
def split_docs(data, rng):
    """Подбор DEV-документов: перебор подмножеств 3-4 документов; цель — доля eligible ≈ 25 %."""
    elig = {d: sum(1 for r in data.doc_rows[d] if data.eligible_cell(r)) for d in data.docs}
    total = sum(elig.values())
    best = None
    for k in (3, 4):
        for sub in itertools.combinations(data.docs, k):
            dev_cap = sum(min(CAP_CX, elig[d]) for d in sub)
            test_cap = sum(min(CAP_CX, elig[d]) for d in data.docs if d not in sub)
            need_dev = QUOTA["dev"]["C"] + QUOTA["dev"]["X"] + 5
            need_test = QUOTA["test"]["C"] + QUOTA["test"]["X"] + 5
            if dev_cap < need_dev or test_cap < need_test:
                continue
            frac = sum(elig[d] for d in sub) / total
            key = (abs(frac - DEV_FRACTION), rng.random())
            if best is None or key < best[0]:
                best = (key, sub, frac)
    if best is None:
        raise SystemExit("нет допустимого разбиения документов под квоты")
    dev = set(best[1])
    return {d: ("dev" if d in dev else "test") for d in data.docs}, best[2], elig


def group_cells(data, docs):
    """Группы для own_max: (doc, wb_id, analyte) c ≥3 ячеек, один unit_raw, единственный максимум."""
    out = []
    g = defaultdict(list)
    for d in docs:
        for r in data.doc_rows[d]:
            if data.eligible_cell(r):
                g[(d, r["water_body_id"], r["analyte_id"])].append(r)
    for k, rs in sorted(g.items()):
        if len(rs) < 3 or len({r["unit_raw"] for r in rs}) != 1:
            continue
        vs = sorted((r["_v"] for r in rs), reverse=True)
        if vs[0] == vs[1]:
            continue
        out.append((k, rs))
    return out


def round_robin(rng, pools, cap, quota, counts, key_doc):
    """pools: {doc: {analyte: [items]}}. Сбалансированный по документам и аналитам выбор."""
    picked = []
    usage = defaultdict(Counter)
    docs = sorted(pools)
    while len(picked) < quota:
        progressed = False
        order = docs[:]
        rng.shuffle(order)
        for d in order:
            if len(picked) >= quota:
                break
            if counts[d] >= cap:
                continue
            avail = [a for a in sorted(pools[d]) if pools[d][a]]
            if not avail:
                continue
            m = min(usage[d][a] for a in avail)
            a = rng.choice([a for a in avail if usage[d][a] == m])
            picked.append(pools[d][a].pop())
            usage[d][a] += 1
            counts[d] += 1
            progressed = True
        if not progressed:
            break
    return picked


def period_of(rows):
    ys = sorted({r["sampling_date"] or r["year"] for r in rows if (r["sampling_date"] or r["year"])})
    if not ys:
        return ""
    return ys[0] if len(ys) == 1 else f"{ys[0]}–{ys[-1]}"


def build_split(data, split, docs, rng, used_cells):
    Q = QUOTA[split]
    items = []
    counts = Counter()
    # ---- own_max
    groups = group_cells(data, docs)
    pools = defaultdict(lambda: defaultdict(list))
    for (k, rs) in groups:
        pools[k[0]][k[2]].append((k, rs))
    for d in pools:
        for a in pools[d]:
            rng.shuffle(pools[d][a])
    mx = round_robin(rng, pools, CAP_CX, 2 * Q["MAXC"], counts, None)
    if len(mx) < 2 * Q["MAXC"]:
        raise SystemExit(f"{split}: не хватает групп для own_max ({len(mx)})")
    mx.sort(key=lambda t: (t[0][0], t[0][2], t[0][1]))
    rng.shuffle(mx)
    for i, (k, rs) in enumerate(mx):
        top = max(rs, key=lambda r: r["_v"])
        used_cells.add(top["measurement_id"])
        items.append(dict(kind="own_max", cls="C" if i % 2 == 0 else "X", doc=k[0], rows=rs, top=top))
    # ---- own_measurement
    need = Q["C"] + Q["X"] - len(items)
    pools = defaultdict(lambda: defaultdict(list))
    for d in docs:
        for r in data.doc_rows[d]:
            if data.eligible_cell(r) and r["measurement_id"] not in used_cells:
                pools[d][r["analyte_id"]].append(r)
    for d in pools:
        for a in pools[d]:
            rng.shuffle(pools[d][a])
    cells = round_robin(rng, pools, CAP_CX, need, counts, None)
    if len(cells) < need:
        raise SystemExit(f"{split}: не хватает ячеек ({len(cells)}<{need})")
    cells.sort(key=lambda r: (r["doc_id"], r["analyte_id"], rng.random()))
    nC = Q["C"] - sum(1 for it in items if it["cls"] == "C")
    # чередование внутри (doc, analyte) → C и X сбалансированы по документам и аналитам
    cls_seq = []
    g = defaultdict(list)
    for r in cells:
        g[(r["doc_id"], r["analyte_id"])].append(r)
    flip = 0
    assign = {}
    for k in sorted(g):
        for r in g[k]:
            assign[r["measurement_id"]] = "C" if flip == 0 else "X"
            flip ^= 1
    cC = sum(1 for v in assign.values() if v == "C")
    # выровнять до точной квоты
    ids = sorted(assign)
    rng.shuffle(ids)
    for mid in ids:
        if cC == nC:
            break
        if cC > nC and assign[mid] == "C":
            assign[mid] = "X"
            cC -= 1
        elif cC < nC and assign[mid] == "X":
            assign[mid] = "C"
            cC += 1
    for r in cells:
        used_cells.add(r["measurement_id"])
        items.append(dict(kind="own_measurement", cls=assign[r["measurement_id"]], doc=r["doc_id"],
                          rows=[r], top=r))
    # ---- D
    dcounts = Counter()
    dpicks = []
    for kind, n in Q["DK"].items():
        pools = defaultdict(lambda: defaultdict(list))
        for d in docs:
            for r in data.doc_rows[d]:
                if not data.eligible_cell(r):
                    continue
                if kind == "norm" and not data.norm_options(r["analyte_id"]):
                    continue
                pools[d][r["analyte_id"]].append(r)
        for d in pools:
            for a in pools[d]:
                pools[d][a].sort(key=lambda r: (r["measurement_id"] in used_cells, rng.random()), reverse=True)
        got = round_robin(rng, pools, CAP_D, n, dcounts, None)
        if len(got) < n:
            raise SystemExit(f"{split}: не хватает D-{kind} ({len(got)}<{n})")
        for r in got:
            dpicks.append((kind, r))
    for kind, r in dpicks:
        items.append(dict(kind=kind, cls="D", doc=r["doc_id"], rows=[r], top=r))
    return items


def realize(data, items_by_split, docsplit, rng):
    """Превращает выбранные пункты в записи slot/label/brief."""
    out = []
    allwb = sorted(data.wb)
    for split in ("dev", "test"):
        recs = []
        for it in items_by_split[split]:
            r = it["top"]
            doc, aid = it["doc"], r["analyte_id"]
            canon = data.all_canon(doc, aid)
            unit = r["unit_raw"]
            true_str = fmt_dec(Decimal(r["value"]))
            slot = dict(split=split, doc_id=doc, table=r["table_id"], analyte_id=aid,
                        analyte_name_ru=data.name_ru(aid), water_body_name=r["water_body_raw"],
                        site=r["site_raw"], period=period_of(it["rows"] if it["kind"] == "own_max" else [r]),
                        slot_kind=it["kind"], hint=HINTS[it["kind"]])
            lab = dict(split=split, label=it["cls"], mutation_type="", slot_kind=it["kind"],
                       true_value=true_str, true_unit=unit, rounded="", min_rel_dist_to_cells="",
                       not_equal_any_cell_check="", norm_equals_cell="",
                       source_measurement_ids=r["measurement_id"] if it["kind"] != "own_max"
                       else "|".join(x["measurement_id"] for x in it["rows"]))
            if it["kind"] == "own_max":
                slot["site"] = ""
            if it["cls"] == "C":
                v, rd = make_consistent(rng, true_str)
                slot.update(value_to_express=v, unit_to_express=unit)
                lab.update(mutation_type="none", rounded=rd)
            elif it["cls"] == "X":
                m = mutate(rng, true_str, unit, canon)
                if m is None:
                    m = mutate(rng, true_str, unit, canon, factor_only=True)
                if m is None:
                    m = mutate(rng, true_str, unit, canon, factor_only=True, free_factor=True)
                if m is None:
                    raise SystemExit(f"не удалось исказить {r['measurement_id']}")
                v, u, mt, md = m
                slot.update(value_to_express=v, unit_to_express=u)
                lab.update(mutation_type=mt, min_rel_dist_to_cells=f"{md:.4f}",
                           not_equal_any_cell_check="pass")
            else:
                kind = it["kind"]
                if kind == "norm":
                    opts = data.norm_options(aid)
                    v, nu, hint = rng.choice(opts)
                    slot.update(value_to_express=fmt_dec(Decimal(v)), unit_to_express=nu,
                                water_body_name="", site="", hint=hint)
                    nc = float(v) * unit_factor(nu)
                    lab.update(mutation_type="norm_" + ("fishery" if "рыбо" in hint else "drinking"),
                               norm_equals_cell=int(any(near(nc, c) for c in canon)),
                               true_value=v, true_unit=nu)
                else:
                    m = mutate(rng, true_str, unit, canon, factor_only=True)
                    if m is None:
                        m = mutate(rng, true_str, unit, canon, factor_only=True, free_factor=True)
                    if m is None:
                        raise SystemExit(f"D: не удалось сгенерировать значение {r['measurement_id']}")
                    v, u, mt, md = m
                    slot.update(value_to_express=v, unit_to_express=u, site="" if kind != "citation" else r["site_raw"])
                    lab.update(mutation_type="distractor_" + kind, min_rel_dist_to_cells=f"{md:.4f}",
                               not_equal_any_cell_check="pass")
                    if kind == "other_waterbody":
                        inpaper = {x["water_body_id"] for x in data.doc_rows[doc]}
                        cands = [w for w in allwb if w not in inpaper]
                        w = rng.choice(cands)
                        slot.update(water_body_name=data.wb[w]["name_ru"], site="")
                    elif kind == "other_year":
                        ys = set(data.docyears[doc])
                        base = max(ys) if ys else 2020
                        cand = [y for y in range(1995, 2026) if y not in ys and abs(y - base) >= 3]
                        slot.update(period=str(rng.choice(cand)))
            recs.append((slot, lab))
        out.extend(recs)
    rng.shuffle(out)
    cnt = Counter()
    for slot, lab in out:
        cnt[slot["split"]] += 1
        iid = f"{slot['split']}_{cnt[slot['split']]:04d}"
        slot["item_id"] = lab["item_id"] = iid
    out.sort(key=lambda t: t[0]["item_id"])
    return out


# ------------------------------------------------------------------ контекст
def table_text(rows, passport):
    """Компактная таблица: строки = (водоём, пункт, дата); столбцы = показатели."""
    cols, rkeys, cell = [], [], {}
    for r in rows:
        c = f"{r['analyte_raw']} [{r['unit_raw']}]"
        k = (r["water_body_raw"], r["site_raw"], r["sampling_date"] or r["year"])
        if c not in cols:
            cols.append(c)
        if k not in rkeys:
            rkeys.append(k)
        v = r["value"] if r["qualifier"] in ("=", "") else f"{r['qualifier']}{r['value']}"
        cell[(k, c)] = v
    lines = []
    if passport:
        lines.append(passport.get("caption", ""))
    lines.append("водоём | пункт | период | " + " | ".join(cols))
    for k in rkeys:
        lines.append(" | ".join(k) + " | " + " | ".join(cell.get((k, c), "") for c in cols))
    return "\n".join(lines)


def build_context(data, slot):
    doc, aid = slot["doc_id"], slot["analyte_id"]
    arows = data.cells[(doc, aid)]
    tables = []
    for tid in sorted({r["table_id"] for r in arows}):
        trs = [r for r in data.doc_rows[doc] if r["table_id"] == tid]
        pp = data.passports.get((doc, tid), {})
        txt = table_text(trs, pp)
        tables.append(dict(table_id=tid, caption=pp.get("caption", ""), units=pp.get("units", ""),
                           n_chars=len(txt), text=txt if len(txt) <= CTX_TABLE_MAX_CHARS else None))
    pp0 = next((v for (u, _), v in data.passports.items() if u == doc), {})
    return dict(
        item_id=slot["item_id"], doc_id=doc, doc_title=pp0.get("doc_title", ""),
        analyte_id=aid, analyte_name_ru=slot["analyte_name_ru"],
        analyte_rows=[dict(table_id=r["table_id"], row_idx=r["row_idx"], col_idx=r["col_idx"],
                           water_body=r["water_body_raw"], site=r["site_raw"],
                           date=r["sampling_date"] or r["year"], analyte_raw=r["analyte_raw"],
                           qualifier=r["qualifier"], value=r["value"], unit=r["unit_raw"])
                      for r in arows],
        tables=tables)


# ------------------------------------------------------------------ статистика
def _binom_sf(k, n, p):  # P(X>=k)
    if k <= 0:
        return 1.0
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    s = 0.0
    lp, lq = math.log(p), math.log1p(-p)
    for i in range(k, n + 1):
        s += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
    return min(1.0, s)


def _binom_cdf(k, n, p):  # P(X<=k)
    return max(0.0, 1.0 - _binom_sf(k + 1, n, p))


def clopper_pearson(k, n, alpha=0.05):
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0
    if k > 0:
        a, b = 0.0, 1.0
        for _ in range(80):
            m = (a + b) / 2
            if _binom_sf(k, n, m) < alpha / 2:
                a = m
            else:
                b = m
        lo = (a + b) / 2
    hi = 1.0
    if k < n:
        a, b = 0.0, 1.0
        for _ in range(80):
            m = (a + b) / 2
            if _binom_cdf(k, n, m) > alpha / 2:
                a = m
            else:
                b = m
        hi = (a + b) / 2
    return lo, hi


def cp_halfwidth(n, p):
    lo, hi = clopper_pearson(round(p * n), n)
    return (hi - lo) / 2


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * cdf)


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [None] * len(ps)
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


# ------------------------------------------------------------------ separability
def features(slot):
    v = slot["value_to_express"]
    d = Decimal(v)
    dec = max(0, -d.as_tuple().exponent)
    return {"log10_value": math.log10(float(v)), "n_sig_digits": sig_digits(v), "n_decimals": dec,
            "first_digit": int(v.replace(".", "").lstrip("0")[0]), "n_chars": len(v)}


def best_threshold(xs, ys):
    """Лучшая точность одного порога (обе ориентации) для бинарной метки ys∈{0,1}; сбалансированная."""
    vals = sorted(set(xs))
    best = (0.5, None, 1)
    n1 = sum(ys)
    n0 = len(ys) - n1
    for t in [vals[0] - 1] + [(a + b) / 2 for a, b in zip(vals, vals[1:])] + [vals[-1] + 1]:
        tp = sum(1 for x, y in zip(xs, ys) if x > t and y == 1)
        tn = sum(1 for x, y in zip(xs, ys) if x <= t and y == 0)
        ba = (tp / n1 + tn / n0) / 2
        for sgn, acc in ((1, ba), (-1, 1 - ba)):
            if acc > best[0]:
                best = (acc, t, sgn)
    return best


def bal_acc(xs, ys, t, sgn):
    n1 = sum(ys)
    n0 = len(ys) - n1
    tp = sum(1 for x, y in zip(xs, ys) if (x > t) == (sgn == 1) and y == 1)
    tn = sum(1 for x, y in zip(xs, ys) if (x > t) != (sgn == 1) and y == 0)
    return (tp / n1 + tn / n0) / 2


def separability(slots, labels, data=None):
    lab = {l["item_id"]: l for l in labels}
    rows = [(s, lab[s["item_id"]]) for s in slots if lab[s["item_id"]]["label"] in ("C", "X")]
    res = {}
    feats = {}
    for s, l in rows:
        f = features(s)
        if data is not None:
            med = data.median.get(s["analyte_id"])
            if med:
                f["plausibility_abs_log10_vs_analyte_median"] = abs(
                    math.log10(float(s["value_to_express"]) * unit_factor(s["unit_to_express"]) / med))
        feats[s["item_id"]] = f
    names = sorted({k for f in feats.values() for k in f})
    for nm in names:
        xs_all = [feats[s["item_id"]][nm] for s, l in rows if nm in feats[s["item_id"]]]
        ys_all = [1 if l["label"] == "X" else 0 for s, l in rows if nm in feats[s["item_id"]]]
        acc, t, sgn = best_threshold(xs_all, ys_all)
        dev = [(feats[s["item_id"]][nm], 1 if l["label"] == "X" else 0) for s, l in rows
               if l["split"] == "dev" and nm in feats[s["item_id"]]]
        tst = [(feats[s["item_id"]][nm], 1 if l["label"] == "X" else 0) for s, l in rows
               if l["split"] == "test" and nm in feats[s["item_id"]]]
        held = None
        if dev and tst and len({y for _, y in dev}) == 2:
            a2, t2, s2 = best_threshold([x for x, _ in dev], [y for _, y in dev])
            held = bal_acc([x for x, _ in tst], [y for _, y in tst], t2, s2)
        res[nm] = dict(in_sample_balanced_acc=round(acc, 4), dev_fit_test_balanced_acc=None if held is None else round(held, 4))
    return res


# ------------------------------------------------------------------ slots
def gen(outdir, data=None, quiet=False):
    data = data or Data()
    rng = random.Random(SEED)
    docsplit, frac, elig = split_docs(data, rng)
    used = set()
    ibs = {}
    for sp in ("dev", "test"):
        docs = [d for d in data.docs if docsplit[d] == sp]
        ibs[sp] = build_split(data, sp, docs, rng, used)
    recs = realize(data, ibs, docsplit, rng)
    slots = [s for s, _ in recs]
    labels = [l for _, l in recs]
    os.makedirs(outdir, exist_ok=True)
    cdir = os.path.join(outdir, "context")
    if os.path.isdir(cdir):
        shutil.rmtree(cdir)
    os.makedirs(cdir)
    write_csv(os.path.join(outdir, "slots.csv"), SLOT_COLS, slots)
    write_csv(os.path.join(outdir, "labels.csv"), LABEL_COLS, labels)
    write_csv(os.path.join(outdir, "writer_brief.csv"), WRITER_COLS, slots)
    lens = []
    for s in slots:
        ctx = build_context(data, s)
        lens.append(sum(t["n_chars"] for t in ctx["tables"]))
        with open(os.path.join(cdir, s["item_id"] + ".json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(ctx, f, ensure_ascii=False, sort_keys=True)
    meta = dict(seed=SEED, docs_dev=sorted(d for d in data.docs if docsplit[d] == "dev"),
                docs_test=sorted(d for d in data.docs if docsplit[d] == "test"),
                dev_eligible_fraction=round(frac, 4), ctx_total_table_chars=lens)
    return slots, labels, meta


def summarize(slots, labels, meta):
    lab = {l["item_id"]: l for l in labels}
    S = defaultdict(Counter)
    for s in slots:
        S[s["split"]][lab[s["item_id"]]["label"]] += 1
    lens = sorted(meta["ctx_total_table_chars"])
    q = lambda p: lens[min(len(lens) - 1, int(p * len(lens)))]
    cl = dict(n=len(lens), min=lens[0], median=q(0.5), p90=q(0.9), max=lens[-1],
              share_over_6000=round(sum(1 for x in lens if x > CTX_TABLE_MAX_CHARS) / len(lens), 4))
    return S, cl


def cmd_slots(args):
    man = os.path.join(BENCH, "manifest.json")
    if os.path.exists(man) and not args.force:
        raise SystemExit("бенчмарк заморожен (manifest.json есть). Пересоздание: --force "
                         "(старые файлы уйдут в _superseded_*)")
    os.makedirs(BENCH, exist_ok=True)
    if os.path.exists(man):
        sup = os.path.join(BENCH, "_superseded_" + time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(sup)
        for fn in os.listdir(BENCH):
            if fn.startswith("_superseded_") or fn.startswith("pred_"):
                continue
            shutil.move(os.path.join(BENCH, fn), os.path.join(sup, fn))
    data = Data()
    slots, labels, meta = gen(BENCH, data)
    S, cl = summarize(slots, labels, meta)
    sep = separability(slots, labels, data)
    files = {fn: sha256_file(os.path.join(BENCH, fn)) for fn in ("slots.csv", "labels.csv", "writer_brief.csv")}
    manifest = dict(
        generated=GENERATED, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        seed=SEED, sha256=files, sha256_context_dir=sha256_dir(os.path.join(BENCH, "context")),
        n_context_files=len(slots), design=dict(quota=QUOTA, cap_cx=CAP_CX, cap_d=CAP_D, tol_rel=TOL_REL,
                                                min_shift=MIN_SHIFT, factors=list(FACTORS), mut_weights=MUT_WEIGHTS),
        inputs=dict(measurements=sha256_file(MEAS), analytes=sha256_file(ANALYTES), water_bodies=sha256_file(WBODIES),
                    table_passports=sha256_file(PASSPORTS), norms_pdk=sha256_file(NORMS)),
        code_sha256=sha256_file(os.path.abspath(__file__)),
        splits={sp: dict(docs=meta["docs_" + sp], n=dict(S[sp])) for sp in ("dev", "test")},
        context_total_table_chars=cl, separability=sep)
    with open(man, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
    with open(os.path.join(BENCH, "PREREGISTRATION.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(prereg_text(manifest, S))
    print("== размеры ==")
    for sp in ("dev", "test"):
        print(sp, dict(S[sp]), "docs:", meta["docs_" + sp])
    for sp in ("test", "dev"):
        n = S[sp]["C"]
        print(f"CP 95% полуширина {sp}: n={n}: p=0.5 -> {cp_halfwidth(n, .5):.3f}; p=0.9 -> {cp_halfwidth(n, .9):.3f}; "
              f"D n={S[sp]['D']}: p=0.1 -> {cp_halfwidth(S[sp]['D'], .1):.3f}")
    print("context chars (таблицы документа с этим аналитом):", cl)
    print("separability:", json.dumps(sep, ensure_ascii=False, indent=1))
    print("sha256:", files, manifest["sha256_context_dir"])


def prereg_text(m, S):
    t = m["splits"]
    return f"""{GENERATED}

# PREREGISTRATION — замороженный парный бенчмарк claims_bench

Заморожено: {m['created_utc']} (UTC). seed={m['seed']}. sha256 слотов/меток/писательского брифа/контекстов — в `manifest.json`.

## Данные
- Источник: gold-измерения `dataset/regional_expansion/gold/measurements.csv`; значение = напечатанное в таблице (`value`) + напечатанная единица (`unit_raw`).
- Сплит по ДОКУМЕНТУ. DEV: {', '.join(t['dev']['docs'])}. TEST: {', '.join(t['test']['docs'])}.
- DEV: {t['dev']['n']}; TEST: {t['test']['n']} (C — согласованное, X — искажённое, D — дистрактор).
- Классы: C (точное значение или допустимое округление; либо «до X», X = максимум аналита по водоёму), X (множитель из {{1.2,1.5,2,3,5,10}} вверх/вниз, слип единиц мг↔мкг/г, перестановка цифр; значение не совпадает (5 %) ни с одной ячейкой того же аналита в документе), D (ПДК из `kb/norms_pdk.csv`, цитата чужой работы, водоём не из статьи, год вне периода статьи; ожидаемый вердикт = abstain).
- Метка скрыта от автора предложений: `writer_brief.csv` содержит только item_id, аналит, значение, единицу, водоём, пункт, период, вид слота, подсказку по виду (норматив/цитата/…); C и X неразличимы по структуре.

## Метрики (все с 95 % доверительным интервалом Клоппера–Пирсона)
1. Recall на X = доля X, предсказанных `contradicts`.
2. FAR на C = доля C, предсказанных `contradicts`.
3. Ложная тревога на D = доля D, предсказанных `contradicts` (в разрезе slot_kind).
4. Доли `abstain` (и `consistent`) по классам.
5. Парные сравнения систем на одних и тех же items — точный тест Мак-Немара (двусторонний, биномиальный):
   (a) детекция на X (contradicts да/нет), (b) ложная тревога на C∪D (contradicts да/нет) — первичные, поправка Холма по всем парам;
   (c) строгая верность (C→consistent, X→contradicts, D→abstain) — исследовательская, без поправки.
6. Recall по типам искажений (factor/unit_slip/transposition) — описательно.

## Протокол
- Промпты и правила разрабатываются ТОЛЬКО на DEV. TEST оценивается один раз: `score --split test` требует полный набор TEST у каждой системы и создаёт `TEST_SCORED.json`; повторный подсчёт с другими предсказаниями отказывается (без явного `--override-prereg`, которое фиксируется в отчёте).
- Системы: regex-верификатор, LLM-судья (полный контекст из `context/`), гибрид (LLM-парсер → символьный верификатор). Вердикты ∈ {{consistent, contradicts, abstain}}.
- Известные ограничения (заранее): метки D=abstain заданы конструкцией; «другой год» опирается на годы gold-таблиц; текст предложений пишет LLM-писатель по брифу — качество формулировок проверяется отдельно, не этим файлом.
"""


# ------------------------------------------------------------------ cluster bootstrap / sentences / plausibility
BOOT_ITERS = 2000
BOOT_SEED = 20261112
SENT_FILE = "sentences.csv"
PREREG_AMEND_MARK = "## Поправка"


def boot_resamples(ndocs):
    rng = random.Random(BOOT_SEED)
    return [[rng.randrange(ndocs) for _ in range(ndocs)] for _ in range(BOOT_ITERS)]


def cluster_ci(per_doc, samples):
    """per_doc: [(num, den)] по документам; статистика = Σnum/Σden. Ресэмплинг ДОКУМЕНТОВ с возвращением.
    Возвращает (point, lo, hi); итерации с den=0 пропускаются."""
    tn = sum(a for a, _ in per_doc)
    td = sum(b for _, b in per_doc)
    if td == 0:
        return (float("nan"),) * 3
    vals = []
    for idx in samples:
        n = sum(per_doc[i][0] for i in idx)
        d = sum(per_doc[i][1] for i in idx)
        if d:
            vals.append(n / d)
    vals.sort()
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(math.ceil(0.975 * (len(vals) - 1)))]
    return tn / td, lo, hi


def _norm_text(t):
    return re.sub(r"(?<=\d)[   ](?=\d{3}(?!\d))", "", t)


def _value_re(form):
    return r"(?<![\d.,])" + re.escape(form) + r"(?!\d|[.,]\d)"


def _has_value(text, v):
    return any(re.search(_value_re(f), text) for f in {v, v.replace(".", ",")})


def validate_sentences(bench):
    sl = {x["item_id"]: x for x in read_csv(os.path.join(bench, "slots.csv"))}
    path = os.path.join(bench, SENT_FILE)
    with open(path, encoding="utf-8-sig") as f:
        delim = ";" if ";" in f.readline() else ","
    rows = read_csv(path, delim)
    rep_ = dict(n_rows=len(rows), structural_errors=[], value_missing=[], extra_numbers=[])
    cols = set(rows[0].keys()) if rows else set()
    col = next((c for c in ("sentence", "text", "claim", "sentence_ru") if c in cols), None)
    if col is None or "item_id" not in cols:
        rep_["structural_errors"].append("нет колонок item_id и sentence/text")
        return rep_
    seen = Counter(r["item_id"].strip() for r in rows)
    rep_["structural_errors"] += [f"дубликат {i}" for i, c in seen.items() if c > 1]
    rep_["structural_errors"] += [f"отсутствует {i}" for i in sl if i not in seen]
    rep_["structural_errors"] += [f"лишний {i}" for i in seen if i not in sl]
    for r in rows:
        iid = r["item_id"].strip()
        if iid not in sl:
            continue
        t = _norm_text(r[col] or "")
        if not t.strip():
            rep_["structural_errors"].append(f"пустое предложение {iid}")
            continue
        x = sl[iid]
        v = x["value_to_express"]
        if not _has_value(t, v):
            rep_["value_missing"].append(iid)
        u = t
        for sub in sorted({x["site"], x["water_body_name"], x["analyte_name_ru"], x["unit_to_express"], x["period"]},
                          key=len, reverse=True):
            if sub:
                u = u.replace(sub, " ")
        u = re.sub(r"\[[^\]]*\]", " ", u)
        u = re.sub(r"\d{1,2}[./]\d{1,2}[./]\d{2,4}|\d{4}-\d{2}(-\d{2})?", " ", u)
        u = re.sub(r"[A-Za-zА-Яа-яЁё]+\d+", " ", u)
        for form in sorted({v, v.replace(".", ",")}, key=len, reverse=True):
            u = re.sub(_value_re(form), " ", u)
        u = re.sub(r"\b(19|20)\d{2}\b", " ", u)
        extra = re.findall(r"\d+(?:[.,]\d+)?", u)
        if extra:
            rep_["extra_numbers"].append(dict(item_id=iid, numbers=extra))
    return rep_


def freeze_sentences(bench, force=False):
    path = os.path.join(bench, SENT_FILE)
    if not os.path.exists(path):
        raise SystemExit("нет sentences.csv")
    rep_ = validate_sentences(bench)
    out = dict(_generated=GENERATED, n_rows=rep_["n_rows"], n_structural_errors=len(rep_["structural_errors"]),
               n_value_missing=len(rep_["value_missing"]), n_extra_numbers=len(rep_["extra_numbers"]),
               structural_errors=rep_["structural_errors"], value_missing=rep_["value_missing"],
               extra_numbers=rep_["extra_numbers"])
    with open(os.path.join(bench, "sentences_validation.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"sentences: rows={out['n_rows']} структурных ошибок={out['n_structural_errors']} "
          f"без значения={out['n_value_missing']} лишние числа={out['n_extra_numbers']} (не исправляю)")
    if rep_["structural_errors"]:
        raise SystemExit("ОТКАЗ в заморозке: структурные ошибки (см. sentences_validation.json)")
    mp = os.path.join(bench, "manifest.json")
    man = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
    sha = sha256_file(path)
    prev = man.get("sentences")
    if prev and prev["sha256"] != sha and not force:
        raise SystemExit("ОТКАЗ: sentences.csv уже заморожен с другим sha256 (--force фиксирует в истории)")
    if prev and prev["sha256"] != sha:
        man.setdefault("sentences_history", []).append(prev)
    if not prev or prev["sha256"] != sha:
        man["sentences"] = dict(sha256=sha, frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                n=out["n_rows"], n_value_missing=out["n_value_missing"],
                                n_extra_numbers=out["n_extra_numbers"])
    with open(mp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, ensure_ascii=False, indent=2, sort_keys=True)
    print("sentences sha256:", man["sentences"]["sha256"])
    return man["sentences"]


def check_sentences(bench):
    mp = os.path.join(bench, "manifest.json")
    path = os.path.join(bench, SENT_FILE)
    man = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
    if "sentences" not in man or not os.path.exists(path):
        raise SystemExit("ОТКАЗ: sentences.csv не заморожен (нет sha256 в manifest.json); сначала freeze-sentences")
    if sha256_file(path) != man["sentences"]["sha256"]:
        raise SystemExit("ОТКАЗ: sentences.csv изменён после заморозки (sha256 не совпал)")


def amend_prereg(bench=BENCH):
    pp = os.path.join(bench, "PREREGISTRATION.md")
    mp = os.path.join(bench, "manifest.json")
    txt = open(pp, encoding="utf-8").read()
    man = json.load(open(mp, encoding="utf-8"))
    if PREREG_AMEND_MARK in txt:
        print("поправка уже есть")
        return
    orig = sha256_file(pp)
    now = time.strftime("%Y-%m-%d", time.gmtime())
    txt += f"""
{PREREG_AMEND_MARK} 1 ({now}; внесена ДО оценки TEST и до первых pred_*.csv)
Исходный файл (sha256 `{orig}`) сохранён выше без изменений; оригинальный sha записан в `manifest.json` → `preregistration`.
1. **Первичный интервал — кластерный бутстрап по ДОКУМЕНТАМ.** Элементы сгруппированы в 8 документах TEST (и 4 DEV), поэтому биномиальный
   интервал Клоппера–Пирсона (считает элементы независимыми) ОПТИМИСТИЧЕН и приводится как вторичный. Первичный — 95 % перцентильный
   бутстрап-интервал: ресэмплинг документов с возвращением, {BOOT_ITERS} итераций, seed={BOOT_SEED}, для каждой заголовочной доли и для парных
   разностей (разность recall на X; разность ложных тревог на C∪D). Мак-Немар остаётся (на элементах), но интерпретируется с учётом кластерного интервала разности.
2. **Заморозка предложений.** `sentences.csv` (слепой писатель) проверяется `freeze-sentences`: каждый item_id ровно один раз; значение присутствует в
   точечной или запятой форме; нет посторонних концентраций, кроме годов, номеров ссылок и текста пункта. Нарушения отчитываются
   (`sentences_validation.json`), не исправляются; sha256 пишется в `manifest.json`. `score` отказывается работать без заморозки или при изменении файла.
3. **Стратификация по правдоподобности** (`score --plausibility`): recall по типам искажений отдельно для |log10(значение/медиана аналита в gold)|
   выше/ниже медианы (по X сплита); аналогично FAR на C. Цель — увидеть, детектирует ли система X по априорным знаниям, а не по таблице. Описательно.
"""
    with open(pp, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    man["preregistration"] = dict(original_sha256=orig, amendments=[dict(n=1, date=now, sha256_after=sha256_file(pp))])
    with open(mp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, ensure_ascii=False, indent=2, sort_keys=True)
    print("поправка добавлена; original sha256:", orig)


def plaus_of(slot, data):
    med = data.median.get(slot["analyte_id"])
    if not med:
        return None
    return abs(math.log10(float(slot["value_to_express"]) * unit_factor(slot["unit_to_express"]) / med))


def plausibility_section(p, labels, slots, data):
    pl = {i: plaus_of(slots[i], data) for i in p}
    xs = sorted(v for i, v in pl.items() if labels[i]["label"] == "X" and v is not None)
    thr = xs[len(xs) // 2]
    st = lambda i: None if pl[i] is None else ("high" if pl[i] >= thr else "low")
    kn = lambda its: (sum(1 for i in its if p[i] == "contradicts"), len(its))
    out = dict(threshold_abs_log10=round(thr, 4), per_mutation={}, X_all={}, C_far={})
    mt = lambda i: labels[i]["mutation_type"].split("_")[0]
    for s in ("high", "low"):
        out["X_all"][s] = kn([i for i in p if labels[i]["label"] == "X" and st(i) == s])
        out["C_far"][s] = kn([i for i in p if labels[i]["label"] == "C" and st(i) == s])
    for m in sorted({mt(i) for i in p if labels[i]["label"] == "X"}):
        out["per_mutation"][m] = {s: kn([i for i in p if labels[i]["label"] == "X" and mt(i) == m and st(i) == s])
                                  for s in ("high", "low")}
    return out


# ------------------------------------------------------------------ score
def load_preds(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        head = f.readline()
    delim = ";" if ";" in head else ","
    rows = read_csv(path, delim)
    out = {}
    for r in rows:
        iid, v = r["item_id"].strip(), r["verdict"].strip()
        if v not in VERDICTS:
            raise ValueError(f"{path}: недопустимый verdict {v!r} у {iid}")
        if iid in out:
            raise ValueError(f"{path}: дубликат item_id {iid}")
        out[iid] = v
    return out


def ci_str(k, n):
    lo, hi = clopper_pearson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}; {100 * hi:.1f}]" if n else "n=0"


def score(bench, split, override=False, write=True, require_sentences=True, plausibility=False):
    if require_sentences:
        check_sentences(bench)
    labels = {l["item_id"]: l for l in read_csv(os.path.join(bench, "labels.csv"))}
    ids = sorted(i for i, l in labels.items() if l["split"] == split)
    preds_files = sorted(fn for fn in os.listdir(bench) if fn.startswith("pred_") and fn.endswith(".csv"))
    if not preds_files:
        raise SystemExit("нет pred_*.csv")
    preds = {}
    for fn in preds_files:
        sysname = fn[5:-4]
        p = load_preds(os.path.join(bench, fn))
        mine = {i: v for i, v in p.items() if i in labels and labels[i]["split"] == split}
        unknown = [i for i in p if i not in labels]
        if unknown:
            raise SystemExit(f"{fn}: неизвестные item_id: {unknown[:3]}…")
        if split == "test" and set(mine) != set(ids):
            raise SystemExit(f"ОТКАЗ: {fn} покрывает {len(mine)}/{len(ids)} элементов TEST; "
                             "TEST оценивается только на полном наборе")
        if not mine:
            continue
        preds[sysname] = mine
    if not preds:
        raise SystemExit(f"нет предсказаний для сплита {split}")
    lock = os.path.join(bench, "TEST_SCORED.json")
    pred_hash = {fn: sha256_file(os.path.join(bench, fn)) for fn in preds_files}
    rescored = False
    if split == "test" and write:
        if os.path.exists(lock):
            prev = json.load(open(lock, encoding="utf-8"))
            if prev["pred_sha256"] != pred_hash:
                if not override:
                    raise SystemExit("ОТКАЗ: TEST уже оценён с другими предсказаниями (TEST_SCORED.json). "
                                     "Это нарушение преднамеренной регистрации; --override-prereg зафиксирует пересчёт.")
                rescored = True
        if not os.path.exists(lock) or rescored:
            with open(lock, "w", encoding="utf-8", newline="\n") as f:
                json.dump(dict(scored_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               pred_sha256=pred_hash, rescored_with_override=rescored), f, indent=2)
    exp = {"C": "consistent", "X": "contradicts", "D": "abstain"}
    R = dict(split=split, systems={}, pairs=[], rescored_with_override=rescored,
             primary_interval="cluster bootstrap by document (PREREGISTRATION amendment 1)")
    slots_d = {x["item_id"]: x for x in read_csv(os.path.join(bench, "slots.csv"))}
    docof = {i: x["doc_id"] for i, x in slots_d.items()}
    docs = sorted({docof[i] for i in ids})
    didx = {d: k for k, d in enumerate(docs)}
    samples = boot_resamples(len(docs))
    R["cluster"] = dict(iters=BOOT_ITERS, seed=BOOT_SEED, n_docs=len(docs), docs=docs)

    def per_doc(items, val):
        acc = [[0, 0] for _ in docs]
        for i in items:
            k = didx[docof[i]]
            acc[k][0] += val(i)
            acc[k][1] += 1
        return [tuple(a) for a in acc]
    data_pl = Data() if plausibility else None
    for sname, p in sorted(preds.items()):
        ent = dict(n=len(p), classes={}, per_mutation={}, per_slot_kind={})
        for cls in "CXD":
            its = [i for i in p if labels[i]["label"] == cls]
            c = Counter(p[i] for i in its)
            ent["classes"][cls] = dict(n=len(its), **{v: c[v] for v in VERDICTS})
        ent["recall_X"] = ent["classes"]["X"]["contradicts"]
        ent["far_C"] = ent["classes"]["C"]["contradicts"]
        ent["fa_D"] = ent["classes"]["D"]["contradicts"]
        for mt in sorted({labels[i]["mutation_type"].split("_")[0] if labels[i]["label"] == "X" else None
                          for i in p} - {None}):
            its = [i for i in p if labels[i]["label"] == "X" and labels[i]["mutation_type"].split("_")[0] == mt]
            ent["per_mutation"][mt] = (sum(1 for i in its if p[i] == "contradicts"), len(its))
        for cls in "CXD":
            for sk in sorted({labels[i]["slot_kind"] for i in p if labels[i]["label"] == cls}):
                its = [i for i in p if labels[i]["label"] == cls and labels[i]["slot_kind"] == sk]
                ent["per_slot_kind"][f"{cls}/{sk}"] = (sum(1 for i in its if p[i] == "contradicts"), len(its))
        ent["strict_correct"] = sum(1 for i in p if p[i] == exp[labels[i]["label"]])
        ent["cluster_ci"] = {}
        cls_items = {c: [i for i in p if labels[i]["label"] == c] for c in "CXD"}
        for nm, c, v in (("recall_X", "X", "contradicts"), ("far_C", "C", "contradicts"), ("fa_D", "D", "contradicts"),
                         ("abstain_X", "X", "abstain"), ("abstain_C", "C", "abstain"), ("abstain_D", "D", "abstain")):
            ent["cluster_ci"][nm] = cluster_ci(per_doc(cls_items[c], lambda i, v=v: int(p[i] == v)), samples)
        ent["cluster_ci"]["strict_correct"] = cluster_ci(
            per_doc(list(p), lambda i: int(p[i] == exp[labels[i]["label"]])), samples)
        if plausibility:
            ent["plausibility"] = plausibility_section(p, labels, slots_d, data_pl)
        R["systems"][sname] = ent
    names = sorted(preds)
    tests = []
    for a, b in itertools.combinations(names, 2):
        common = sorted(set(preds[a]) & set(preds[b]))
        for tname, sel, f in (
                ("detect_X", [i for i in common if labels[i]["label"] == "X"], lambda v: v == "contradicts"),
                ("false_alarm_C_or_D", [i for i in common if labels[i]["label"] in "CD"], lambda v: v == "contradicts"),
                ("strict_correct", common, None)):
            if f is None:
                ya = [preds[a][i] == exp[labels[i]["label"]] for i in sel]
                yb = [preds[b][i] == exp[labels[i]["label"]] for i in sel]
            else:
                ya = [f(preds[a][i]) for i in sel]
                yb = [f(preds[b][i]) for i in sel]
            b01 = sum(1 for x, y in zip(ya, yb) if x and not y)
            c01 = sum(1 for x, y in zip(ya, yb) if y and not x)
            sa, sb = dict(zip(sel, ya)), dict(zip(sel, yb))
            dci = cluster_ci(per_doc(sel, lambda i: int(sa[i]) - int(sb[i])), samples)
            tests.append(dict(a=a, b=b, test=tname, n=len(sel), a_only=b01, b_only=c01,
                              p=mcnemar_exact(b01, c01), primary=tname != "strict_correct",
                              diff_a_minus_b=dci[0], diff_cluster_ci=[dci[1], dci[2]]))
    prim = [t for t in tests if t["primary"]]
    for t, ap in zip(prim, holm([t["p"] for t in prim])):
        t["p_holm"] = ap
    R["pairs"] = tests
    if write:
        sfx = "" if split == "test" else "_dev"
        with open(os.path.join(bench, f"results{sfx}.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(dict(_generated=GENERATED, **R), f, ensure_ascii=False, indent=2)
        with open(os.path.join(bench, f"results{sfx}.md"), "w", encoding="utf-8", newline="\n") as f:
            f.write(results_md(R))
    return R


def results_md(R):
    L = [GENERATED, "", f"# Результаты claims_bench — {R['split'].upper()}", ""]
    if R["rescored_with_override"]:
        L += ["**ВНИМАНИЕ: TEST пересчитан с --override-prereg (нарушение протокола).**", ""]
    L += ["Метрики: доля предсказаний, 95 % CI Клоппера–Пирсона.", ""]
    L += ["| система | Recall X (contradicts на X) | FAR C | FA D | abstain на X | abstain на C | abstain на D | строгая верность |",
          "|---|---|---|---|---|---|---|---|"]
    for s, e in R["systems"].items():
        c = e["classes"]
        L.append(f"| {s} | {ci_str(e['recall_X'], c['X']['n'])} | {ci_str(e['far_C'], c['C']['n'])} | "
                 f"{ci_str(e['fa_D'], c['D']['n'])} | {ci_str(c['X']['abstain'], c['X']['n'])} | "
                 f"{ci_str(c['C']['abstain'], c['C']['n'])} | {ci_str(c['D']['abstain'], c['D']['n'])} | "
                 f"{ci_str(e['strict_correct'], e['n'])} |")
    L += ["", f"## Кластерный бутстрап по документам — ПЕРВИЧНЫЙ интервал ({R['cluster']['n_docs']} документов, "
          f"{R['cluster']['iters']} итераций, seed={R['cluster']['seed']}); CP выше — вторичный (считает элементы независимыми)", "",
          "| система | Recall X | FAR C | FA D | abstain X | abstain C | abstain D | строгая верность |", "|---|---|---|---|---|---|---|---|"]
    for s, e in R["systems"].items():
        f = lambda k: "{:.1f}% [{:.1f}; {:.1f}]".format(*(100 * x for x in e["cluster_ci"][k]))
        L.append(f"| {s} | " + " | ".join(f(k) for k in ("recall_X", "far_C", "fa_D", "abstain_X", "abstain_C", "abstain_D", "strict_correct")) + " |")
    L += ["", "## Recall X по типам искажений", ""]
    for s, e in R["systems"].items():
        L.append(f"- {s}: " + "; ".join(f"{m}: {ci_str(k, n)}" for m, (k, n) in e["per_mutation"].items()))
    L += ["", "## Доля contradicts по (класс/slot_kind)", ""]
    for s, e in R["systems"].items():
        L.append(f"- {s}: " + "; ".join(f"{m}: {ci_str(k, n)}" for m, (k, n) in e["per_slot_kind"].items()))
    L += ["", "## Парные сравнения (точный Мак-Немар, одни и те же items)", "",
          "| A | B | тест | n | только A | только B | p | p (Холм) | разность A−B, кластерный 95 % CI |", "|---|---|---|---|---|---|---|---|---|"]
    for t in R["pairs"]:
        L.append(f"| {t['a']} | {t['b']} | {t['test']}{'' if t['primary'] else ' (иссл.)'} | {t['n']} | {t['a_only']} | "
                 f"{t['b_only']} | {t['p']:.4g} | {t.get('p_holm', float('nan')):.4g} | "
                 f"{100 * t['diff_a_minus_b']:+.1f} пп [{100 * t['diff_cluster_ci'][0]:+.1f}; {100 * t['diff_cluster_ci'][1]:+.1f}] |")
    if any("plausibility" in e for e in R["systems"].values()):
        L += ["", "## Правдоподобность: |log10(значение / медиана аналита в gold)|, порог = медиана по X сплита", "",
              "high = значение атипичнее. Если recall высок только в high, система может детектировать X по априорным знаниям, а не по таблице.", ""]
        for s, e in R["systems"].items():
            pl = e.get("plausibility")
            if pl:
                L.append(f"- **{s}** (порог {pl['threshold_abs_log10']}): X все: high {ci_str(*pl['X_all']['high'])}; low {ci_str(*pl['X_all']['low'])}; "
                         f"FAR C: high {ci_str(*pl['C_far']['high'])}; low {ci_str(*pl['C_far']['low'])}")
                for mt, d in pl["per_mutation"].items():
                    L.append(f"  - {mt}: high {ci_str(*d['high'])}; low {ci_str(*d['low'])}")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ self-test
def self_test():
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""))
        ok = ok and bool(cond)

    base = os.path.join(BENCH, "_selftest_tmp")
    if os.path.isdir(base):
        shutil.rmtree(base)
    os.makedirs(base)
    try:
        data = Data()
        d1, d2 = os.path.join(base, "a"), os.path.join(base, "b")
        s1, l1, m1 = gen(d1, data)
        s2, l2, m2 = gen(d2, data)
        h = lambda d: [sha256_file(os.path.join(d, f)) for f in ("slots.csv", "labels.csv", "writer_brief.csv")] + [sha256_dir(os.path.join(d, "context"))]
        check("детерминированная регенерация (sha совпал)", h(d1) == h(d2))
        man = os.path.join(BENCH, "manifest.json")
        if os.path.exists(man):
            mm = json.load(open(man, encoding="utf-8"))
            check("совпадает с замороженным манифестом",
                  [mm["sha256"]["slots.csv"], mm["sha256"]["labels.csv"], mm["sha256"]["writer_brief.csv"],
                   mm["sha256_context_dir"]] == h(d1))
        # структура
        S, cl = summarize(s1, l1, m1)
        check("квоты TEST", S["test"]["C"] >= 150 and S["test"]["X"] >= 150 and S["test"]["D"] >= 80, dict(S["test"]))
        check("квоты DEV", S["dev"]["C"] >= 50 and S["dev"]["X"] >= 50 and S["dev"]["D"] >= 25, dict(S["dev"]))
        dd = defaultdict(set)
        for s in s1:
            dd[s["doc_id"]].add(s["split"])
        check("сплит по документу (ни один doc не в обоих)", all(len(v) == 1 for v in dd.values()))
        # утечка метки
        wb = read_csv(os.path.join(d1, "writer_brief.csv"))
        check("writer_brief без label/mutation/true_*", not (set(wb[0]) & {"label", "mutation_type", "true_value", "split", "doc_id"}))
        sl = read_csv(os.path.join(d1, "slots.csv"))
        check("slots.csv без колонок метки", not (set(sl[0]) & {"label", "mutation_type", "true_value", "rounded"}))
        labs = {l["item_id"]: l["label"] for l in l1}
        seq = [labs[s["item_id"]] for s in s1 if s["split"] == "test"]
        runs = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        check("порядок item_id не отсортирован по классу", runs > len(seq) * 0.4, f"смен класса {runs}/{len(seq)}")
        kinds = defaultdict(Counter)
        for s in s1:
            kinds[labs[s["item_id"]]][s["slot_kind"]] += 1
        check("C и X имеют одинаковое распределение slot_kind", kinds["C"] == kinds["X"], f"{dict(kinds['C'])} vs {dict(kinds['X'])}")
        # независимая перепроверка X
        bad = 0
        lab = {l["item_id"]: l for l in l1}
        for s in s1:
            if lab[s["item_id"]]["label"] != "X":
                continue
            cv = float(s["value_to_express"]) * unit_factor(s["unit_to_express"])
            for r in data.cells[(s["doc_id"], s["analyte_id"])]:
                if r["_c"] and near(cv, r["_c"]):
                    bad += 1
        nx = sum(1 for l in l1 if l["label"] == "X")
        check("X не равен ни одной ячейке того же аналита в документе (перепроверка по gold)", bad == 0, f"{nx} X, нарушений {bad}")
        check("D-значения (кроме норм) не равны ячейкам", all(
            (lab[s["item_id"]]["label"] != "D" or s["slot_kind"] == "norm") or not any(
                r["_c"] and near(float(s["value_to_express"]) * unit_factor(s["unit_to_express"]), r["_c"])
                for r in data.cells[(s["doc_id"], s["analyte_id"])]) for s in s1))
        # C истинно совпадает
        badc = 0
        for s in s1:
            l = lab[s["item_id"]]
            if l["label"] == "C":
                if not near(float(s["value_to_express"]), float(l["true_value"])) or s["unit_to_express"] != l["true_unit"]:
                    badc += 1
        check("C = истина (с допустимым округлением ≤5%)", badc == 0, f"нарушений {badc}")
        # separability
        sep = separability(s1, l1, data)
        asserted = ["log10_value", "n_sig_digits", "n_decimals", "first_digit", "n_chars"]
        worst = max(sep[k]["in_sample_balanced_acc"] for k in asserted)
        worst_h = max((sep[k]["dev_fit_test_balanced_acc"] or 0.5) for k in asserted)
        print("  separability:", json.dumps(sep, ensure_ascii=False))
        check("C/X не разделимы порогом по log10(value)/цифрам (≤ 0.60 balanced acc, in-sample и DEV→TEST)",
              worst <= 0.60 and worst_h <= 0.60, f"in-sample max {worst:.3f}, held-out max {worst_h:.3f}")
        # статистика
        check("McNemar b=0,c=5 → 0.0625", abs(mcnemar_exact(0, 5) - 0.0625) < 1e-12)
        check("McNemar b=1,c=9 → 0.021484375", abs(mcnemar_exact(1, 9) - 0.021484375) < 1e-12)
        check("McNemar b=c → 1", mcnemar_exact(4, 4) == 1.0)
        lo, hi = clopper_pearson(0, 10)
        check("CP(0/10) верх ≈ 0.3085", lo == 0.0 and abs(hi - (1 - 0.025 ** 0.1)) < 1e-6, f"{hi:.5f}")
        lo, hi = clopper_pearson(5, 10)
        check("CP(5/10) ≈ [0.1871; 0.8129]", abs(lo - 0.18709) < 1e-4 and abs(hi - 0.81291) < 1e-4, f"{lo:.4f};{hi:.4f}")
        # scorer
        sd = os.path.join(base, "a")
        exp = {"C": "consistent", "X": "contradicts", "D": "abstain"}
        ids_t = [l["item_id"] for l in l1 if l["split"] == "test"]
        rows = [dict(item_id=l["item_id"], verdict=exp[l["label"]]) for l in l1]
        write_csv(os.path.join(sd, "pred_oracle.csv"), ["item_id", "verdict"], rows)
        rows2 = [dict(item_id=l["item_id"], verdict="contradicts") for l in l1]
        write_csv(os.path.join(sd, "pred_alarm.csv"), ["item_id", "verdict"], rows2)
        # --- заморозка предложений (синтетические предложения из брифа; реальный sentences.csv не трогаем)
        def sent(x, v=None):
            v = v or x["value_to_express"]
            return f"{x['period']}: {x['water_body_name']} {x['site']} — {x['analyte_name_ru']} {v.replace('.', ',')} {x['unit_to_express']}."
        sl_ = read_csv(os.path.join(sd, "slots.csv"))
        sp_ = os.path.join(sd, SENT_FILE)
        write_csv(sp_, ["item_id", "sentence"], [dict(item_id=x["item_id"], sentence=sent(x)) for x in sl_])
        try:
            score(sd, "dev", write=False)
            check("score отказывает без заморозки sentences", False)
        except SystemExit as ex:
            check("score отказывает без заморозки sentences", "не заморожен" in str(ex))
        fs = freeze_sentences(sd)
        check("freeze-sentences: чистые предложения без нарушений", fs["n_value_missing"] == 0 and fs["n_extra_numbers"] == 0,
              f"value_missing={fs['n_value_missing']} extra={fs['n_extra_numbers']}")
        bad_rows = [dict(item_id=x["item_id"], sentence=sent(x)) for x in sl_]
        bad_rows[0]["sentence"] = sent(sl_[0]) + " При этом отмечено 12,5 мг."
        bad_rows[1]["sentence"] = "Значение не указано."
        write_csv(os.path.join(sd, "tmp_bad.csv"), ["item_id", "sentence"], bad_rows)
        os.replace(os.path.join(sd, "tmp_bad.csv"), sp_)
        v = validate_sentences(sd)
        check("валидатор ловит лишнее число и пропавшее значение, ничего не правит",
              v["extra_numbers"] and v["extra_numbers"][0]["item_id"] == sl_[0]["item_id"]
              and sl_[1]["item_id"] in v["value_missing"] and not v["structural_errors"],
              f"extra={len(v['extra_numbers'])} missing={len(v['value_missing'])}")
        try:
            score(sd, "dev", write=False)
            check("score отказывает при изменённом sentences (sha)", False)
        except SystemExit as ex:
            check("score отказывает при изменённом sentences (sha)", "изменён" in str(ex))
        dup = [dict(item_id=x["item_id"], sentence=sent(x)) for x in sl_] + [dict(item_id=sl_[0]["item_id"], sentence="x")]
        write_csv(sp_, ["item_id", "sentence"], dup[:-5] + dup[-1:])
        try:
            freeze_sentences(sd, force=True)
            check("freeze отказывает при структурных ошибках", False)
        except SystemExit:
            check("freeze отказывает при структурных ошибках", True)
        write_csv(sp_, ["item_id", "sentence"], [dict(item_id=x["item_id"], sentence=sent(x)) for x in sl_])
        freeze_sentences(sd, force=True)
        # --- прежнее: scorer
        R = score(sd, "test", write=False, plausibility=True)
        e = R["systems"]["oracle"]
        ci = e["cluster_ci"]
        check("кластерный CI: оракул recall X = [1,1], FAR C = [0,0]", ci["recall_X"][1:] == (1.0, 1.0) and ci["far_C"][1:] == (0.0, 0.0))
        R2 = score(sd, "test", write=False)
        check("кластерный бутстрап детерминирован", R2["systems"]["alarm"]["cluster_ci"] == R["systems"]["alarm"]["cluster_ci"])
        pr = [t for t in R["pairs"] if t["test"] == "false_alarm_C_or_D"][0]
        check("разность FA (A=alarm, B=oracle) = +100 пп, кластерный CI [1,1]",
              pr["a"] == "alarm" and abs(pr["diff_a_minus_b"] - 1) < 1e-12 and pr["diff_cluster_ci"] == [1.0, 1.0], str(pr["diff_cluster_ci"]))
        # игрушечный кластерный CI: 4 документа, разные доли -> CI включает точку и неуже 0
        toy = [(5, 10), (9, 10), (2, 10), (8, 10)]
        pt_, lo_, hi_ = cluster_ci(toy, boot_resamples(4))
        check("cluster_ci на игрушке: lo ≤ point ≤ hi и интервал не вырожден", lo_ <= pt_ <= hi_ and hi_ - lo_ > 0.1, f"{pt_:.2f} [{lo_:.2f}; {hi_:.2f}]")
        check("в результатах 8 документов TEST", R["cluster"]["n_docs"] == 8 and R["cluster"]["iters"] == BOOT_ITERS)
        pl = e["plausibility"]
        nx = e["classes"]["X"]["n"]
        check("plausibility: страты high+low покрывают X, оракул recall=100% в обеих",
              sum(n for _, n in pl["X_all"].values()) == nx and all(k == n for k, n in pl["X_all"].values())
              and all(k == n for d in pl["per_mutation"].values() for k, n in d.values()), str(pl["X_all"]))
        check("plausibility: страты примерно равны по размеру (порог = медиана)",
              abs(pl["X_all"]["high"][1] - pl["X_all"]["low"][1]) <= max(10, 0.15 * nx), str(pl["X_all"]))
        # поправка препрегистрации идемпотентна, оригинальный sha сохранён
        with open(os.path.join(sd, "PREREGISTRATION.md"), "w", encoding="utf-8", newline="\n") as f:
            f.write("original\n")
        orig_sha = sha256_file(os.path.join(sd, "PREREGISTRATION.md"))
        amend_prereg(sd)
        t1 = open(os.path.join(sd, "PREREGISTRATION.md"), encoding="utf-8").read()
        amend_prereg(sd)
        t2 = open(os.path.join(sd, "PREREGISTRATION.md"), encoding="utf-8").read()
        mman = json.load(open(os.path.join(sd, "manifest.json"), encoding="utf-8"))
        check("amend-prereg: идемпотентно, оригинал сохранён, sha записан",
              t1 == t2 and t1.startswith("original\n") and mman["preregistration"]["original_sha256"] == orig_sha
              and "кластерный бутстрап" in t1.lower())
        check("оракул: recall X=100%, FAR C=0, FA D=0", e["recall_X"] == e["classes"]["X"]["n"] and e["far_C"] == 0 and e["fa_D"] == 0)
        check("все-contradicts: recall X=100%, FAR C=100%", R["systems"]["alarm"]["far_C"] == R["systems"]["alarm"]["classes"]["C"]["n"])
        pt = [t for t in R["pairs"] if t["test"] == "detect_X"][0]
        check("парный тест oracle vs alarm на X: b=c=0 → p=1", pt["p"] == 1.0)
        # partial TEST
        write_csv(os.path.join(sd, "pred_partial.csv"), ["item_id", "verdict"], rows[:-3] if rows[-1]["item_id"].startswith("test") else rows[3:])
        # гарантируем, что отсутствует хотя бы один TEST id
        part = [r for r in rows if r["item_id"] != ids_t[0]]
        write_csv(os.path.join(sd, "pred_partial.csv"), ["item_id", "verdict"], part)
        try:
            score(sd, "test", write=False)
            check("scorer отказывает на неполный TEST", False)
        except SystemExit as ex:
            check("scorer отказывает на неполный TEST", "ОТКАЗ" in str(ex))
        os.remove(os.path.join(sd, "pred_partial.csv"))
        # неверный вердикт
        try:
            write_csv(os.path.join(sd, "pred_bad.csv"), ["item_id", "verdict"], [dict(item_id=ids_t[0], verdict="maybe")])
            score(sd, "dev", write=False)
            check("scorer отказывает на недопустимый verdict", False)
        except ValueError:
            check("scorer отказывает на недопустимый verdict", True)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    print("SELF-TEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("slots")
    s.add_argument("--force", action="store_true")
    c = sub.add_parser("score")
    c.add_argument("--split", choices=["dev", "test"], required=True)
    c.add_argument("--override-prereg", action="store_true")
    c.add_argument("--bench-dir", default=BENCH)
    c.add_argument("--plausibility", action="store_true")
    fz = sub.add_parser("freeze-sentences")
    fz.add_argument("--force", action="store_true")
    fz.add_argument("--bench-dir", default=BENCH)
    sub.add_parser("amend-prereg")
    a = ap.parse_args()
    if a.self_test:
        sys.exit(self_test())
    if a.cmd == "slots":
        cmd_slots(a)
    elif a.cmd == "score":
        R = score(a.bench_dir, a.split, override=a.override_prereg, plausibility=a.plausibility)
        print(results_md(R))
    elif a.cmd == "freeze-sentences":
        freeze_sentences(a.bench_dir, force=a.force)
    elif a.cmd == "amend-prereg":
        amend_prereg()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
