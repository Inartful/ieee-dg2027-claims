# Системы для замороженного бенчмарка claims_bench: S1 regex, S2 llm_judge, S3 hybrid (LLM-парсер -> символьный верификатор).
# Вход системы: ТОЛЬКО item_id -> doc_id (slots.csv), предложение, context/<item_id>.json. Меток/slot_kind/подсказок не читает.
# Запуск: python _build/claims_bench_systems.py run --system s1|s2|s3 --split dev|test [--sentences sentences.csv]
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import claims as CL  # noqa: E402

BENCH = os.path.join(ROOT, "experiment", "claims_bench")
PROMPTS = os.path.join(BENCH, "prompts")
RUNS = os.path.join(BENCH, "runs")
URL = "http://127.0.0.1:18080/v1/chat/completions"
VMAP = {"consistent": "consistent", "contradicts": "contradicts"}


def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def prompt_text(name):
    with open(os.path.join(PROMPTS, name), encoding="utf-8") as f:
        return f.read().strip("\n")


def split_of_items():
    """item_id -> split (только по префиксу dev_/test_; метки не читаются)."""
    return None


def load_items(split, sent_file):
    sents = {r["item_id"]: r["sentence"] for r in read_csv(os.path.join(BENCH, sent_file))}
    docs = {r["item_id"]: r["doc_id"] for r in read_csv(os.path.join(BENCH, "slots.csv"))}
    items = sorted(i for i in sents if i.startswith(split + "_"))
    return [(i, docs[i], sents[i]) for i in items]


# ---------------------------------------------------------------- S1
_FORMS = {}


def _kb():
    if not _FORMS:
        _FORMS["forms"] = CL.load_analytes()
        _FORMS["bodies"] = CL.load_bodies()
        _FORMS["gold"] = CL.load_gold()
    return _FORMS


def map_verdict(v):
    return VMAP.get(v, "abstain")


def s1(doc, sentence):
    kb = _kb()
    res = []
    for c in CL.extract(sentence, kb["forms"], kb["bodies"]):
        r = CL.verify_claim(dict(c, doc=doc), kb["gold"])
        res.append(r["verdict"])
    vs = [map_verdict(v) for v in res]
    verdict = "contradicts" if "contradicts" in vs else ("consistent" if "consistent" in vs else "abstain")
    return verdict, dict(claim_verdicts=res)


# ---------------------------------------------------------------- LLM
def llm(system_name, split, item_id, messages, max_tokens, tag):
    """Кэш по хэшу полного запроса: runs/<system>/<split>/<item_id>.json."""
    req = dict(model="qwen3-vl-8b", messages=messages, temperature=0, seed=42, max_tokens=max_tokens)
    rh = sha(json.dumps(req, ensure_ascii=False, sort_keys=True))
    d = os.path.join(RUNS, system_name, split)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, item_id + ".json")
    if os.path.exists(p):
        rec = json.load(open(p, encoding="utf-8"))
        if rec.get("request_sha256") == rh and rec.get("response_text") is not None:
            return rec
    delay, t_end = 5, time.time() + 3600
    while True:
        try:
            t0 = time.time()
            q = urllib.request.Request(URL, data=json.dumps(req).encode("utf-8"),
                                       headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(q, timeout=600) as r:
                resp = json.loads(r.read().decode("utf-8"))
            lat = time.time() - t0
            break
        except urllib.error.HTTPError as e:
            if e.code == 400:  # запрос отвергнут (напр. переполнение контекста): не повторяем, фиксируем
                lat = time.time() - t0
                body = e.read().decode("utf-8", "replace")
                rec = dict(item_id=item_id, system=system_name, tag=tag, request_sha256=rh, request=req,
                           response_text="", error=body[:500], finish_reason="error", usage=None, latency_s=lat)
                with open(p, "w", encoding="utf-8", newline="\n") as f:
                    json.dump(rec, f, ensure_ascii=False, indent=1)
                return rec
            if time.time() > t_end:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 300)
            continue
        except Exception as e:  # сервер недоступен: ждём с откатом до 60 мин
            if time.time() > t_end:
                raise
            print("LLM недоступен (%s); повтор через %ds" % (e, delay), flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 300)
    ch = resp["choices"][0]
    rec = dict(item_id=item_id, system=system_name, tag=tag, request_sha256=rh, request=req,
               response_text=ch["message"]["content"], finish_reason=ch.get("finish_reason"),
               usage=resp.get("usage"), latency_s=lat)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    return rec


def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


# ---------------------------------------------------------------- S2
def s2(system_name, split, item_id, doc, sentence):
    ctx = json.load(open(os.path.join(BENCH, "context", item_id + ".json"), encoding="utf-8"))
    ctx = {k: v for k, v in ctx.items() if k in ("analyte_id", "analyte_name_ru", "doc_id", "analyte_rows", "tables")}
    ctx_txt = json.dumps(ctx, ensure_ascii=False)
    sysm = prompt_text("s2_judge_system.txt")
    user = prompt_text("s2_judge_user.txt").replace("{{SENTENCE}}", sentence).replace("{{CONTEXT}}", ctx_txt)
    rec = llm(system_name, split, item_id, [dict(role="system", content=sysm), dict(role="user", content=user)],
              512, "s2")
    j = parse_json(rec["response_text"]) or {}
    v = str(j.get("verdict", "")).strip().lower()
    if v not in ("consistent", "contradicts", "abstain"):
        v = "abstain"
        j["_parse_failure"] = True
    return v, dict(raw=rec["response_text"], latency_s=rec["latency_s"])


# ---------------------------------------------------------------- S3
def _num(x):
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        m = re.search(r"-?\d+(?:[.,]\d+)?", x.replace(" ", ""))
        if m:
            return float(m.group(0).replace(",", "."))
    return None


def norm_unit(u):
    """Приведение записанной единицы к виду «мг/дм3»: убираем уточнение формы («мг N/дм³» -> «мг/дм3»), точки, степени."""
    if not u:
        return None
    s = str(u).strip().lower().replace("³", "3").replace("·", "").replace(" ", "")
    s = s.replace("мг·дм⁻3", "мг/дм3").replace("мг*дм-3", "мг/дм3")
    s = re.sub(r"\s+", "", s)
    m = re.match(r"^(мг|мкг|г|mg|µg|μg|ug|mcg|g)(?:[a-zа-яё\-\d\(\)]*?)/(дм3|л|м3|dm3|l|m3)$", s)
    if m:
        pre = m.group(1).replace("μg", "µg")
        return "%s/%s" % (pre, m.group(2))
    s2 = s.replace("дм⁻3", "").replace("⁻", "-")
    if s2 in ("мг/дм3", "мг/л"):
        return s2
    return s


def s3_claim(doc, sentence, p):
    """LLM-разбор (dict p) -> структурное утверждение; без LLM: словарь аналитов, единицы, верификатор."""
    kb = _kb()
    atext = unicodedata.normalize("NFKC", p.get("analyte") or "")  # подстрочные цифры: «NO₂» -> «NO2»
    aid = CL.find_analyte(atext, kb["forms"]) if atext else None
    vals = [_num(v) for v in (p.get("values") or []) if _num(v) is not None]
    kind = str(p.get("kind") or "value").lower()
    unit = norm_unit(p.get("unit"))
    claim = dict(doc=doc, analyte=aid, unit=unit)
    if not vals:
        claim["analyte"] = None
    if kind == "range" and len(vals) >= 2:
        claim.update(kind="range", lo=min(vals[:2]), hi=max(vals[:2]))
    elif vals:
        claim.update(kind="value", value=vals[0])
    claim["is_norm"] = bool(p.get("is_norm"))
    claim["is_citation"] = bool(p.get("is_citation")) or bool(p.get("is_comparison_other_object"))
    claim["bound"] = kind == "bound"
    wb, site = p.get("water_body"), p.get("site")
    objs = kb_find_bodies(" ".join(x for x in (wb, ) if x))
    if objs:
        claim["objects"] = objs
    sites = [x for x in (wb, site) if isinstance(x, str) and x.strip()]
    if sites:
        claim["sites"] = sites
    yrs = [int(y) for y in (p.get("years") or []) if _num(y) is not None]
    if yrs:
        claim["years"] = yrs
    return claim


def rounded_match(doc, sentence, claim):
    """G2: напечатанное значение = ячейка, округлённая до напечатанного числа десятичных знаков."""
    val = claim["value"]
    dec = None
    for m in re.finditer(r"\d+(?:[.,](\d+))?", sentence):
        try:
            if abs(float(m.group(0).replace(",", ".")) - val) < 1e-12 or                     abs(float(m.group(0).replace(",", ".")) * UNIT_F(claim.get("unit")) - val * UNIT_F(claim.get("unit"))) < 1e-12:
                dec = len(m.group(1) or "")
                break
        except ValueError:
            pass
    if dec is None:
        return False
    cells = _kb()["gold"].get(doc, {}).get(claim["analyte"], [])
    objs = claim.get("objects")
    if objs:
        cells = [c for c in cells if c.get("wb") in objs]
    f = UNIT_F(claim.get("unit"))
    v = val * f
    for c in cells:
        # ячейки в мг/л; напечатанная точность относится к единице предложения
        cv = c["value"]
        if f and cv and round(cv / f, dec) == round(val, dec) and abs(cv - v) <= 0.25 * abs(cv):
            return True
    return False


def UNIT_F(u):
    m = re.match(r"\s*(\w+)\s*/\s*(\w+)\s*$", (u or "").replace("³", "3"))
    f = CL.UNIT_FACTOR.get("%s/%s" % (m.group(1).lower(), m.group(2).lower())) if m else None
    return f if f else 1.0


def kb_find_bodies(text):
    return CL.find_bodies(text, _kb()["bodies"]) if text else []


def s3(system_name, split, item_id, doc, sentence):
    sysm = prompt_text("s3_parser_system.txt")
    user = prompt_text("s3_parser_user.txt").replace("{{SENTENCE}}", sentence)
    rec = llm(system_name, split, item_id, [dict(role="system", content=sysm), dict(role="user", content=user)],
              512, "s3")
    p = parse_json(rec["response_text"])
    if p is None:
        return "abstain", dict(raw=rec["response_text"], latency_s=rec["latency_s"], parse_failure=True)
    claim = s3_claim(doc, sentence, p)
    r = CL.verify_claim(claim, _kb()["gold"])
    # Правила склейки (выведены на DEV):
    # G1. Структурный разбор снимает причину осторожности «abstain_far» (случайное число из прозы): аналит, объект и
    #     единица разобраны явно, значение на порядки вне диапазона таблиц — противоречие (слип единиц).
    # G2. Округление до напечатанной точности: значение равно ячейке, округлённой до тех же знаков (и не дальше 25 %).
    v = r["verdict"]
    if v == "abstain_far":
        v = "contradicts"
    if v == "contradicts" and claim.get("kind") == "value" and rounded_match(doc, sentence, claim):
        v = "consistent"
    r = dict(r, verdict=v)
    return map_verdict(r["verdict"]), dict(raw=rec["response_text"], latency_s=rec["latency_s"],
                                           reason=r["verdict"], claim=claim)


# ---------------------------------------------------------------- run
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--system", required=True, choices=["s1", "s2", "s3"])
    r.add_argument("--split", required=True, choices=["dev", "test"])
    r.add_argument("--sentences", default="sentences.csv")
    r.add_argument("--out", default=None, help="имя pred-файла (без pred_ и .csv)")
    a = ap.parse_args()
    templ = a.sentences != "sentences.csv"
    names = dict(s1="regex", s2="llm_judge", s3="hybrid")
    sysname = names[a.system] + ("_templated" if templ else "")
    items = load_items(a.split, a.sentences)
    out, lats, detail = [], [], {}
    for k, (iid, doc, sent) in enumerate(items):
        if a.system == "s1":
            v, d = s1(doc, sent)
        elif a.system == "s2":
            v, d = s2(sysname, a.split, iid, doc, sent)
        else:
            v, d = s3(sysname, a.split, iid, doc, sent)
        out.append((iid, v))
        detail[iid] = d
        if "latency_s" in d:
            lats.append(d["latency_s"])
        if (k + 1) % 50 == 0:
            print(k + 1, "/", len(items), flush=True)
    outname = a.out or sysname
    # templated-набор не заморожен: его pred-файлы вне BENCH, чтобы score() не включил их в TEST_SCORED
    pred_dir = os.path.join(RUNS, "templated_preds") if templ else BENCH
    os.makedirs(pred_dir, exist_ok=True)
    path = os.path.join(pred_dir, "pred_%s.csv" % outname)
    existing = {}
    if os.path.exists(path):
        for rr in read_csv(path):
            existing[rr["item_id"]] = rr["verdict"]
    existing.update(dict(out))  # dev и test дописываются в один файл
    rows = sorted(existing.items())
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("item_id;verdict\n")
        for iid, v in rows:
            f.write("%s;%s\n" % (iid, v))
    mean = sum(lats) / len(lats) if lats else 0
    print("ok", sysname, a.split, len(out), "mean latency %.2fs" % mean, "path", path)
    with open(os.path.join(RUNS, "last_detail_%s_%s.json" % (sysname, a.split)), "w", encoding="utf-8") as f:
        json.dump(detail, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    os.makedirs(RUNS, exist_ok=True)
    main()
