# POST-HOC EXPLORATORY анализ claims_bench (после TEST_SCORED). Всё считается в режиме write=False,
# TEST_SCORED.json / results.md не трогаются. Выход: experiment/claims_bench/posthoc.md/.json
import collections
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import claims as CL  # noqa: E402
import claims_bench as CB  # noqa: E402
import claims_bench_systems as S  # noqa: E402

BENCH = S.BENCH
PRED_DIR = os.path.join(S.RUNS, "posthoc_preds")
YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
YRANGE = re.compile(r"((?:19|20)\d{2})\s*[–\-]\s*((?:19|20)\d{2})")


def years_of(text):
    ys = set(int(m.group(1)) for m in YEAR.finditer(text))
    for m in YRANGE.finditer(text):
        a, b = int(m.group(1)), int(m.group(2))
        if 0 < b - a <= 30:
            ys.update(range(a, b + 1))
    return sorted(ys)


def s1g(doc, sentence):
    """Regex-извлечение + та же склейка верификатора, что в S3 (G1, G2, NFKC, годы)."""
    kb = S._kb()
    text = unicodedata.normalize("NFKC", sentence)
    yrs = years_of(text)
    vs = []
    for c in CL.extract(text, kb["forms"], kb["bodies"]):
        claim = dict(c, doc=doc)
        m = CL.NUM_UNIT.search(c["raw"]) if c["kind"] == "value" else None
        if m:
            claim.update(value=float(m.group(1).replace(",", ".")), unit="%s/%s" % (m.group(2), m.group(3)))
            claim.pop("unit_ok", None)
        if yrs:
            claim["years"] = yrs
        r = CL.verify_claim(claim, kb["gold"])
        v = r["verdict"]
        if v == "abstain_far":
            v = "contradicts"
        if v == "contradicts" and claim.get("kind") == "value" and claim.get("analyte") and m and \
                S.rounded_match(doc, text, claim):
            v = "consistent"
        vs.append(S.map_verdict(v))
    return "contradicts" if "contradicts" in vs else ("consistent" if "consistent" in vs else "abstain")


def write_preds():
    os.makedirs(PRED_DIR, exist_ok=True)
    rows = []
    for sp in ("dev", "test"):
        for iid, doc, sent in S.load_items(sp, "sentences.csv"):
            rows.append((iid, s1g(doc, sent)))
    with open(os.path.join(PRED_DIR, "pred_regex_glue.csv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("item_id;verdict\n")
        for i, v in sorted(rows):
            f.write("%s;%s\n" % (i, v))


def score_tmp(split):
    T = tempfile.mkdtemp(prefix="ph_", dir=os.environ.get("TEMP"))
    for f in ("labels.csv", "slots.csv"):
        shutil.copy(os.path.join(BENCH, f), T)
    for n in ("hybrid", "regex", "llm_judge"):
        shutil.copy(os.path.join(BENCH, "pred_%s.csv" % n), T)
    shutil.copy(os.path.join(PRED_DIR, "pred_regex_glue.csv"), T)
    R = CB.score(T, split, write=False, require_sentences=False)
    shutil.rmtree(T, ignore_errors=True)
    return R


def pct(k, n):
    return CB.ci_str(k, n)


def clus(e, k):
    v = e["cluster_ci"][k]
    return "%.1f%% [%.1f; %.1f]" % tuple(100 * x for x in v)


def labels_slots():
    lab = {r["item_id"]: r for r in S.read_csv(os.path.join(BENCH, "labels.csv"))}
    slots = {r["item_id"]: r for r in S.read_csv(os.path.join(BENCH, "slots.csv"))}
    return lab, slots


def within_mut_plaus():
    lab, slots = labels_slots()
    data = CB.Data()
    preds = {n: CB.load_preds(os.path.join(BENCH, "pred_%s.csv" % n)) for n in ("regex", "llm_judge", "hybrid")}
    preds["regex_glue"] = CB.load_preds(os.path.join(PRED_DIR, "pred_regex_glue.csv"))
    out = {}
    for sp in ("test",):
        X = [i for i, l in lab.items() if l["split"] == sp and l["label"] == "X"]
        for mt in ("factor", "transposition", "unit"):
            its = [i for i in X if lab[i]["mutation_type"].split("_")[0] == mt]
            pl = {i: CB.plaus_of(slots[i], data) for i in its}
            its = [i for i in its if pl[i] is not None]
            med = statistics.median(pl[i] for i in its)
            hi = [i for i in its if pl[i] >= med]
            lo = [i for i in its if pl[i] < med]
            out[mt] = dict(median=round(med, 3), n=len(its), systems={})
            for n, p in preds.items():
                kn = lambda g: (sum(1 for i in g if p[i] == "contradicts"), len(g))
                out[mt]["systems"][n] = dict(high=kn(hi), low=kn(lo))
    return out


def hybrid_abstentions():
    lab, slots = labels_slots()
    items = {i: (d, s) for i, d, s in S.load_items("test", "sentences.csv")}
    cnt = {"X": collections.Counter(), "C": collections.Counter()}
    anal = {"X": collections.Counter(), "C": collections.Counter()}
    for i, (doc, sent) in items.items():
        L = lab[i]["label"]
        if L not in "XC":
            continue
        v, d = S.s3("hybrid", "test", i, doc, sent)
        if v != "abstain":
            continue
        if d.get("parse_failure"):
            cnt[L]["parser JSON failure"] += 1
            continue
        reason = d["reason"]
        claim = d["claim"]
        key = {"abstain_no_analyte": "analyte not mapped (or no value)", "abstain_no_table": "mapped analyte has no cells in this paper's tables",
               "abstain_unit": "unit not convertible", "abstain_no_table_site": "no table cell for water body/site",
               "abstain_no_table_period": "year check (year not in tables)", "abstain_bound": "parser kind=bound",
               "abstain_norm": "parser is_norm", "abstain_citation": "parser is_citation/other object"}.get(reason, "other: " + reason)
        cnt[L][key] += 1
        p = S.parse_json(d["raw"]) or {}
        if reason == "abstain_unit":
            anal[L]["unit as written %r" % (S.parse_json(d["raw"]) or {}).get("unit")] += 1
        if reason == "abstain_no_analyte":
            anal[L]["text=%r" % p.get("analyte")] += 1
        elif reason == "abstain_no_table":
            anal[L]["%r -> %s" % (p.get("analyte"), claim.get("analyte"))] += 1
    return cnt, anal


def context_lengths():
    rows = []
    for sp in ("dev", "test"):
        for fn in os.listdir(os.path.join(S.RUNS, "llm_judge", sp)):
            r = json.load(open(os.path.join(S.RUNS, "llm_judge", sp, fn), encoding="utf-8"))
            if r.get("usage"):
                rows.append((sp, r["usage"]["prompt_tokens"], r["item_id"]))
    toks = sorted(t for sp, t, _ in rows if sp == "test")
    q = lambda p: toks[min(len(toks) - 1, int(p * len(toks)))]
    dist = dict(n=len(toks), min=toks[0], p25=q(.25), median=q(.5), p75=q(.75), p90=q(.9), max=toks[-1],
                over_8192=sum(1 for t in toks if t > 8192))
    # из чего состоит контекст
    tc, ar = [], []
    for fn in os.listdir(os.path.join(BENCH, "context")):
        if not fn.startswith("test_"):
            continue
        c = json.load(open(os.path.join(BENCH, "context", fn), encoding="utf-8"))
        tc.append(sum(t["n_chars"] for t in c["tables"]))
        ar.append(len(json.dumps(c["analyte_rows"], ensure_ascii=False)))
    st = lambda xs: dict(median=int(statistics.median(xs)), p90=int(sorted(xs)[int(.9 * len(xs))]), max=max(xs))
    return dist, dict(table_text_chars=st(tc), analyte_rows_json_chars=st(ar))


def exploratory_extra(res):
    """EXPLORATORY (рецензентский запрос): FAR среди отвеченных, DEV->TEST, сырой McNemar, separability."""
    lab, slots = labels_slots()
    preds = {n: CB.load_preds(os.path.join(BENCH, "pred_%s.csv" % n)) for n in ("regex", "llm_judge", "hybrid")}
    preds["regex_glue"] = CB.load_preds(os.path.join(PRED_DIR, "pred_regex_glue.csv"))
    ids = sorted(i for i, l in lab.items() if l["split"] == "test")
    docof = {i: slots[i]["doc_id"] for i in ids}
    docs = sorted(set(docof.values()))
    didx = {d: k for k, d in enumerate(docs)}
    samples = CB.boot_resamples(len(docs))
    out = {"far_answered_test": {}, "dev_to_test": {}, "mcnemar_raw_strict": {}}
    for n, p in preds.items():
        C = [i for i in ids if lab[i]["label"] == "C"]
        con = sum(1 for i in C if p[i] == "consistent")
        con_x = sum(1 for i in C if p[i] == "contradicts")
        acc = [[0, 0] for _ in docs]
        for i in C:
            if p[i] in ("consistent", "contradicts"):
                acc[didx[docof[i]]][0] += int(p[i] == "contradicts")
                acc[didx[docof[i]]][1] += 1
        pt, lo, hi = CB.cluster_ci([tuple(a) for a in acc], samples)
        k, n_ans = con_x, con_x + con
        cp = CB.clopper_pearson(k, n_ans) if n_ans else (float("nan"),) * 2
        out["far_answered_test"][n] = dict(contradicts=k, answered=n_ans, n_C=len(C), far_answered=pt, cp=list(cp), cluster_ci=[lo, hi])
    for sp, tag in (("dev", "results_dev.json"), ("test", "results.json")):
        pass
    rd = json.load(open(os.path.join(BENCH, "results_dev.json"), encoding="utf-8"))["systems"]
    rt = json.load(open(os.path.join(BENCH, "results.json"), encoding="utf-8"))["systems"]
    rd["regex_glue"] = res["dev"]["systems"]["regex_glue"]
    rt["regex_glue"] = res["test"]["systems"]["regex_glue"]
    for n in ("regex", "regex_glue", "hybrid", "llm_judge"):
        row = {}
        for m, c in (("recall_X", "X"), ("far_C", "C"), ("fa_D", "D")):
            d, t = rd[n], rt[n]
            vd, vt = d[m] / d["classes"][c]["n"], t[m] / t["classes"][c]["n"]
            row[m] = dict(dev=[d[m], d["classes"][c]["n"], vd], test=[t[m], t["classes"][c]["n"], vt], test_minus_dev_pp=100 * (vt - vd))
        out["dev_to_test"][n] = row
    for t in res["test"]["pairs"]:
        if t["test"] == "strict_correct" and {t["a"], t["b"]} == {"hybrid", "llm_judge"}:
            out["mcnemar_raw_strict"] = dict(t)
    sep = json.load(open(os.path.join(BENCH, "manifest.json"), encoding="utf-8"))["separability"]
    out["separability_manifest"] = sep
    return out


def exploratory_md(E):
    L = ["", "## 5. EXPLORATORY (по запросу рецензента; не предрегистрировано, не корректировано на множественность)", "",
         "### 5a. FAR среди ОТВЕЧЕННЫХ элементов класса C (TEST): contradicts / (consistent + contradicts); CP и кластерный (по документам) CI", "",
         "| система | contradicts | отвечено (из n_C) | FAR среди отвеченных (CP) | кластерный CI |", "|---|---|---|---|---|"]
    for n, d in E["far_answered_test"].items():
        L.append("| %s | %d | %d (из %d) | %s | %.1f%% [%.1f; %.1f] |" % (
            n, d["contradicts"], d["answered"], d["n_C"], pct(d["contradicts"], d["answered"]),
            100 * d["far_answered"], 100 * d["cluster_ci"][0], 100 * d["cluster_ci"][1]))
    L += ["", "### 5b. DEV -> TEST (из results_dev.json / results.json; regex_glue из пересчёта write=False)", "",
          "| система | recall X dev -> test | FAR C dev -> test | FA D dev -> test |", "|---|---|---|---|"]
    for n, r in E["dev_to_test"].items():
        f = lambda m: "%d/%d=%.1f%% -> %d/%d=%.1f%% (%+.1f пп)" % (
            *r[m]["dev"][:2], 100 * r[m]["dev"][2], *r[m]["test"][:2], 100 * r[m]["test"][2], r[m]["test_minus_dev_pp"])
        L.append("| %s | %s | %s | %s |" % (n, f("recall_X"), f("far_C"), f("fa_D")))
    t = E["mcnemar_raw_strict"]
    L += ["", "### 5c. Строгая верность, hybrid vs llm_judge (TEST): СЫРОЙ McNemar p рядом с кластерным CI", "",
          "- n=%d, только hybrid %d / только judge %d, **сырой точный McNemar p=%.4g** (без поправки; тест «иссл.», вне Холм-семьи), "
          "разность %+.1f пп, кластерный 95%% CI [%+.1f; %+.1f]. McNemar считает элементы независимыми, кластерный CI — нет; при расхождении доверять кластерному." % (
              t["n"], t["a_only"], t["b_only"], t["p"], 100 * t["diff_a_minus_b"], 100 * t["diff_cluster_ci"][0], 100 * t["diff_cluster_ci"][1]), ""]
    sp = E["separability_manifest"]
    L += ["### 5d. Separability-проверка из manifest.json (баланс. точность классификатора C vs X по признаку предложения)", "",
          "| признак | in-sample | DEV-fit -> TEST |", "|---|---|---|"]
    for k, v in sp.items():
        L.append("| %s | %.4f | %.4f |" % (k, v["in_sample_balanced_acc"], v["dev_fit_test_balanced_acc"]))
    L += ["", "Поверхностные признаки (первая цифра, число знаков, длина) ~0.50-0.54, т.е. не разделяют C и X. Единственный отделяющий признак — "
          "правдоподобность |log10(значение/медиана аналита)| = 0.70 (DEV-fit -> TEST): X в среднем атипичнее C. Это та же величина, что в разделе 2 "
          "(внутритиповой анализ): отделимость 0.70 по правдоподобности есть свойство построения искажений (особенно слипов единиц), "
          "а не обязательно утечка; порог по одной лишь правдоподобности уже даёт баланс. точность 0.70 (не 0.50), поэтому часть recall по X может объясняться атипичностью значения, а не сверкой с таблицей; "
          "это проверяется только внутритиповым анализом (раздел 2), а не этим числом."""]
    return L


def main():
    write_preds()
    res = {}
    for sp in ("dev", "test"):
        res[sp] = score_tmp(sp)
    L = ["# POST-HOC EXPLORATORY (после TEST_SCORED; не предрегистрировано)", "",
         "Всё ниже посчитано `_build/claims_bench_posthoc.py` в режиме write=False; `results.md` и `TEST_SCORED.json` не менялись. "
         "Holm в парных тестах здесь — по расширенному набору пар (4 системы), поэтому сравнимо с results.md только по сырому p.", ""]
    L += ["## 1. Абляция парсера: regex-извлечение + та же склейка (S1g = `regex_glue`)", "",
          "Склейка: abstain_far->contradicts, округление до напечатанной точности, NFKC текста, проверка года (годы из предложения регуляркой).", ""]
    for sp in ("dev", "test"):
        L += ["**%s**" % sp.upper(), "", "| система | recall X (CP; кластер) | FAR C | FA D | strict |", "|---|---|---|---|---|"]
        for n in ("regex", "regex_glue", "hybrid", "llm_judge"):
            e = res[sp]["systems"][n]
            c = e["classes"]
            L.append("| %s | %s; %s | %s; %s | %s; %s | %d/%d |" % (
                n, pct(e["recall_X"], c["X"]["n"]), clus(e, "recall_X"), pct(e["far_C"], c["C"]["n"]), clus(e, "far_C"),
                pct(e["fa_D"], c["D"]["n"]), clus(e, "fa_D"), e["strict_correct"], e["n"]))
        L += ["", "Пары (Мак-Немар точный, сырой p; кластерная разность A−B):", ""]
        for t in res[sp]["pairs"]:
            if "regex_glue" in (t["a"], t["b"]) and t["test"] != "strict_correct":
                L.append("- %s vs %s, %s: n=%d, только A %d / только B %d, p=%.3g, разность %+.1f пп [%+.1f; %+.1f]" % (
                    t["a"], t["b"], t["test"], t["n"], t["a_only"], t["b_only"], t["p"], 100 * t["diff_a_minus_b"],
                    100 * t["diff_cluster_ci"][0], 100 * t["diff_cluster_ci"][1]))
        L.append("")
    pm = within_mut_plaus()
    L += ["## 2. Правдоподобность ВНУТРИ типа искажения (TEST, X)", "",
          "Исправление интерпретации results.md: в общей стратификации группа «high» содержит все 44 слипа единиц (по построению |log10| велик), "
          "поэтому различие high/low смешано с типом искажения. Здесь порог — медиана внутри типа. Утверждение «судья/regex опираются на априорные знания» "
          "results.md НЕ доказывает; ниже — проверка внутри типа.", ""]
    for mt, d in pm.items():
        L.append("**%s** (n=%d, медиана |log10|=%s)%s" % (mt, d["n"], d["median"], " — все слипы единиц имеют большой |log10| по построению; разбиение внутри типа малоинформативно" if mt == "unit" else ""))
        for n, s in d["systems"].items():
            L.append("- %s: high %s; low %s" % (n, pct(*s["high"]), pct(*s["low"])))
        L.append("")
    cnt, anal = hybrid_abstentions()
    L += ["## 3. Абстентные вердикты гибрида на TEST: причины", ""]
    for cl, name in (("X", "X (43)"), ("C", "C (47)")):
        L.append("**%s**, всего %d" % (name, sum(cnt[cl].values())))
        for k, v in cnt[cl].most_common():
            L.append("- %s: %d" % (k, v))
        if anal[cl]:
            L.append("  - детали аналитов: " + "; ".join("%s x%d" % kv for kv in anal[cl].most_common(12)))
        L.append("")
    dist, comp = context_lengths()
    L += ["## 4. Длина контекста S2 и отклонение ctx", "",
          "Билдер считал `context_total_table_chars` (только текст таблиц, max 5979). В промпт S2 дополнительно входит JSON `analyte_rows` "
          "(все ячейки аналита с ключами col_idx/row_idx/qualifier/…), который дублирует значения таблиц в многословном виде, плюс инструкция (~0.4k токенов). "
          "Поэтому полный промпт до ~29k символов.", "",
          "Токены промпта S2 (TEST, по `usage.prompt_tokens`): %s" % json.dumps(dist), "",
          "Состав контекстов TEST (символы): %s" % json.dumps(comp), "",
          "**Протокольное отклонение:** llama-server ctx 8192 -> 32768. На 8192 часть запросов S2 отвергалась (HTTP 400, переполнение). "
          "Промпты, веса (sha 0d264b39…), температура 0, seed 42 не менялись. S3 и regex к ctx не чувствительны (промпты << 8192).", ""]
    EX = exploratory_extra(res)
    L += exploratory_md(EX)
    with open(os.path.join(BENCH, "posthoc.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    json.dump(dict(regex_glue={sp: {n: {k: res[sp]["systems"][n][k] for k in ("classes", "recall_X", "far_C", "fa_D", "cluster_ci", "strict_correct")}
                                    for n in res[sp]["systems"]} for sp in res},
                   pairs={sp: res[sp]["pairs"] for sp in res}, plausibility_within_mutation=pm,
                   hybrid_abstentions={k: dict(v) for k, v in cnt.items()}, hybrid_abstain_analytes={k: dict(v) for k, v in anal.items()},
                   s2_prompt_tokens_test=dist, s2_context_composition=comp, exploratory_5=EX),
              open(os.path.join(BENCH, "posthoc.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ok")


if __name__ == "__main__":
    main()
