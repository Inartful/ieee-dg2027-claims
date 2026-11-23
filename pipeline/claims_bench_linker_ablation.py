# -*- coding: utf-8 -*-
"""CPU-only Parser x Linker ablation and evaluation on cached S3, LoRA, S1, and templated outputs.

Does NOT load any torch/transformers/LLM models or touch the GPU.
Re-scores cached parser JSON outputs under:
  1. Strict Linker (legacy Stage-1 s3_claim + claims.verify_claim);
  2. Normalized Linker (data-driven multi-family unit normalization, document-scoped
     compound analyte mapping, water-body vs site decoupling, inequality-gated
     bound handling, and SD-filtered multi-value scalar verification).

Also evaluates S1 / S1g / cached hybrid_templated on sentences_templated.csv (n=544).
Outputs:
  experiment/claims_bench/finetune/results_linker_ablation.json
  experiment/claims_bench/finetune/results_linker_ablation.md
"""
import argparse
import collections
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
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import claims as cl_mod  # noqa: E402
import claims_bench as cb_mod  # noqa: E402
import claims_bench_posthoc as ph_mod  # noqa: E402
import claims_bench_scaling as scl_mod  # noqa: E402
import claims_bench_systems as cbs_mod  # noqa: E402

BENCH = os.path.join(ROOT, "experiment", "claims_bench")
GOLD_MEAS = os.path.join(ROOT, "dataset", "regional_expansion", "gold", "measurements.csv")
FT_DIR = os.path.join(BENCH, "finetune")
CFG_PATH = os.path.join(FT_DIR, "linker_config.json")
OUT_JSON = os.path.join(FT_DIR, "results_linker_ablation.json")
OUT_MD = os.path.join(FT_DIR, "results_linker_ablation.md")
PACK_JSON = os.path.join(ROOT, "packs", "hydro", "pack.json")


def flatten_text(val):
    if val is None:
        return ""
    if isinstance(val, (list, tuple)):
        return " ".join(str(x).strip() for x in val if x is not None and str(x).strip())
    return str(val).strip()


def load_linker_config(path=CFG_PATH):
    cfg = json.load(open(path, encoding="utf-8"))
    flat_units = {}
    for fam, mp in cfg["unit_families"].items():
        for uname, fac in mp.items():
            flat_units[uname.lower()] = (fam, float(fac))
    cfg["_flat_units"] = flat_units
    cfg["_aliases_sorted"] = sorted(
        cfg["compound_analyte_aliases"].items(),
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
    cfg["_syn_map"] = {}
    for grp in cfg.get("site_synonym_groups", []):
        gset = set(grp)
        for tok in grp:
            cfg["_syn_map"][tok] = gset
    cfg["_temp_re"] = re.compile(cfg["temporal_site_regex"], re.I)
    if os.path.exists(PACK_JSON):
        pack = json.load(open(PACK_JSON, encoding="utf-8"))
        for k, v in (pack.get("analyte_to_substance") or {}).items():
            if v != k:
                cfg["substance_fallback_map"].setdefault(v, k)
    return cfg


def load_gold_v2(cfg):
    """Load gold measurements indexed by doc_id -> analyte_id, retaining compatible unit families."""
    unit_map = cfg["gold_unit_families"]
    by = {}
    with open(GOLD_MEAS, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh, delimiter=";"):
            uid = (r.get("unit_id") or "").strip()
            if uid not in unit_map:
                continue
            fam, scale = unit_map[uid]
            raw_v = (r.get("value") or "").strip().replace(",", ".")
            mg_v = (r.get("value_mg_l") or "").strip().replace(",", ".")
            try:
                if fam == "mass_conc" and mg_v:
                    val = float(mg_v)
                else:
                    val = float(raw_v) * float(scale)
            except ValueError:
                continue
            by.setdefault(r["doc_id"], {}).setdefault(r["analyte_id"], []).append({
                "value": val,
                "unit_family": fam,
                "measurement_id": r["measurement_id"],
                "table": r["table_id"],
                "row": r["row_idx"],
                "col": r["col_idx"],
                "page": r["page"],
                "wb": r["water_body_id"],
                "site": r.get("site_raw", ""),
                "wb_raw": r.get("water_body_raw", ""),
                "year": (r.get("year") or "").strip(),
            })
    return by


def norm_unit_v2(u, cfg):
    """Normalize unit string and return (family, factor, canonical_str) or (None, None, raw)."""
    if not u:
        return None, None, None
    s = unicodedata.normalize("NFKC", str(u)).strip().lower()
    s = s.replace("³", "3").replace("²", "2").replace("⁻", "-").replace("−", "-")
    s = s.replace("·", "").replace("*", "").replace(" ", "").replace("μ", "µ")
    s = s.replace("дм-3", "/дм3").replace("dm-3", "/dm3").replace("л-1", "/л").replace("l-1", "/l")
    s = re.sub(r"//+", "/", s)

    flat = cfg["_flat_units"]
    if s in flat:
        fam, fac = flat[s]
        return fam, fac, s

    # Strip chemical-form qualifiers between unit prefix and slash, e.g., "мгN/дм3", "мгO2/л"
    m = re.match(r"^([a-zа-яµ\-]+?)(?:[a-zа-яё\d\(\)\-\+]*)/(дм3|л|м3|кг|г|dm3|l|m3|kg|g)$", s)
    if m:
        cand = f"{m.group(1)}/{m.group(2)}"
        if cand in flat:
            fam, fac = flat[cand]
            return fam, fac, cand
    # Try stripping suffix modifiers like "o2", "n", "экв" inside flat match via known prefixes
    for known, (fam, fac) in flat.items():
        kp, ks = known.split("/", 1)
        if s.endswith("/" + ks) and s.startswith(kp):
            return fam, fac, known
    return None, None, s


def resolve_analyte_v2(atext, doc, gold_v2, forms, cfg):
    """Document-aware compound analyte resolver using declarative aliases + kb fallback."""
    if not atext:
        return None
    s = unicodedata.normalize("NFKC", str(atext)).strip().lower().replace("ё", "е")
    s = re.sub(r"\s+", " ", s)
    doc_aids = set(gold_v2.get(doc, {}).keys())

    # 1. Exact or substring match against longest compound aliases
    for phrase, aid in cfg["_aliases_sorted"]:
        pn = phrase.lower().replace("ё", "е")
        if s == pn:
            return aid
    for phrase, aid in cfg["_aliases_sorted"]:
        pn = phrase.lower().replace("ё", "е")
        if len(pn) >= 4 and pn in s:
            return aid

    # 2. Fall back to cl_mod.find_analyte, then apply pack fallback map if absent in doc gold
    aid = cl_mod.find_analyte(unicodedata.normalize("NFKC", str(atext)), forms)
    fmap = cfg.get("substance_fallback_map", {})
    if aid and aid not in doc_aids and aid in fmap and fmap[aid] in doc_aids:
        aid = fmap[aid]
    return aid


def resolve_bodies_v2(wb_text, bodies, cfg):
    """Resolve water bodies including <4 char canonical short names."""
    s = flatten_text(wb_text)
    if not s:
        return []
    found = list(cl_mod.find_bodies(s, bodies))
    low = s.lower()
    for short_name, wid in cfg.get("wb_short_names", {}).items():
        if wid not in found and re.search(rf"(?<![a-zа-яёәғқңөұүһі\d]){re.escape(short_name)}(?![a-zа-яёәғқңөұүһі\d])", low):
            found.append(wid)
    return found


def doc_site_vocab_v2(gold_v2, doc):
    """Token/prefix vocabulary from gold water_body_raw + site_raw (including 2-3 char & numeric tokens)."""
    cache = gold_v2.setdefault("__vocab_v2__", {})
    if doc not in cache:
        tokens = set()
        for k, cells in gold_v2.get(doc, {}).items():
            if str(k).startswith("__"):
                continue
            for c in cells:
                for fld in ("site", "wb_raw"):
                    txt = unicodedata.normalize("NFKC", c.get(fld) or "")
                    for w in re.findall(r"[A-Za-zА-ЯЁа-яёӘәҒғҚқҢңӨөҰұҮүҺһІі0-9]+", txt):
                        wl = w.lower().replace("ё", "е")
                        if len(wl) >= 2 or wl.isdigit():
                            tokens.add(wl)
                            if len(wl) >= 4:
                                tokens.add(wl[:5])
        cache[doc] = tokens
    return cache[doc]


def _token_in_vocab(tok, vocab, syn_map):
    tl = tok.lower().replace("ё", "е")
    cands = {tl}
    if len(tl) >= 4:
        cands.add(tl[:5])
    for k, grp in syn_map.items():
        if tl.startswith(k):
            cands.update(grp)
    for c in cands:
        if c in vocab:
            return True
        if len(c) >= 4 and any(v.startswith(c) or c.startswith(v[:5]) for v in vocab if len(v) >= 4):
            return True
    return False


def is_true_inequality(sentence, raw_vals=None):
    """True only when a genuine one-sided inequality directly governs an extracted value."""
    for m in re.finditer(r"\d+(?:[.,]\d+)?", sentence):
        try:
            num = float(m.group(0).replace(",", "."))
        except ValueError:
            continue
        if raw_vals and not any(abs(num - rv) <= 1e-9 for rv in raw_vals):
            continue
        seg_b = sentence[max(0, m.start() - 40):m.start()]
        seg_a = sentence[m.end():min(len(sentence), m.end() + 45)]
        # Strip optional unit token right after the number before checking Kazakh/Russian post-bounds
        seg_a_unit = re.sub(r"^\s*[a-zа-яёµ\d/³²\.]+", "", seg_a, flags=re.I)
        if cl_mod.BOUND_BEFORE_RE.search(seg_b) or cl_mod.BOUND_AFTER_RE.search(seg_a) or cl_mod.BOUND_AFTER_RE.search(seg_a_unit):
            return True
    return False


def filter_sd_values(sentence, vals):
    """Drop standard deviation Y from `X ± Y` when X is also in vals."""
    if len(vals) <= 1 or "±" not in sentence:
        return vals
    sd_vals = []
    for m in re.finditer(r"±\s*(\d+(?:[.,]\d+)?)", sentence):
        try:
            sd_vals.append(float(m.group(1).replace(",", ".")))
        except ValueError:
            pass
    if not sd_vals:
        return vals
    kept = [v for v in vals if not any(abs(v - s) <= 1e-9 for s in sd_vals)]
    return kept or vals[:1]


def verify_single_scalar_v2(val_scaled, raw_val, sentence, doc, cells, unit_factor):
    """Verify one scaled scalar with G1 (abstain_far -> contradicts) and G2 (printed rounding)."""
    v_res, _ = cl_mod.verify(val_scaled, cells)
    if v_res == "abstain_far":
        v_res = "contradicts"
    if v_res == "contradicts":
        dec = None
        for m in re.finditer(r"\d+(?:[.,](\d+))?", sentence):
            try:
                num = float(m.group(0).replace(",", "."))
                if abs(num - raw_val) < 1e-12:
                    dec = len(m.group(1) or "")
                    break
            except ValueError:
                pass
        if dec is not None and unit_factor:
            for c in cells:
                cv = c["value"]
                if cv and round(cv / unit_factor, dec) == round(raw_val, dec) and abs(cv - val_scaled) <= 0.25 * abs(cv):
                    v_res = "consistent"
                    break
    return v_res


def score_item_normalized(doc, sentence, p, gold_v2, kb, cfg):
    """Score one parsed dict p under Normalized Linker v2."""
    if not isinstance(p, dict):
        return "abstain", "parse_failure"
    if p.get("is_norm"):
        return "abstain", "abstain_norm"
    if p.get("is_citation") or p.get("is_comparison_other_object"):
        return "abstain", "abstain_citation"

    raw_vals = [cbs_mod._num(v) for v in (p.get("values") or []) if cbs_mod._num(v) is not None]
    if not raw_vals:
        return "abstain", "abstain_no_value"

    aid = resolve_analyte_v2(p.get("analyte"), doc, gold_v2, kb["forms"], cfg)
    if not aid:
        return "abstain", "abstain_no_analyte"

    kind = str(p.get("kind") or "value").strip().lower()
    if kind == "bound" and is_true_inequality(sentence, raw_vals):
        return "abstain", "abstain_bound"
    if kind != "max":
        # Deterministic check for explicit < / > or Kazakh postpositional inequalities around extracted values
        for m in re.finditer(r"\d+(?:[.,]\d+)?", sentence):
            try:
                num = float(m.group(0).replace(",", "."))
            except ValueError:
                continue
            if not any(abs(num - rv) <= 1e-9 for rv in raw_vals):
                continue
            sb = sentence[max(0, m.start() - 12):m.start()]
            sau = re.sub(r"^\s*[a-zа-яёµ\d/³²\.]+", "", sentence[m.end():min(len(sentence), m.end() + 45)], flags=re.I)
            if re.search(r"[<>≤≥]\s*$", sb) or re.search(r"^\s*[-–]?\s*(?:ден|дан|тен|тан|нен|нан)\s+(?:төмен|жоғары|аспа\w*|асса|кем|артық)", sau, re.I):
                return "abstain", "abstain_bound"

    fam, fac, canon_u = norm_unit_v2(p.get("unit"), cfg)
    if fam is None:
        return "abstain", "abstain_unit"

    cells = [c for c in gold_v2.get(doc, {}).get(aid, []) if c.get("unit_family") == fam]
    if not cells:
        return "abstain", "abstain_no_table"

    # Temporal check
    yrs = set()
    for y in (p.get("years") or []):
        yn = cbs_mod._num(y)
        if yn is not None:
            yrs.add(str(int(yn)))
    cell_years = {c.get("year", "") for c in cells}
    if yrs and "" not in cell_years and not (yrs & cell_years):
        return "abstain", "abstain_no_table_period"

    # Water body vs Site decoupling
    wb_text = flatten_text(p.get("water_body"))
    site_text = flatten_text(p.get("site"))
    objs = resolve_bodies_v2(wb_text, kb["bodies"], cfg)
    for extra_wb in resolve_bodies_v2(site_text, kb["bodies"], cfg):
        if extra_wb not in objs:
            objs.append(extra_wb)
    if len(raw_vals) > 1 and objs:
        for swb in resolve_bodies_v2(sentence, kb["bodies"], cfg):
            if swb not in objs:
                objs.append(swb)
    generic_wb = set(cfg["generic_water_body_nouns"])
    generic_pre = set(cfg["generic_site_prefixes"])
    vocab = doc_site_vocab_v2(gold_v2, doc)

    if objs:
        sel = [c for c in cells if c.get("wb") in objs]
        if not sel:
            return "abstain", "abstain_no_table_site"
        cells = sel
    elif wb_text:
        wb_clean = re.sub(r"[^\w\s\-]", " ", wb_text.lower()).strip()
        wb_toks = [w for w in wb_clean.split() if w not in generic_wb and (len(w) >= 2 or w.isdigit())]
        if wb_toks and not any(_token_in_vocab(w, vocab, cfg["_syn_map"]) for w in wb_toks):
            return "abstain", "abstain_no_table_site"

    if site_text:
        is_temp = bool(cfg["_temp_re"].search(site_text))
        site_norm = unicodedata.normalize("NFKC", site_text)
        raw_toks = re.findall(r"[A-Za-zА-ЯЁа-яёӘәҒғҚқҢңӨөҰұҮүҺһІі0-9]+", site_norm)
        non_generic = [
            w for w in raw_toks
            if (len(w) >= 2 or w.isdigit())
            and w.lower()[:5].replace("ё", "е") not in generic_pre
            and w.lower() not in generic_wb
            and not (is_temp and (cfg["_temp_re"].search(w) or w.isdigit()))
        ]
        if non_generic and not any(_token_in_vocab(w, vocab, cfg["_syn_map"]) for w in non_generic):
            return "abstain", "abstain_no_table_site"

    # Value verification (range vs multi-value scalar)
    if kind == "range" and len(raw_vals) == 2:
        lo, hi = min(raw_vals) * fac, max(raw_vals) * fac
        v_lo, _ = cl_mod.verify(lo, cells)
        v_hi, _ = cl_mod.verify(hi, cells)
        if v_lo == "consistent" and v_hi == "consistent":
            return "consistent", "consistent"
        if v_lo == "abstain_far" or v_hi == "abstain_far":
            return "contradicts", "abstain_far->contradicts"
        return "contradicts", "contradicts"

    vals_to_check = filter_sd_values(sentence, raw_vals)
    verdicts = []
    reasons = []
    for rv in vals_to_check:
        vr = verify_single_scalar_v2(rv * fac, rv, sentence, doc, cells, fac)
        verdicts.append(cbs_mod.map_verdict(vr))
        reasons.append(vr)

    if "contradicts" in verdicts:
        return "contradicts", "contradicts"
    if "consistent" in verdicts:
        return "consistent", "consistent"
    return "abstain", reasons[0] if reasons else "abstain"


def score_item_strict(doc, sentence, p, gold_legacy):
    """Exact legacy Stage-1 Strict Linker (claims_bench_systems.s3_claim + verify_claim)."""
    if not isinstance(p, dict):
        return "abstain", "parse_failure"
    # Note: legacy s3_claim expects str or None for water_body/site; guard list cleanly
    p_clean = dict(p)
    if isinstance(p_clean.get("water_body"), list):
        p_clean["water_body"] = flatten_text(p_clean["water_body"])
    if isinstance(p_clean.get("site"), list):
        p_clean["site"] = flatten_text(p_clean["site"])
    claim = cbs_mod.s3_claim(doc, sentence, p_clean)
    res = cl_mod.verify_claim(claim, gold_legacy)
    v = res["verdict"]
    if v == "abstain_far":
        v = "contradicts"
    if v == "contradicts" and claim.get("kind") == "value" and cbs_mod.rounded_match(doc, sentence, claim):
        v = "consistent"
    return cbs_mod.map_verdict(v), v


def run_s1g_normalized(doc, sentence, gold_v2, kb, cfg):
    """Symbolic regex_glue evaluated on the exact same expanded gold_v2 & units for a fair comparison."""
    text = unicodedata.normalize("NFKC", sentence)
    yrs = ph_mod.years_of(text)
    fam_by_unit = {u: (fam, fac) for u, (fam, fac) in cfg["_flat_units"].items()}
    vs = []
    # Match numeric + extended unit pairs including MGEQ_L / MG_KG, fallback to cl_mod.extract
    extracted = list(cl_mod.extract(text, kb["forms"], kb["bodies"]))
    for m in re.finditer(r"(?<![\d.,±])(\d+(?:[.,]\d+)?)\s*(мг-экв/дм3|мг-экв/л|мг/кг|г/кг|мкг/кг|mg/kg|g/kg)", text, re.I):
        u = m.group(2).lower()
        fam, fac = fam_by_unit.get(u, (None, None))
        if fam is None:
            continue
        aid = cl_mod.find_analyte(text, kb["forms"], start=m.start(), end=m.end())
        val = float(m.group(1).replace(",", ".")) * fac
        win = text[max(0, m.start() - cl_mod.WINDOW_BACK):min(len(text), m.end() + cl_mod.WINDOW_FWD)]
        fl = cl_mod.context_flags(text, m.start(), m.end())
        extracted.append({
            "start": m.start(), "end": m.end(), "kind": "value",
            "raw_val": float(m.group(1).replace(",", ".")),
            "val_scaled": val, "fam": fam, "fac": fac, "aid": aid,
            "wb": cl_mod.find_bodies(win, kb["bodies"]), **fl,
        })

    for c in extracted:
        if "fam" in c:
            if c.get("norm") or c.get("citation") or c.get("delta") or c.get("bound") or c.get("derived"):
                vs.append("abstain")
                continue
            aid = c["aid"]
            if not aid:
                vs.append("abstain")
                continue
            cells = [x for x in gold_v2.get(doc, {}).get(aid, []) if x.get("unit_family") == c["fam"]]
            if c["wb"] and cells:
                cells = [x for x in cells if x.get("wb") in c["wb"]]
            if not cells:
                vs.append("abstain")
                continue
            vr = verify_single_scalar_v2(c["val_scaled"], c["raw_val"], text, doc, cells, c["fac"])
            vs.append(cbs_mod.map_verdict(vr))
            continue

        claim = dict(c, doc=doc)
        m = cl_mod.NUM_UNIT.search(c["raw"]) if c["kind"] == "value" else None
        if m:
            claim.update(value=float(m.group(1).replace(",", ".")), unit="%s/%s" % (m.group(2), m.group(3)))
            claim.pop("unit_ok", None)
        if yrs:
            claim["years"] = yrs
        r = cl_mod.verify_claim(claim, kb["gold"])
        v = r["verdict"]
        if v == "abstain_far":
            v = "contradicts"
        if v == "contradicts" and claim.get("kind") == "value" and claim.get("analyte") and m and cbs_mod.rounded_match(doc, text, claim):
            v = "consistent"
        vs.append(cbs_mod.map_verdict(v))
    return "contradicts" if "contradicts" in vs else ("consistent" if "consistent" in vs else "abstain")


def load_cached_parsed_models(split):
    """Return ordered dict: model_label -> {item_id: parsed_dict_or_None} for all cached S3 and LoRA models."""
    models = collections.OrderedDict()

    # 1. Scaling models
    scaling_specs = [
        ("s3_qwen3-1.7b", os.path.join(BENCH, "runs", "scaling", "s3_qwen3-1.7b", split)),
        ("s3_qwen3-4b", os.path.join(BENCH, "runs", "scaling", "s3_qwen3-4b", split)),
        ("s3_qwen2.5-7b", os.path.join(BENCH, "runs", "scaling", "s3_qwen2.5-7b", split)),
        ("s3_qwen3-8b", os.path.join(BENCH, "runs", "scaling", "s3_qwen3-8b", split)),
        ("s3_qwen3-vl-8b (hybrid)", os.path.join(BENCH, "runs", "hybrid", split)),
        ("s3_gemma3-12b", os.path.join(BENCH, "runs", "scaling", "s3_gemma3-12b", split)),
        ("s3_qwen3-14b", os.path.join(BENCH, "runs", "scaling", "s3_qwen3-14b", split)),
    ]
    for label, sdir in scaling_specs:
        if os.path.isdir(sdir):
            pmap = {}
            for fn in sorted(os.listdir(sdir)):
                if fn.endswith(".json"):
                    rec = json.load(open(os.path.join(sdir, fn), encoding="utf-8"))
                    pmap[rec["item_id"]] = scl_mod.parse_json_clean(rec.get("response_text") or "")
            models[label] = pmap

    # 2. LoRA / Fine-tuning models
    ft_specs = [
        "s3_qwen3_0.6b_zs",
        "s3_qwen3_0.6b_lora",
        "s3_qwen3_1.7b_zs",
        "s3_qwen3_1.7b_lora_25",
        "s3_qwen3_1.7b_lora_50",
        "s3_qwen3_1.7b_lora_nodist",
        "s3_qwen3_1.7b_lora",
    ]
    for rn in ft_specs:
        jp = os.path.join(FT_DIR, "runs", rn, f"{split}_preds.jsonl")
        if os.path.exists(jp):
            pmap = {}
            for line in open(jp, encoding="utf-8"):
                if line.strip():
                    rec = json.loads(line)
                    pmap[rec["item_id"]] = rec.get("parsed")
            models[rn] = pmap
    return models


def compute_metrics_for_preds(pred_map, items, labels, slots, boot_samples, doc_index):
    """Exact same metric definitions + 2000-iter document-cluster bootstrap CI as claims_bench.py."""
    by_lbl = collections.defaultdict(list)
    for iid, _, _ in items:
        by_lbl[labels[iid]["label"]].append(iid)

    def _cluster(id_list, ok_fn):
        acc = [[0, 0] for _ in doc_index]
        k = 0
        for i in id_list:
            ok = int(ok_fn(pred_map[i]))
            k += ok
            acc[doc_index[slots[i]["doc_id"]]][0] += ok
            acc[doc_index[slots[i]["doc_id"]]][1] += 1
        pt, lo, hi = cb_mod.cluster_ci([tuple(a) for a in acc], boot_samples)
        return {"k": k, "n": len(id_list), "rate": round(k / len(id_list), 4), "ci": [round(lo, 4), round(hi, 4)]}

    rx = _cluster(by_lbl["X"], lambda v: v == "contradicts")
    fc = _cluster(by_lbl["C"], lambda v: v == "contradicts")
    fd = _cluster(by_lbl["D"], lambda v: v == "contradicts")

    ans_c = [i for i in by_lbl["C"] if pred_map[i] in ("consistent", "contradicts")]
    acc_ans = [[0, 0] for _ in doc_index]
    con_ans = 0
    for i in ans_c:
        ok = int(pred_map[i] == "contradicts")
        con_ans += ok
        acc_ans[doc_index[slots[i]["doc_id"]]][0] += ok
        acc_ans[doc_index[slots[i]["doc_id"]]][1] += 1
    _, alo, ahi = cb_mod.cluster_ci([tuple(a) for a in acc_ans], boot_samples)
    far_ans = {
        "k": con_ans,
        "n": len(ans_c),
        "rate": round(con_ans / len(ans_c), 4) if ans_c else 0.0,
        "ci": [round(alo, 4), round(ahi, 4)],
    }

    def _is_strict(iid):
        L = labels[iid]["label"]
        v = pred_map[iid]
        return (L == "X" and v == "contradicts") or (L == "C" and v == "consistent") or (L == "D" and v == "abstain")

    strict_k = sum(1 for iid, _, _ in items if _is_strict(iid))
    acc_st = [[0, 0] for _ in doc_index]
    for iid, _, _ in items:
        acc_st[doc_index[slots[iid]["doc_id"]]][0] += int(_is_strict(iid))
        acc_st[doc_index[slots[iid]["doc_id"]]][1] += 1
    _, slo, shi = cb_mod.cluster_ci([tuple(a) for a in acc_st], boot_samples)

    abstain_x = sum(1 for i in by_lbl["X"] if pred_map[i] == "abstain")
    abstain_c = sum(1 for i in by_lbl["C"] if pred_map[i] == "abstain")

    return {
        "recall_x": rx,
        "far_c": fc,
        "fa_d": fd,
        "far_ans_c": far_ans,
        "strict": {"k": strict_k, "n": len(items), "rate": round(strict_k / len(items), 4), "ci": [round(slo, 4), round(shi, 4)]},
        "abstain_x": abstain_x,
        "abstain_c": abstain_c,
    }


def mcnemar_pair(pred_a, pred_b, id_list, ok_fn):
    a_only = sum(1 for i in id_list if ok_fn(i, pred_a[i]) and not ok_fn(i, pred_b[i]))
    b_only = sum(1 for i in id_list if ok_fn(i, pred_b[i]) and not ok_fn(i, pred_a[i]))
    p = cb_mod.mcnemar_exact(a_only, b_only)
    diff = (sum(1 for i in id_list if ok_fn(i, pred_a[i])) - sum(1 for i in id_list if ok_fn(i, pred_b[i]))) / len(id_list)
    return {"n": len(id_list), "a_only": a_only, "b_only": b_only, "p": p, "diff": round(diff, 4)}


def eval_templated_cpu(cfg, gold_v2, kb):
    """Evaluate S1, S1g, cached hybrid_templated, and cached LoRA/ZS templated runs on sentences_templated.csv."""
    labels = {r["item_id"]: r for r in cbs_mod.read_csv(os.path.join(BENCH, "labels.csv"))}
    slots = {r["item_id"]: r for r in cbs_mod.read_csv(os.path.join(BENCH, "slots.csv"))}
    out = {}
    test_sys_preds = {}
    for split in ("dev", "test"):
        items = cbs_mod.load_items(split, "sentences_templated.csv")
        docs = sorted({d for _, d, _ in items})
        didx = {d: k for k, d in enumerate(docs)}
        samples = cb_mod.boot_resamples(len(docs))
        sys_preds = {}
        sys_preds["s1_regex_templated"] = {iid: cbs_mod.s1(doc, sent)[0] for iid, doc, sent in items}
        sys_preds["s1g_regex_glue_templated"] = {iid: ph_mod.s1g(doc, sent) for iid, doc, sent in items}
        sys_preds["s1g_regex_glue_templated_norm"] = {
            iid: run_s1g_normalized(doc, sent, gold_v2, kb, cfg) for iid, doc, sent in items
        }
        ht_path = os.path.join(BENCH, "runs", "templated_preds", "pred_hybrid_templated.csv")
        if os.path.exists(ht_path):
            hmap = cb_mod.load_preds(ht_path)
            if all(iid in hmap for iid, _, _ in items):
                sys_preds["hybrid_8b_templated_strict"] = {iid: hmap[iid] for iid, _, _ in items}
        det_path = os.path.join(BENCH, "runs", f"last_detail_hybrid_templated_{split}.json")
        if os.path.exists(det_path):
            det = json.load(open(det_path, encoding="utf-8"))
            if all(iid in det for iid, _, _ in items):
                sys_preds["hybrid_8b_templated_norm"] = {
                    iid: score_item_normalized(doc, sent, scl_mod.parse_json_clean(det[iid].get("raw") or ""), gold_v2, kb, cfg)[0]
                    for iid, doc, sent in items
                }

        for rn in ("s3_qwen3_0.6b_zs", "s3_qwen3_0.6b_lora", "s3_qwen3_1.7b_zs", "s3_qwen3_1.7b_lora"):
            tpath = os.path.join(FT_DIR, "runs", rn, f"{split}_templated_preds.jsonl")
            if os.path.exists(tpath):
                pmap = {}
                for line in open(tpath, encoding="utf-8"):
                    if line.strip():
                        rec = json.loads(line)
                        pmap[rec["item_id"]] = rec.get("parsed")
                if all(iid in pmap for iid, _, _ in items):
                    sys_preds[f"{rn}_templated_strict"] = {
                        iid: score_item_strict(doc, sent, pmap[iid], kb["gold"])[0]
                        for iid, doc, sent in items
                    }
                    sys_preds[f"{rn}_templated_norm"] = {
                        iid: score_item_normalized(doc, sent, pmap[iid], gold_v2, kb, cfg)[0]
                        for iid, doc, sent in items
                    }

        out[split] = {
            name: compute_metrics_for_preds(pmap, items, labels, slots, samples, didx)
            for name, pmap in sys_preds.items()
        }
        if split == "test":
            test_sys_preds = sys_preds

    if test_sys_preds:
        t_items = cbs_mod.load_items("test", "sentences_templated.csv")
        x_ids = [iid for iid, _, _ in t_items if labels[iid]["label"] == "X"]
        all_ids = [iid for iid, _, _ in t_items]
        is_strict = lambda i, v: (
            (labels[i]["label"] == "X" and v == "contradicts")
            or (labels[i]["label"] == "C" and v == "consistent")
            or (labels[i]["label"] == "D" and v == "abstain")
        )
        tpairs = []
        for rn in ("s3_qwen3_0.6b_zs", "s3_qwen3_0.6b_lora", "s3_qwen3_1.7b_zs", "s3_qwen3_1.7b_lora"):
            nk = f"{rn}_templated_norm"
            sk = f"{rn}_templated_strict"
            if nk in test_sys_preds and sk in test_sys_preds:
                tpairs.append({"a": nk, "b": sk, "test": "detect_X", **mcnemar_pair(test_sys_preds[nk], test_sys_preds[sk], x_ids, lambda i, v: v == "contradicts")})
                for ref in ("s1g_regex_glue_templated_norm", "hybrid_8b_templated_norm"):
                    if ref in test_sys_preds:
                        tpairs.append({"a": nk, "b": ref, "test": "detect_X", **mcnemar_pair(test_sys_preds[nk], test_sys_preds[ref], x_ids, lambda i, v: v == "contradicts")})
                        tpairs.append({"a": nk, "b": ref, "test": "strict_correct", **mcnemar_pair(test_sys_preds[nk], test_sys_preds[ref], all_ids, is_strict)})
        for lo, zs in (("s3_qwen3_0.6b_lora_templated_norm", "s3_qwen3_0.6b_zs_templated_norm"), ("s3_qwen3_1.7b_lora_templated_norm", "s3_qwen3_1.7b_zs_templated_norm")):
            if lo in test_sys_preds and zs in test_sys_preds:
                tpairs.append({"a": lo, "b": zs, "test": "detect_X", **mcnemar_pair(test_sys_preds[lo], test_sys_preds[zs], x_ids, lambda i, v: v == "contradicts")})
                tpairs.append({"a": lo, "b": zs, "test": "strict_correct", **mcnemar_pair(test_sys_preds[lo], test_sys_preds[zs], all_ids, is_strict)})
        out["pairs_test"] = tpairs
    return out


def run_ablation(splits=("dev", "test")):
    cfg = load_linker_config()
    kb = cbs_mod._kb()
    gold_v2 = load_gold_v2(cfg)
    labels = {r["item_id"]: r for r in cbs_mod.read_csv(os.path.join(BENCH, "labels.csv"))}
    slots = {r["item_id"]: r for r in cbs_mod.read_csv(os.path.join(BENCH, "slots.csv"))}

    report = {"splits": {}, "templated_cpu": eval_templated_cpu(cfg, gold_v2, kb)}

    for split in splits:
        items = cbs_mod.load_items(split, "sentences.csv")
        docs = sorted({d for _, d, _ in items})
        didx = {d: k for k, d in enumerate(docs)}
        samples = cb_mod.boot_resamples(len(docs))

        parsed_models = load_cached_parsed_models(split)
        split_res = {"models": {}, "pairs_test": [], "reasons_strict": {}, "reasons_norm": {}}

        # Symbolic regex_glue baselines
        s1g_strict = {iid: ph_mod.s1g(doc, sent) for iid, doc, sent in items}
        s1g_norm = {iid: run_s1g_normalized(doc, sent, gold_v2, kb, cfg) for iid, doc, sent in items}
        split_res["models"]["regex_glue"] = {
            "strict_linker": compute_metrics_for_preds(s1g_strict, items, labels, slots, samples, didx),
            "normalized_linker": compute_metrics_for_preds(s1g_norm, items, labels, slots, samples, didx),
        }

        norm_preds_by_model = {}
        strict_preds_by_model = {}
        for mname, pmap in parsed_models.items():
            sp_preds, np_preds = {}, {}
            r_strict = collections.Counter()
            r_norm = collections.Counter()
            for iid, doc, sent in items:
                p = pmap.get(iid)
                sv, sr = score_item_strict(doc, sent, p, kb["gold"])
                nv, nr = score_item_normalized(doc, sent, p, gold_v2, kb, cfg)
                sp_preds[iid] = sv
                np_preds[iid] = nv
                if sv == "abstain":
                    r_strict[sr] += 1
                if nv == "abstain":
                    r_norm[nr] += 1
            strict_preds_by_model[mname] = sp_preds
            norm_preds_by_model[mname] = np_preds
            split_res["models"][mname] = {
                "strict_linker": compute_metrics_for_preds(sp_preds, items, labels, slots, samples, didx),
                "normalized_linker": compute_metrics_for_preds(np_preds, items, labels, slots, samples, didx),
            }
            split_res["reasons_strict"][mname] = dict(r_strict)
            split_res["reasons_norm"][mname] = dict(r_norm)

        # Pairwise McNemar tests: Normalized vs Strict (same parser) and Normalized vs regex_glue
        x_ids = [iid for iid, _, _ in items if labels[iid]["label"] == "X"]
        all_ids = [iid for iid, _, _ in items]
        pairs = []
        for mname in parsed_models:
            pairs.append({
                "a": f"{mname} [Norm]",
                "b": f"{mname} [Strict]",
                "test": "detect_X",
                **mcnemar_pair(norm_preds_by_model[mname], strict_preds_by_model[mname], x_ids, lambda i, v: v == "contradicts"),
            })
            pairs.append({
                "a": f"{mname} [Norm]",
                "b": "regex_glue [Norm]",
                "test": "detect_X",
                **mcnemar_pair(norm_preds_by_model[mname], s1g_norm, x_ids, lambda i, v: v == "contradicts"),
            })
            pairs.append({
                "a": f"{mname} [Norm]",
                "b": "regex_glue [Norm]",
                "test": "strict_correct",
                **mcnemar_pair(
                    norm_preds_by_model[mname], s1g_norm, all_ids,
                    lambda i, v: (labels[i]["label"] == "X" and v == "contradicts")
                                 or (labels[i]["label"] == "C" and v == "consistent")
                                 or (labels[i]["label"] == "D" and v == "abstain"),
                ),
            })
        split_res["pairs"] = pairs
        report["splits"][split] = split_res

    os.makedirs(FT_DIR, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    write_markdown(report, OUT_MD)
    return report


def write_markdown(report, path):
    def fmt(m):
        return f"{m['k']}/{m['n']} ({100*m['rate']:.1f}% [{100*m['ci'][0]:.1f}; {100*m['ci'][1]:.1f}])"

    md = [
        "# Parser x Linker Ablation (`Strict Linker` vs. `Normalized Linker`, CPU Re-Scoring of Cached TEST Outputs)",
        "",
        "Zero GPU runs were executed; all LLM/LoRA rows re-score frozen cached JSON outputs (`scaling/` and `finetune/runs/`).",
        "",
        "## 1. TEST (n=410) — `Strict Linker` vs. `Normalized Linker`",
        "",
        "| System | Strict Recall X | Strict FAR C | Strict FA D | Strict Acc | Norm Recall X | Norm FAR C | Norm FA D | Norm Acc |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for mname, d in report["splits"]["test"]["models"].items():
        s = d["strict_linker"]
        n = d["normalized_linker"]
        md.append(
            f"| {mname} | {fmt(s['recall_x'])} | {100*s['far_c']['rate']:.1f}% | {100*s['fa_d']['rate']:.1f}% | "
            f"{s['strict']['k']}/{s['strict']['n']} ({100*s['strict']['rate']:.1f}%) | "
            f"{fmt(n['recall_x'])} | {100*n['far_c']['rate']:.1f}% | {100*n['fa_d']['rate']:.1f}% | "
            f"{n['strict']['k']}/{n['strict']['n']} ({100*n['strict']['rate']:.1f}%) |"
        )
    md += ["", "## 2. Exact McNemar Tests on TEST (`detect_X` n=160 and `strict_correct` n=410)", "",
           "| A | B | Metric | n | A only | B only | Diff | Exact p |", "|---|---|---|---|---|---|---|---|"]
    for pr in report["splits"]["test"]["pairs"]:
        md.append(f"| {pr['a']} | {pr['b']} | {pr['test']} | {pr['n']} | {pr['a_only']} | {pr['b_only']} | {100*pr['diff']:+.1f} pp | {pr['p']:.3g} |")

    md += ["", "## 3. Templated Surface Forms (`sentences_templated.csv`, TEST n=410)", "",
           "| System | Recall X | FAR C | FA D | Strict Acc |", "|---|---|---|---|---|"]
    for name, m in report["templated_cpu"]["test"].items():
        md.append(f"| {name} | {fmt(m['recall_x'])} | {100*m['far_c']['rate']:.1f}% | {100*m['fa_d']['rate']:.1f}% | {m['strict']['k']}/{m['strict']['n']} ({100*m['strict']['rate']:.1f}%) |")
    if report["templated_cpu"].get("pairs_test"):
        md += ["", "### 3b. Templated Exact McNemar Tests (TEST)", "",
               "| A | B | Metric | n | A only | B only | Diff | Exact p |", "|---|---|---|---|---|---|---|---|"]
        for pr in report["templated_cpu"]["pairs_test"]:
            md.append(f"| {pr['a']} | {pr['b']} | {pr['test']} | {pr['n']} | {pr['a_only']} | {pr['b_only']} | {100*pr['diff']:+.1f} pp | {pr['p']:.3g} |")

    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")


def run_self_test():
    cfg = load_linker_config()
    assert norm_unit_v2("мг О₂/л", cfg)[:2] == ("mass_conc", 1.0)
    assert norm_unit_v2("мг-экв/дм³", cfg)[:2] == ("equiv_conc", 1.0)
    assert norm_unit_v2("г/кг", cfg)[:2] == ("mass_fraction", 1000.0)
    assert resolve_bodies_v2("р. Шу", cl_mod.load_bodies(), cfg)
    assert is_true_inequality("Менее 1,0 мг/дм3")
    assert not is_true_inequality("Максимальная концентрация составляла до 1,3 мг/дм3.")
    assert filter_sd_values("составляла 556,9±10,9 мг/дм3", [556.9, 10.9]) == [556.9]
    print("SELF-TEST PASS: linker_v2 unit/analyte/body/inequality/SD checks passed.")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    report = run_ablation()
    print("Wrote", OUT_JSON, "and", OUT_MD)
    for mname, d in report["splits"]["test"]["models"].items():
        s, n = d["strict_linker"], d["normalized_linker"]
        print(f"TEST {mname:26s} Strict={s['recall_x']['k']}/160 ({100*s['strict']['rate']:.1f}%) -> Norm={n['recall_x']['k']}/160 ({100*n['strict']['rate']:.1f}%), FAR_C={100*n['far_c']['rate']:.1f}%, FA_D={100*n['fa_d']['rate']:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
