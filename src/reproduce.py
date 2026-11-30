"""Recompute every number in Tables I-III of the paper from the exported predictions.

Usage:  python src/reproduce.py
Writes results/tables.md and results/metrics.json, compares each value with the
number printed in the paper and exits with code 1 on any mismatch.
No GPU, no model weights and no third-party packages are needed.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)  # noqa: E731

MODELS = ["qwen3-1.7b", "qwen3-4b", "qwen2.5-7b", "qwen3-8b", "qwen3-vl-8b", "gemma3-12b", "qwen3-14b"]
QUANT = {"qwen3-1.7b": "8-bit", "qwen3-4b": "8-bit", "qwen2.5-7b": "4-bit", "qwen3-8b": "8-bit",
         "qwen3-vl-8b": "8-bit", "gemma3-12b": "4-bit", "qwen3-14b": "4-bit",
         "qwen3-4b-q4km": "4-bit", "qwen3-8b-q4km": "4-bit"}

# ---- numbers as printed in the paper (percent, one decimal; E-AURC/ECE/AUROC three decimals)
PAPER_T1 = {  # model: ((S2 rec, FAR C, FA D, unit), (S3 rec, FAR C, FA D, unit))
    "qwen3-1.7b": ((0.0, 0.0, 10.0, 0.0), (71.9, 3.1, 2.2, 75.0)),
    "qwen3-4b": ((36.9, 5.0, 6.7, 0.0), (68.8, 3.1, 0.0, 77.3)),
    "qwen2.5-7b": ((6.2, 1.2, 0.0, 0.0), (70.0, 2.5, 2.2, 84.1)),
    "qwen3-8b": ((60.0, 8.1, 16.7, 2.3), (69.4, 3.1, 0.0, 77.3)),
    "qwen3-vl-8b": ((70.0, 15.6, 2.2, 25.0), (71.2, 3.1, 0.0, 79.5)),
    "gemma3-12b": ((30.0, 1.2, 3.3, 0.0), (71.2, 3.1, 0.0, 79.5)),
    "qwen3-14b": ((62.5, 4.4, 7.8, 4.5), (73.8, 3.1, 0.0, 79.5)),
    "rules": ((56.2, 5.0, 30.0, 2.3), (78.8, 3.1, 11.1, 84.1)),
    # 4-bit copies of the 4B and 8B models (quantization control rows of Table I)
    "qwen3-4b-q4km": ((36.2, 7.5, 10.0, 2.3), (69.4, 3.1, 0.0, 75.0)),
    "qwen3-8b-q4km": ((58.1, 7.5, 25.6, 2.3), (68.1, 2.5, 0.0, 75.0)),
}
# Table III column "Delta Rec X": recall difference to the Qwen3-VL-8B parser, points [95 % CI]
PAPER_T3_DELTA = {
    "finetune/pred_s3_qwen3_0.6b_zs": (-18.1, -26.9, -8.5),
    "finetune/pred_s3_qwen3_0.6b_lora": (-1.2, -7.4, 3.9),
    "finetune/pred_s3_qwen3_1.7b_zs": (3.1, -3.1, 9.9),
    "finetune/pred_s3_qwen3_1.7b_lora": (-1.9, -16.2, 8.7),
    "finetune/pred_s3_qwen3_1.7b_lora_25": (-4.4, -18.1, 6.5),
    "finetune/pred_s3_qwen3_1.7b_lora_nodist": (-0.6, -15.7, 10.5),
    "frozen/pred_regex_glue": (7.5, 0.7, 14.6),
}
PAPER_T2 = {  # model: (rec, lo, hi, FAR answered C, E-AURC, ECE, AUROC or None)
    "qwen3-1.7b": (0.0, 0.0, 0.0, 0.0, 0.233, 0.493, None),
    "qwen3-4b": (20.0, 7.7, 34.2, 3.6, 0.171, 0.287, 0.968),
    "qwen2.5-7b": (0.0, 0.0, 0.0, 0.0, 0.227, 0.407, 1.000),
    "qwen3-8b": (31.9, 19.8, 44.8, 5.0, 0.169, 0.217, 0.901),
    "qwen3-vl-8b": (56.9, 45.2, 69.7, 5.1, 0.059, 0.198, 0.874),
    "gemma3-12b": (10.6, 2.2, 22.2, 0.0, 0.167, 0.336, 0.946),
    "qwen3-14b": (44.4, 31.2, 58.9, 2.3, 0.104, 0.197, 0.841),
}
PAPER_T3 = {  # file stem: (label, correct parses, rec, lo, hi, FAR C, FA D, strict)
    "frozen/pred_hybrid": ("Qwen3-VL-8B, prompted", 53.2, 71.2, 54.7, 87.5, 3.1, 0.0, 76.1),
    "finetune/pred_s3_qwen3_0.6b_zs": ("Qwen3-0.6B, zero-shot", 31.9, 53.1, 38.8, 69.8, 1.9, 13.3, 61.5),
    "finetune/pred_s3_qwen3_0.6b_lora": ("Qwen3-0.6B, LoRA", 65.6, 70.0, 56.7, 84.2, 2.5, 1.1, 76.3),
    "finetune/pred_s3_qwen3_1.7b_zs": ("Qwen3-1.7B, zero-shot", 52.4, 74.4, 61.6, 87.8, 3.1, 2.2, 75.6),
    "finetune/pred_s3_qwen3_1.7b_lora": ("Qwen3-1.7B, LoRA", 69.8, 69.4, 57.3, 82.5, 1.2, 3.3, 72.9),
    "finetune/pred_s3_qwen3_1.7b_lora_25": ("Qwen3-1.7B, LoRA, 25 % data", 69.5, 66.9, 53.8, 80.0, 1.2, 2.2, 72.2),
    "finetune/pred_s3_qwen3_1.7b_lora_nodist": ("Qwen3-1.7B, LoRA, no distractors", 62.0, 70.6, 60.4, 82.7, 1.2, 6.7, 73.2),
    "frozen/pred_regex_glue": ("Regex + rules (S1g)", None, 78.8, 65.1, 91.2, 3.1, 11.1, 78.8),
}
# Table IV (real sentences, 163 in-domain items): system -> (rec %, detected, lo, hi, FAR C %, FA D %)
PAPER_T4 = {
    "s2_qwen3-vl-8b": (0.0, 0, 0.0, 0.0, 1.4, 13.8), "s2_qwen3-8b": (11.1, 3, 0.0, 23.8, 19.7, 26.2),
    "s2_qwen3-14b": (0.0, 0, 0.0, 0.0, 2.8, 9.2), "s3_qwen3-vl-8b_strict": (14.8, 4, 0.0, 25.0, 7.0, 18.5),
    "s3_qwen3-14b_strict": (22.2, 6, 0.0, 36.4, 7.0, 13.8), "s3_qwen3_0.6b_lora_strict": (29.6, 8, 8.3, 41.3, 7.0, 15.4),
    "s3_qwen3_0.6b_lora_norm": (29.6, 8, 0.0, 43.8, 1.4, 15.4), "s1g_regex_glue_strict": (22.2, 6, 0.0, 40.9, 7.0, 13.8),
}
PARSE_KEY = {"frozen/pred_hybrid": "hybrid_8b"}

checks = []


def check(name, got, want, fmt="{:.1f}"):
    g = fmt.format(got) if got is not None else "-"
    w = fmt.format(want) if want is not None else "-"
    checks.append((name, g, w, g == w))
    return g


def pct(x):
    return 100.0 * x


def pred(stem):
    return M.load_preds(P("predictions", stem + ".csv"))


def main():
    B = M.Bench(P("data", "labels.csv"), P("data", "slots.csv"), "test")
    out = {"n_items": len(B.ids), "n_docs": len(B.docs), "table1": {}, "table2": {}, "table3": {}, "text": {}}
    md = ["# Recomputed results (TEST, 410 items, 8 papers)", "",
          "Generated by `src/reproduce.py` from `predictions/`; do not edit by hand.", ""]

    # ---------------- Table I
    md += ["## Table I. TEST results by model", "",
           "| Model | Quant. | S2 Rec X | S2 FAR C | S2 FA D | S2 Unit | S3 Rec X | S3 FAR C | S3 FA D | S3 Unit |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    rows = [(m, f"scaling/preds_s2_{m}", f"scaling/preds_s3_{m}") for m in MODELS]
    # The paper reports the frozen original runs for Qwen3-VL-8B (llm_judge / hybrid).
    rows[4] = ("qwen3-vl-8b", "frozen/pred_llm_judge", "frozen/pred_hybrid")
    rows.append(("rules", "frozen/pred_regex", "frozen/pred_regex_glue"))
    for m in ("qwen3-4b", "qwen3-8b"):
        rows.append((f"{m}-q4km", f"scaling/quant_control/preds_s2_{m}-q4km", f"scaling/quant_control/preds_s3_{m}-q4km"))
    for m, s2, s3 in rows:
        cells = []
        for role, stem, want in (("S2", s2, PAPER_T1[m][0]), ("S3", s3, PAPER_T1[m][1])):
            sm = M.system_metrics(B, pred(stem))
            got = (pct(sm["recall_X"][0]), pct(sm["far_C"][0]), pct(sm["fa_D"][0]), pct(sm["unit_recall"]))
            out["table1"][f"{m}/{role}"] = {"recall_X": sm["recall_X"], "far_C": sm["far_C"],
                                            "fa_D": sm["fa_D"], "unit": sm["unit_recall"], "source": stem}
            for nm, g, w in zip(("recall_X", "far_C", "fa_D", "unit"), got, want):
                cells.append(check(f"T1 {m} {role} {nm}", g, w))
        md.append(f"| {m} | {QUANT.get(m, '-')} | " + " | ".join(cells) + " |")

    # ---------------- Table II
    hybrid = pred("frozen/pred_hybrid")
    md += ["", "## Table II. Judge gated at the verifier's coverage (TEST C+X, n = 320)", "",
           "| Judge | Rec X [CI] | FAR answered C | E-AURC | ECE | AUROC C |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        s = M.selective(B, M.read_csv(P("confidence", f"confidence_{m}.csv")), hybrid)
        w = PAPER_T2[m]
        auroc = s["auroc_C"] if s["n_false_alarms_C"] > 0 else None
        r = [check(f"T2 {m} rec", pct(s["recall_X"][0]), w[0]),
             check(f"T2 {m} rec lo", pct(s["recall_X"][1]), w[1]),
             check(f"T2 {m} rec hi", pct(s["recall_X"][2]), w[2]),
             check(f"T2 {m} far_ans", pct(s["far_answered_C"]), w[3]),
             check(f"T2 {m} e_aurc", s["e_aurc_cx"], w[4], "{:.3f}"),
             check(f"T2 {m} ece", s["ece_cx"], w[5], "{:.3f}"),
             check(f"T2 {m} auroc", auroc, w[6], "{:.3f}")]
        check(f"T2 {m} coverage", pct(s["coverage_cx"]), 71.9)
        out["table2"][m] = s
        md.append(f"| {m} | {r[0]} [{r[1]}; {r[2]}] | {r[3]} | {r[4]} | {r[5]} | {r[6]} |")

    # ---------------- Table III
    parse = {r["system"]: r for r in M.read_csv(P("pipeline_outputs", "parse_accuracy.csv"))}
    md += ["", "## Table III. Parsers inside the verifier", "",
           "| Parser | Correct parses* | Rec X [CI] | FAR C | FA D | Strict acc. |", "|---|---|---|---|---|---|"]
    for stem, (label, slots, rec, lo, hi, far, fad, strict) in PAPER_T3.items():
        sm = M.system_metrics(B, pred(stem))
        key = PARSE_KEY.get(stem, os.path.basename(stem)[5:])
        sl = 100.0 * float(parse[key]["all_core_fields_acc"]) if key in parse else None
        r = [check(f"T3 {label} parses", sl, slots),
             check(f"T3 {label} rec", pct(sm["recall_X"][0]), rec),
             check(f"T3 {label} lo", pct(sm["recall_X"][1]), lo),
             check(f"T3 {label} hi", pct(sm["recall_X"][2]), hi),
             check(f"T3 {label} far", pct(sm["far_C"][0]), far),
             check(f"T3 {label} fa_d", pct(sm["fa_D"][0]), fad),
             check(f"T3 {label} strict", pct(sm["strict"][0]), strict)]
        out["table3"][stem] = sm
        if stem in PAPER_T3_DELTA:
            d = M.paired_diff(B, pred(stem), pred("frozen/pred_hybrid"), B.cls("X"),
                              lambda p, i: int(p[i] == "contradicts"))
            for nm, g, w in zip(("delta", "delta lo", "delta hi"), d, PAPER_T3_DELTA[stem]):
                check(f"T3 {label} {nm}", pct(g), w)
            out["table3"][stem + "/delta_recall_vs_8b"] = d
        md.append(f"| {label} | {r[0]} | {r[1]} [{r[2]}; {r[3]}] | {r[4]} | {r[5]} | {r[6]} |")
    md.append("")
    md.append("*Correct parses are taken from the pipeline output `pipeline_outputs/parse_accuracy.csv` "
              "(field-level comparison needs the knowledge-base lexicons); all other columns are recomputed here.")

    # ---------------- numbers quoted in the text
    md += ["", "## Paired tests quoted in the text", "", "| Comparison | Test | A only | B only | p |", "|---|---|---|---|---|"]
    D = B.cls("D")

    def fa_d_pair(pa, pb):
        a = sum(1 for i in D if pa[i] == "contradicts" and pb[i] != "contradicts")
        b = sum(1 for i in D if pb[i] == "contradicts" and pa[i] != "contradicts")
        return {"n": len(D), "a_only": a, "b_only": b, "p": M.mcnemar_exact(a, b)}

    lora, zs, glue = pred("finetune/pred_s3_qwen3_0.6b_lora"), pred("finetune/pred_s3_qwen3_0.6b_zs"), pred("frozen/pred_regex_glue")
    judge = pred("frozen/pred_llm_judge")
    text = [
        ("Regex+rules vs 8B verifier", "detect_X", M.paired(B, glue, hybrid, "detect_X"), 0.0018, "{:.4f}"),
        ("0.6B LoRA vs 8B verifier", "detect_X", M.paired(B, lora, hybrid, "detect_X"), 0.85, "{:.2f}"),
        ("0.6B LoRA vs 8B verifier", "false_alarm_C_or_D", M.paired(B, lora, hybrid, "false_alarm_C_or_D"), 1.0, "{:.1f}"),
        ("0.6B zero-shot vs 0.6B LoRA", "false_alarm_D", fa_d_pair(zs, lora), 9.8e-4, "{:.1e}"),
        ("Regex+rules vs 0.6B LoRA", "false_alarm_D", fa_d_pair(glue, lora), 3.9e-3, "{:.1e}"),
        ("VL-8B judge vs 8B verifier", "false_alarm_C_or_D", M.paired(B, judge, hybrid, "false_alarm_C_or_D"), 1.0e-5, "{:.1e}"),
    ]
    for name, test, r, want, fmt in text:
        g = check(f"text {name} {test}", r["p"], want, fmt)
        out["text"][f"{name} / {test}"] = r
        md.append(f"| {name} | {test} | {r['a_only']} | {r['b_only']} | {g} |")
    vl = out["table2"]["qwen3-vl-8b"]["vs_hybrid_x"]
    g = check("text VL-8B gated vs verifier on shared X", vl["p"], 1.4e-4, "{:.1e}")
    md.append(f"| VL-8B gated judge vs 8B verifier | shared X | {vl['judge_only']} | {vl['hybrid_only']} | {g} |")

    # quantization control: identical S3 verdicts 8-bit vs 4-bit
    for m, want in (("qwen3-4b", 99.0), ("qwen3-8b", 97.3)):
        a, b = pred(f"scaling/preds_s3_{m}"), pred(f"scaling/quant_control/preds_s3_{m}-q4km")
        agree = 100.0 * sum(a[i] == b[i] for i in B.ids) / len(B.ids)
        check(f"text S3 8-bit vs 4-bit agreement {m}", agree, want)
        out["text"][f"quant agreement {m}"] = agree

    # ---------------- Table IV: real sentences (author labels; 'unsure' excluded; in-domain papers only)
    real = [x for x in M.read_csv(P("data", "real_sentences.csv"))
            if x["claim_scope"] == "hydrochem_claim" and x["in_kb_domain"] == "1" and x["author_label"] != "unsure"]
    rdocs = sorted({x["doc_id"] for x in real})
    ridx = {d: k for k, d in enumerate(rdocs)}
    rsamples = M.boot_resamples(len(rdocs))
    md += ["", f"## Table IV. Real sentences (n = {len(real)}, {len(rdocs)} papers)", "",
           "| System | Rec X (detected) [CI] | FAR C | FA D |", "|---|---|---|---|"]

    def rate(items, p):
        acc = [[0, 0] for _ in rdocs]
        for x in items:
            acc[ridx[x["doc_id"]]][0] += int(p[x["claim_id"]] == "contradicts")
            acc[ridx[x["doc_id"]]][1] += 1
        return M.cluster_ci([tuple(a) for a in acc], rsamples), sum(a for a, _ in acc)

    for k, w in PAPER_T4.items():
        p = M.read_csv(P("predictions", "real", f"pred_{k}.csv"))
        p = {x["claim_id"]: x["verdict"] for x in p}
        (rx, lo, hi), kx = rate([x for x in real if x["author_label"] == "contradicts"], p)
        (fc, _, _), _ = rate([x for x in real if x["author_label"] == "consistent"], p)
        (fd, _, _), _ = rate([x for x in real if x["author_label"] == "abstain"], p)
        c = [check(f"T4 {k} {n}", g, v) for n, g, v in
             zip(("rec", "detected", "lo", "hi", "far_c", "fa_d"), (pct(rx), kx, pct(lo), pct(hi), pct(fc), pct(fd)), w)]
        out.setdefault("table4", {})[k] = {"recall_X": [rx, lo, hi], "detected": kx, "far_C": fc, "fa_D": fd}
        md.append(f"| {k} | {c[0]} ({kx}) [{c[2]}; {c[3]}] | {c[4]} | {c[5]} |")

    # ---------------- report
    bad = [c for c in checks if not c[3]]
    md += ["", f"## Check against the paper: {len(checks) - len(bad)}/{len(checks)} values match", ""]
    for name, g, w, ok in bad:
        md.append(f"- MISMATCH {name}: recomputed {g}, paper {w}")
    os.makedirs(P("results"), exist_ok=True)
    with open(P("results", "tables.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    with open(P("results", "metrics.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True)
    print(f"{len(checks) - len(bad)}/{len(checks)} values match the paper -> results/tables.md")
    for name, g, w, _ in bad:
        print(f"  MISMATCH {name}: recomputed {g}, paper {w}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
