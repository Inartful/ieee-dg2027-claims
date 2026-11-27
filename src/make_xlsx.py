"""Build results/Research_Experiments.xlsx from the exported predictions.

Usage:  python src/make_xlsx.py [out_dir]   (needs openpyxl; run src/reproduce.py first; default out_dir results/)

Sheets
  README            what is where
  Items_TEST        one row per TEST item: class, corruption type, paper, verdict of every system
  Results           comparative table; every count and rate is an Excel formula over Items_TEST
                    (COUNTIFS); bootstrap intervals are values from src/metrics.py
  Paired_tests      exact McNemar tests as formulas (SUMPRODUCT + BINOMDIST)
  Selective         judge gated at the verifier's coverage (values from src/metrics.py)
  Parse_accuracy    field-level parser accuracy (pipeline output)
  Cost              model size, quantization, trainable parameters, training time
Also writes results/xlsx_checks.csv: cells whose recalculated value must equal the paper.
"""
import csv
import json
import os
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)  # noqa: E731
MODELS = ["qwen3-1.7b", "qwen3-4b", "qwen2.5-7b", "qwen3-8b", "qwen3-vl-8b", "gemma3-12b", "qwen3-14b"]
N_ITEMS = 410
HEAD = Font(bold=True)
FILL = PatternFill("solid", fgColor="DDEBF7")
MAIN = PatternFill("solid", fgColor="FFF2CC")

# system key -> (column label, role, predictions file stem, cost note)
SYSTEMS = [("S1_regex", "Regex extractor (S1) †", "rules", "frozen/pred_regex"),
           ("S1g_regex_rules", "Regex + DEV rules (S1g) †", "rules", "frozen/pred_regex_glue")]
for m in MODELS:
    SYSTEMS.append((f"S2_{m}", f"Judge {m}", "judge",
                    "frozen/pred_llm_judge" if m == "qwen3-vl-8b" else f"scaling/preds_s2_{m}"))
for m in MODELS:
    SYSTEMS.append((f"S3_{m}", f"Verifier, parser {m}", "verifier",
                    "frozen/pred_hybrid" if m == "qwen3-vl-8b" else f"scaling/preds_s3_{m}"))
for r in ["0.6b_zs", "0.6b_lora", "1.7b_zs", "1.7b_lora", "1.7b_lora_25", "1.7b_lora_50", "1.7b_lora_nodist"]:
    SYSTEMS.append((f"S3_qwen3_{r}", f"Verifier, parser Qwen3-{r} (PyTorch)", "verifier-ft",
                    f"finetune/pred_s3_qwen3_{r}"))


def header(ws, row, values, fill=FILL):
    for j, v in enumerate(values, 1):
        c = ws.cell(row=row, column=j, value=v)
        c.font, c.fill = HEAD, fill
        c.alignment = Alignment(wrap_text=True, vertical="top")


def widths(ws, ws_widths):
    for j, w in enumerate(ws_widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w


def main():
    met = json.load(open(P("results", "metrics.json"), encoding="utf-8"))
    B = M.Bench(P("data", "labels.csv"), P("data", "slots.csv"), "test")
    L = B.labels
    preds = {k: M.load_preds(P("predictions", stem + ".csv")) for k, _, _, stem in SYSTEMS}
    wb = Workbook()
    checks = []

    # ---------------- README
    ws = wb.active
    ws.title = "README"
    lines = [
        "Research_Experiments.xlsx — LLM judges vs. neuro-symbolic verification of numeric claims (IEEE DG 2027)",
        "",
        "Data: TEST split of the benchmark, 410 claims from 8 papers (160 consistent C, 160 corrupted X, 90 out-of-scope distractors D).",
        "Items_TEST: verdict of every system for every item (real model outputs, not edited).",
        "Results: counts and rates are Excel formulas (COUNTIFS) over Items_TEST; bootstrap 95% CIs (2,000 resamples of papers, seed 20261112) are values computed by src/metrics.py.",
        "Paired_tests: exact McNemar p = MIN(1, 2*BINOMDIST(MIN(b,c), b+c, 0.5, TRUE)) computed by formulas.",
        "Selective: judges gated by verdict-token confidence at the verifier's coverage (71.9% of C+X); values from src/metrics.py.",
        "Main metrics: recall on X (share of corrupted claims flagged 'contradicts') and false alarms on C and D.",
        "† Rule baselines are reference points: their dictionary was developed on the whole corpus, including TEST papers.",
        "Verifier rows marked (PyTorch) ran in bfloat16 with PyTorch; all other model rows ran with llama.cpp (GGUF).",
        "Source repository: src/reproduce.py recomputes every number of the paper's tables (185/185 match).",
    ]
    for i, t in enumerate(lines, 1):
        ws.cell(row=i, column=1, value=t).font = HEAD if i == 1 else Font()
    ws.column_dimensions["A"].width = 150

    # ---------------- Items_TEST
    wi = wb.create_sheet("Items_TEST")
    cols = ["item_id", "paper", "class", "corruption", "slot_kind"] + [k for k, *_ in SYSTEMS]
    header(wi, 1, cols)
    for r, i in enumerate(B.ids, 2):
        mt = L[i]["mutation_type"].split("_")[0] if L[i]["label"] == "X" else ""
        row = [i, B.docof[i], L[i]["label"], mt, L[i]["slot_kind"]] + [preds[k][i] for k, *_ in SYSTEMS]
        for j, v in enumerate(row, 1):
            wi.cell(row=r, column=j, value=v)
    wi.freeze_panes = "F2"
    widths(wi, [11, 7, 6, 12, 16] + [14] * len(SYSTEMS))
    last = N_ITEMS + 1
    rng = lambda col: f"Items_TEST!${col}$2:${col}${last}"  # noqa: E731
    CLS, MUT = rng("C"), rng("D")
    syscol = {k: get_column_letter(6 + j) for j, (k, *_) in enumerate(SYSTEMS)}

    # ---------------- Results
    wr = wb.create_sheet("Results")
    hdr = ["System", "Role", "Dataset", "n X", "X flagged", "Recall X (MAIN)", "CI low", "CI high",
           "n C", "C flagged", "FAR C (MAIN)", "n D", "D flagged", "False alarms D", "Unit slips flagged",
           "n unit slips", "Unit-slip recall", "Strict correct", "Strict accuracy", "Abstain X", "Abstain C"]
    header(wr, 1, hdr)
    for c in (6, 11):
        wr.cell(row=1, column=c).fill = MAIN
    for r, (k, label, role, stem) in enumerate(SYSTEMS, 2):
        col = rng(syscol[k])
        ci = M.system_metrics(B, preds[k])["recall_X"]
        f = {
            "A": label, "B": role, "C": "TEST: 410 claims, 8 papers",
            "D": f'=COUNTIF({CLS},"X")',
            "E": f'=COUNTIFS({CLS},"X",{col},"contradicts")',
            "F": f"=E{r}/D{r}", "G": round(ci[1], 4), "H": round(ci[2], 4),
            "I": f'=COUNTIF({CLS},"C")',
            "J": f'=COUNTIFS({CLS},"C",{col},"contradicts")',
            "K": f"=J{r}/I{r}",
            "L": f'=COUNTIF({CLS},"D")',
            "M": f'=COUNTIFS({CLS},"D",{col},"contradicts")',
            "N": f"=M{r}/L{r}",
            "O": f'=COUNTIFS({MUT},"unit",{col},"contradicts")',
            "P": f'=COUNTIF({MUT},"unit")',
            "Q": f"=O{r}/P{r}",
            "R": (f'=COUNTIFS({CLS},"C",{col},"consistent")+COUNTIFS({CLS},"X",{col},"contradicts")'
                  f'+COUNTIFS({CLS},"D",{col},"abstain")'),
            "S": f"=R{r}/{N_ITEMS}",
            "T": f'=COUNTIFS({CLS},"X",{col},"abstain")/D{r}',
            "U": f'=COUNTIFS({CLS},"C",{col},"abstain")/I{r}',
        }
        for c, v in f.items():
            wr[f"{c}{r}"] = v
        for c in "FGHKNQSTU":
            wr[f"{c}{r}"].number_format = "0.0%"
        sm = M.system_metrics(B, preds[k])
        checks += [("Results", f"F{r}", round(sm["recall_X"][0], 6)), ("Results", f"K{r}", round(sm["far_C"][0], 6)),
                   ("Results", f"N{r}", round(sm["fa_D"][0], 6)), ("Results", f"S{r}", round(sm["strict"][0], 6))]
    widths(wr, [38, 11, 24] + [10] * 18)
    wr.freeze_panes = "B2"
    note_r = len(SYSTEMS) + 3
    wr.cell(row=note_r, column=1, value="Formulas count verdicts in Items_TEST. CI low/high: 95% bootstrap over papers "
            "(2,000 resamples, seed 20261112), values from src/metrics.py. † reference point (dictionary built on the whole corpus).")

    # ---------------- Paired tests
    wp = wb.create_sheet("Paired_tests")
    header(wp, 1, ["Comparison A vs B", "Items", "A only (b)", "B only (c)", "Exact McNemar p", "Paper section"])
    pairs = [("S1g_regex_rules", "S3_qwen3-vl-8b", "X", "IV-A"),
             ("S2_qwen3-vl-8b", "S3_qwen3-vl-8b", "CD", "IV-A"),
             ("S3_qwen3_0.6b_lora", "S3_qwen3-vl-8b", "X", "IV-C"),
             ("S3_qwen3_0.6b_lora", "S3_qwen3-vl-8b", "CD", "IV-C"),
             ("S3_qwen3_0.6b_zs", "S3_qwen3_0.6b_lora", "D", "IV-C"),
             ("S1g_regex_rules", "S3_qwen3_0.6b_lora", "D", "IV-C")]
    names = {"X": "corrupted X: flagged", "CD": "C and D: false alarm", "D": "distractors D: false alarm"}
    for r, (a, b, sel, sec) in enumerate(pairs, 2):
        A, Bc = rng(syscol[a]), rng(syscol[b])
        if sel == "CD":
            mask = f'(({CLS}="C")+({CLS}="D"))'
        else:
            mask = f'({CLS}="{sel}")'
        wp[f"A{r}"] = f"{a} vs {b}"
        wp[f"B{r}"] = names[sel]
        wp[f"C{r}"] = f'=SUMPRODUCT({mask}*({A}="contradicts")*({Bc}<>"contradicts"))'
        wp[f"D{r}"] = f'=SUMPRODUCT({mask}*({Bc}="contradicts")*({A}<>"contradicts"))'
        wp[f"E{r}"] = f"=IF(C{r}+D{r}=0,1,MIN(1,2*BINOMDIST(MIN(C{r},D{r}),C{r}+D{r},0.5,TRUE)))"
        wp[f"E{r}"].number_format = "0.00E+00"
        wp[f"F{r}"] = sec
        sel_ids = [i for i in B.ids if (L[i]["label"] in "CD" if sel == "CD" else L[i]["label"] == sel)]
        pa, pb = preds[a], preds[b]
        bb = sum(1 for i in sel_ids if pa[i] == "contradicts" and pb[i] != "contradicts")
        cc = sum(1 for i in sel_ids if pb[i] == "contradicts" and pa[i] != "contradicts")
        checks.append(("Paired_tests", f"E{r}", float(f"{M.mcnemar_exact(bb, cc):.6g}")))
    widths(wp, [48, 26, 12, 12, 16, 14])

    # ---------------- Selective
    wsel = wb.create_sheet("Selective")
    header(wsel, 1, ["Judge", "Coverage C+X", "Recall X", "CI low", "CI high", "FAR among answered C",
                     "E-AURC", "ECE (10 bins)", "AUROC on C", "False alarms on C (base)"])
    for r, m in enumerate(MODELS, 2):
        s = met["table2"][m]
        vals = [m, s["coverage_cx"], s["recall_X"][0], s["recall_X"][1], s["recall_X"][2], s["far_answered_C"],
                s["e_aurc_cx"], s["ece_cx"], s["auroc_C"] if s["n_false_alarms_C"] else None, s["n_false_alarms_C"]]
        for j, v in enumerate(vals, 1):
            c = wsel.cell(row=r, column=j, value=round(v, 6) if isinstance(v, float) else v)
            if j in (2, 3, 4, 5, 6):
                c.number_format = "0.0%"
    wsel.cell(row=len(MODELS) + 3, column=1, value="Verifier S3 (Qwen3-VL-8B) at the same coverage: recall 71.2%, FAR among answered C 4.4%. "
              "Values computed by src/metrics.py (selective)." )
    widths(wsel, [16, 14, 10, 10, 10, 20, 10, 12, 12, 22])

    # ---------------- Parse accuracy
    wpa = wb.create_sheet("Parse_accuracy")
    rows = M.read_csv(P("pipeline_outputs", "parse_accuracy.csv"))
    header(wpa, 1, list(rows[0].keys()))
    for r, row in enumerate(rows, 2):
        for j, (k, v) in enumerate(row.items(), 1):
            c = wpa.cell(row=r, column=j, value=float(v) if k != "system" else v)
            if k not in ("system", "n"):
                c.number_format = "0.0%"
    widths(wpa, [30] + [14] * (len(rows[0]) - 1))

    # ---------------- Cost
    wc = wb.create_sheet("Cost")
    header(wc, 1, ["Model", "Family", "Parameters (B)", "Quantization", "GGUF size (GB)", "Role", "Inference stack"])
    r = 2
    for row in M.read_csv(P("configs", "models.csv")):
        wc.append([row["model_key"], row["family"], float(row["params_b"]), row["quant"],
                   round(int(row["size_bytes"]) / 1e9, 2), "judge and parser", "llama.cpp b12282, RTX 4060 Ti 16 GB"])
        r += 1
    r += 1
    wc.cell(row=r, column=1, value="LoRA fine-tuning").font = HEAD
    r += 1
    header(wc, r, ["Run", "Base model", "Trainable parameters", "Total parameters", "Trainable share",
                   "Training time (h)", "Train / val examples"])
    cfg = json.load(open(P("configs", "finetune", "config.json"), encoding="utf-8"))
    for run in ("s3_qwen3_0.6b_lora", "s3_qwen3_1.7b_lora"):
        c = cfg[run]
        r += 1
        vals = [run, os.path.basename(c["model_dir"]), c["trainable_params"], c["total_params"],
                f"=C{r}/D{r}", f"={c['elapsed_s']}/3600", f"{c['n_train']} / {c['n_val']}"]
        for j, v in enumerate(vals, 1):
            cell = wc.cell(row=r, column=j, value=v)
        wc.cell(row=r, column=5).number_format = "0.00%"
        wc.cell(row=r, column=6).number_format = "0.00"
    widths(wc, [24, 14, 18, 18, 16, 18, 36])

    out_dir = sys.argv[1] if len(sys.argv) > 1 else P("results")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "Research_Experiments.xlsx")
    wb.save(out)
    with open(os.path.join(out_dir, "xlsx_checks.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "cell", "expected"])
        w.writerows(checks)
    print(f"wrote {out} ({len(SYSTEMS)} systems, {len(checks)} formula checks)")


if __name__ == "__main__":
    main()
