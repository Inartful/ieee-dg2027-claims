"""Result figures of the IEEE DG 2027 manuscript (variant A), drawn for print at column-pair width.

Writes docs/ieee_dg2027/fig1_scaling.{png,svg} (Fig. 2 of the paper) and
docs/ieee_dg2027/fig2_risk_coverage.{png,svg} (Fig. 3 of the paper).
Reads only stored results:
  experiment/claims_bench/scaling/results_scaling_test.json   (recall / FAR with document-bootstrap CIs)
  experiment/claims_bench/selective/risk_coverage_curves.csv  (judge risk-coverage curves)
  experiment/claims_bench/selective/reliability_bins.csv      (10-bin reliability)
  experiment/claims_bench/selective/risk_coverage.json        (verifier operating point)
Deterministic. Needs matplotlib (system Python 3.14 in this workspace).
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, "experiment", "claims_bench")
OUT = os.path.join(ROOT, "docs", "ieee_dg2027")
JUDGE, VERIF, REF = "#d55e00", "#0072b2", "#6c757d"
MODELS = [("qwen3-1.7b", "Qwen3\n1.7B"), ("qwen3-4b", "Qwen3\n4B"), ("qwen2.5-7b", "Qwen2.5\n7B*"),
          ("qwen3-8b", "Qwen3\n8B"), ("qwen3-vl-8b", "Qwen3-\nVL-8B"), ("gemma3-12b", "Gemma-3\n12B*"),
          ("qwen3-14b", "Qwen3\n14B*")]
MIN_BIN = 10  # reliability bins with fewer answers are not drawn
GATED = [("qwen3-vl-8b", "Qwen3-VL-8B", "-"), ("qwen3-14b", "Qwen3-14B", "--"), ("qwen3-8b", "Qwen3-8B", "-."),
         ("gemma3-12b", "Gemma-3-12B", ":")]
GATED_COLORS = ["#d55e00", "#cc79a7", "#e69f00", "#8c564b"]


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 10.5,
                         "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 8.6, "ytick.labelsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "vA"})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=250, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(os.path.join(OUT, name + ".svg"), bbox_inches="tight", metadata={"Date": None, "Creator": None})
    plt.close(fig)


def scaling():
    rs = json.load(open(os.path.join(B, "scaling", "results_scaling_test.json"), encoding="utf-8"))["systems"]
    # the 8B anchor is reported from its original frozen runs, as in Table I
    key = {("s2", "qwen3-vl-8b"): "llm_judge", ("s3", "qwen3-vl-8b"): "hybrid"}
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.5))
    xs = list(range(len(MODELS)))
    for ax, metric, title, ymax in ((axes[0], "recall_X", "(a) Corrupted claims detected (recall on X)", 100),
                                    (axes[1], "far_C", "(b) Correct claims flagged (false alarms on C)", 30)):
        for role, color, marker, dx, label in (("s2", JUDGE, "o", -0.12, "Direct judge $S_2$"),
                                               ("s3", VERIF, "s", 0.12, "Verifier $S_3$")):
            ys, lo, hi = [], [], []
            for m, _ in MODELS:
                d = rs[key.get((role, m), f"{role}_{m}")][metric]
                ys.append(100 * d["rate"])
                lo.append(100 * (d["rate"] - d["cluster_ci"][0]))
                hi.append(100 * (d["cluster_ci"][1] - d["rate"]))
            ax.errorbar([x + dx for x in xs], ys, yerr=[lo, hi], fmt=marker, color=color, ms=6, capsize=2.5,
                        elinewidth=1, label=label)
        if metric == "recall_X":
            g = 100 * rs["regex_glue"]["recall_X"]["rate"]
            ax.axhline(g, color=REF, ls="--", lw=1, label=f"Regex + rules $S_{{1g}}$ † ({g:.1f})")
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in MODELS])
        ax.set_ylim(0, ymax)
        ax.set_xlim(-0.5, len(MODELS) - 0.5)
        ax.set_ylabel("percent")
        ax.set_xlabel("* 4-bit; others 8-bit", fontsize=8.6, color=REF, loc="right")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color="#e4e8ee", lw=0.8)
        ax.set_axisbelow(True)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig1_scaling")


def read_semi(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))


def risk_coverage():
    curves = read_semi(os.path.join(B, "selective", "risk_coverage_curves.csv"))
    bins = read_semi(os.path.join(B, "selective", "reliability_bins.csv"))
    hb = json.load(open(os.path.join(B, "selective", "risk_coverage.json"), encoding="utf-8"))["hybrid_baseline"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 3.6))
    for (m, label, ls), col in zip(GATED, GATED_COLORS):
        pts = sorted((float(r["coverage_total"]), float(r["risk"])) for r in curves
                     if r["model_key"] == m and r["subset"] == "C_or_X")
        a.plot([100 * c for c, _ in pts], [100 * r for _, r in pts], ls=ls, color=col, lw=1.5, label=label)
    cov = 100 * hb["cov_cx"]
    # verifier risk among answered C and X: false alarms on C plus answered X not flagged as contradicts
    rs = json.load(open(os.path.join(B, "scaling", "results_scaling_test.json"), encoding="utf-8"))["systems"]
    risk = 100 * (hb["fa_c"] + hb["answered_x"] - rs["hybrid"]["recall_X"]["k"]) / hb["answered_cx"]
    a.axvline(cov, color=VERIF, lw=0.8, ls=":")
    a.plot([cov], [risk], marker="D", color=VERIF, ms=8, zorder=5, label="Verifier $S_3$")
    a.annotate(f"verifier:\n{cov:.1f}% coverage,\n{risk:.1f}% risk", (cov, risk), xytext=(cov + 4, risk + 1),
               color=VERIF, fontsize=8.6, va="bottom")
    a.set_xlim(0, 100)
    a.set_ylim(0, 45)
    a.set_xlabel("coverage of C and X items answered (%)")
    a.set_ylabel("errors among answered (%)")
    a.set_title("(a) Risk–coverage of confidence-gated judges", loc="left")
    a.legend(loc="upper left", frameon=False)
    # (b) mean confidence versus actual accuracy over all answered C and X items (count-weighted over the bins)
    names, conf, acc = [], [], []
    for m, label, _ in GATED:
        bb = [r for r in bins if r["model_key"] == m and r["count"] and int(r["count"]) > 0]
        n = sum(int(r["count"]) for r in bb)
        names.append(label)
        conf.append(100 * sum(int(r["count"]) * float(r["mean_confidence"]) for r in bb) / n)
        acc.append(100 * sum(int(r["count"]) * float(r["accuracy"]) for r in bb) / n)
    ys = list(range(len(names)))[::-1]
    b.barh([y + 0.18 for y in ys], conf, height=0.34, color="#f2b38a", label="mean confidence")
    b.barh([y - 0.18 for y in ys], acc, height=0.34, color=JUDGE, label="actual accuracy")
    for y, c_, a_ in zip(ys, conf, acc):
        b.text(c_ + 1, y + 0.18, f"{c_:.0f}", va="center", fontsize=8.6)
        b.text(a_ + 1, y - 0.18, f"{a_:.0f}", va="center", fontsize=8.6)
    b.set_yticks(ys)
    b.set_yticklabels(names)
    b.set_xlim(0, 110)
    b.set_xticks([0, 20, 40, 60, 80, 100])
    b.set_xlabel("percent of answered C and X items")
    b.set_title("(b) Judges are more confident than accurate", loc="left")
    b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, frameon=False)
    a.grid(color="#e4e8ee", lw=0.8)
    b.grid(axis="x", color="#e4e8ee", lw=0.8)
    for ax in (a, b):
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig2_risk_coverage")


def main():
    style()
    scaling()
    risk_coverage()
    print("wrote fig1_scaling and fig2_risk_coverage to", OUT)


if __name__ == "__main__":
    main()
