"""Metric primitives for the claim-verification benchmark.

The bootstrap, McNemar, Holm and selective-prediction functions are ported
verbatim (logic and constants) from the thesis pipeline
(pipeline/claims_bench.py, pipeline/claims_bench_selective.py) so that this
lightweight package reproduces the published numbers exactly. Standard
library only.
"""
import csv
import math
import random

BOOT_ITERS = 2000
BOOT_SEED = 20261112
VERDICTS = ("consistent", "contradicts", "abstain")
EXPECTED_VERDICT = {"C": "consistent", "X": "contradicts", "D": "abstain"}


# ------------------------------------------------------------------ I/O
def read_csv(path, delim=";"):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delim))


def load_preds(path):
    out = {}
    for r in read_csv(path):
        iid, v = r["item_id"].strip(), r["verdict"].strip()
        if v not in VERDICTS:
            raise ValueError(f"{path}: invalid verdict {v!r} for {iid}")
        if iid in out:
            raise ValueError(f"{path}: duplicate item_id {iid}")
        out[iid] = v
    return out


# ------------------------------------------------------------------ statistics
def boot_resamples(ndocs):
    rng = random.Random(BOOT_SEED)
    return [[rng.randrange(ndocs) for _ in range(ndocs)] for _ in range(BOOT_ITERS)]


def cluster_ci(per_doc, samples):
    """per_doc: [(num, den)] per document; statistic = sum(num)/sum(den).
    Percentile bootstrap over documents; resamples with den = 0 are skipped."""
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


class Bench:
    """Labels + document map for one split, with the document bootstrap samples."""

    def __init__(self, labels_csv, slots_csv, split="test"):
        self.labels = {r["item_id"]: r for r in read_csv(labels_csv)}
        slots = {r["item_id"]: r for r in read_csv(slots_csv)}
        self.ids = sorted(i for i, l in self.labels.items() if l["split"] == split)
        self.docof = {i: slots[i]["doc_id"] for i in self.ids}
        self.docs = sorted(set(self.docof.values()))
        self.didx = {d: k for k, d in enumerate(self.docs)}
        self.samples = boot_resamples(len(self.docs))

    def cls(self, c):
        return [i for i in self.ids if self.labels[i]["label"] == c]

    def per_doc(self, items, num, den=None):
        acc = [[0, 0] for _ in self.docs]
        for i in items:
            k = self.didx[self.docof[i]]
            acc[k][0] += int(num(i))
            acc[k][1] += int(den(i)) if den is not None else 1
        return [tuple(a) for a in acc]

    def ci(self, items, num, den=None):
        return cluster_ci(self.per_doc(items, num, den), self.samples)


def paired_diff(bench, pa, pb, items, flag):
    """Difference of two systems' rates on identical items, (rate_a - rate_b), with a document
    bootstrap 95 percent interval (same resamples as cluster_ci). flag(pred, item) -> 0/1."""
    acc = [[0, 0, 0] for _ in bench.docs]
    for i in items:
        k = bench.didx[bench.docof[i]]
        acc[k][0] += flag(pa, i)
        acc[k][1] += flag(pb, i)
        acc[k][2] += 1
    n = sum(c for *_, c in acc)
    est = (sum(a for a, _, _ in acc) - sum(b for _, b, _ in acc)) / n
    vals = []
    for idx in bench.samples:
        c = sum(acc[i][2] for i in idx)
        if c:
            vals.append((sum(acc[i][0] for i in idx) - sum(acc[i][1] for i in idx)) / c)
    vals.sort()
    return est, vals[int(0.025 * (len(vals) - 1))], vals[int(math.ceil(0.975 * (len(vals) - 1)))]


# ------------------------------------------------------------------ system metrics
def system_metrics(bench, p):
    """Headline metrics of one system on the bench split (as in claims_bench.score)."""
    L = bench.labels
    X, C, D = bench.cls("X"), bench.cls("C"), bench.cls("D")
    unit = [i for i in X if L[i]["mutation_type"].split("_")[0] == "unit"]
    m = {
        "n": len(bench.ids),
        "recall_X": bench.ci(X, lambda i: p[i] == "contradicts"),
        "far_C": bench.ci(C, lambda i: p[i] == "contradicts"),
        "fa_D": bench.ci(D, lambda i: p[i] == "contradicts"),
        "abstain_X": sum(p[i] == "abstain" for i in X) / len(X),
        "abstain_C": sum(p[i] == "abstain" for i in C) / len(C),
        "far_answered_C": (sum(p[i] == "contradicts" for i in C) /
                           max(1, sum(p[i] != "abstain" for i in C))),
        "unit_recall": sum(p[i] == "contradicts" for i in unit) / len(unit),
        "n_unit": len(unit),
        "strict": bench.ci(bench.ids, lambda i: p[i] == EXPECTED_VERDICT[L[i]["label"]]),
    }
    return m


def paired(bench, pa, pb, test):
    """Exact McNemar on identical items: test in {detect_X, false_alarm_C_or_D, strict_correct}."""
    L = bench.labels
    if test == "detect_X":
        sel, f = bench.cls("X"), (lambda p, i: p[i] == "contradicts")
    elif test == "false_alarm_C_or_D":
        sel, f = [i for i in bench.ids if L[i]["label"] in "CD"], (lambda p, i: p[i] == "contradicts")
    else:
        sel, f = bench.ids, (lambda p, i: p[i] == EXPECTED_VERDICT[L[i]["label"]])
    a_only = sum(1 for i in sel if f(pa, i) and not f(pb, i))
    b_only = sum(1 for i in sel if f(pb, i) and not f(pa, i))
    return {"n": len(sel), "a_only": a_only, "b_only": b_only, "p": mcnemar_exact(a_only, b_only)}


# ------------------------------------------------------------------ selective prediction (RQ2)
def _composite_score(row):
    answered = 1 if row["pred_verdict"] != "abstain" else 0
    return (answered, float(row["confidence"]), float(row["margin_lp"]))


def _compute_auroc(pairs):
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def risk_coverage(rows, err_fn):
    """Returns (curve, AURC, E-AURC) over answered rows, ordered by confidence."""
    ordered = sorted(rows, key=_composite_score, reverse=True)
    answered = [r for r in ordered if r["pred_verdict"] != "abstain"]
    n_ans = len(answered)
    if n_ans == 0:
        return [], 0.0, 0.0
    cum, risks, curve = 0, [], []
    for k, r in enumerate(answered, 1):
        cum += int(err_fn(r))
        risks.append(cum / k)
        curve.append((k / len(rows), cum / k))
    aurc = sum(risks) / n_ans
    n_err = sum(int(err_fn(r)) for r in answered)
    n_ok = n_ans - n_err
    oracle = [0.0] * n_ok + [(j - n_ok) / j for j in range(n_ok + 1, n_ans + 1)]
    return curve, aurc, max(0.0, aurc - sum(oracle) / n_ans)


def ece(rows, n_bins=10):
    exp_map = {"C": "consistent", "X": "contradicts"}
    answered = [r for r in rows if r["pred_verdict"] != "abstain"]
    out, bins = 0.0, []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        inb = [r for r in answered if float(r["confidence"]) >= lo and
               (float(r["confidence"]) < hi or (b == n_bins - 1 and float(r["confidence"]) <= hi))]
        if inb:
            conf = sum(float(r["confidence"]) for r in inb) / len(inb)
            acc = sum(r["pred_verdict"] == exp_map[r["label"]] for r in inb) / len(inb)
            out += len(inb) / len(answered) * abs(acc - conf)
            bins.append((b, len(inb), conf, acc))
    return out, bins


def selective(bench, conf_rows, hybrid):
    """Matched-coverage evaluation of a confidence-gated judge (claims_bench_selective.evaluate_all)."""
    L = bench.labels
    by_id = {r["item_id"]: r for r in conf_rows if r["split"] == "test"}
    t_rows = [by_id[i] for i in bench.ids]
    C, X = bench.cls("C"), bench.cls("X")
    hyb_ans_cx = sum(1 for i in C + X if hybrid[i] != "abstain")
    cx_rows = [r for r in t_rows if r["label"] in ("C", "X")]
    c_rows = [r for r in t_rows if r["label"] == "C"]
    top = {r["item_id"] for r in sorted(cx_rows, key=_composite_score, reverse=True)[:hyb_ans_cx]
           if r["pred_verdict"] != "abstain"}
    gated = {i: (by_id[i]["pred_verdict"] if (i in top or L[i]["label"] == "D") else "abstain")
             for i in bench.ids}
    ans_c = [i for i in C if gated[i] != "abstain"]
    rec = bench.ci(X, lambda i: gated[i] == "contradicts")
    both_x = [i for i in X if gated[i] != "abstain" and hybrid[i] != "abstain"]
    j_only = sum(1 for i in both_x if gated[i] == "contradicts" and hybrid[i] != "contradicts")
    h_only = sum(1 for i in both_x if hybrid[i] == "contradicts" and gated[i] != "contradicts")
    _, _, e_aurc = risk_coverage(cx_rows, lambda r: r["pred_verdict"] != {"C": "consistent", "X": "contradicts"}[r["label"]])
    e, _ = ece(cx_rows)
    pairs = []
    for r in c_rows:
        if r["pred_verdict"] in ("consistent", "contradicts"):
            pairs.append(((float(r["confidence"]), float(r["margin_lp"])),
                          1 if r["pred_verdict"] == "consistent" else 0))
    return {
        "coverage_cx": sum(1 for i in C + X if gated[i] != "abstain") / len(C + X),
        "recall_X": rec,
        "far_answered_C": sum(gated[i] == "contradicts" for i in ans_c) / len(ans_c) if ans_c else 0.0,
        "e_aurc_cx": e_aurc,
        "ece_cx": e,
        "auroc_C": _compute_auroc(pairs),
        "n_false_alarms_C": sum(1 for _, y in pairs if y == 0),
        "vs_hybrid_x": {"judge_only": j_only, "hybrid_only": h_only, "p": mcnemar_exact(j_only, h_only)},
    }
