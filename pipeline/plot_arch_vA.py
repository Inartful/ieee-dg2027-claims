"""Architecture diagram for the IEEE DG 2027 variant-A manuscript.

Writes docs/ieee_dg2027/fig0_architecture.{png,svg}. Deterministic; re-running
overwrites the same files (no timestamps embedded). All three lanes share one
column grid, so boxes and arrows line up.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "ieee_dg2027", "fig0_architecture")

GREY = "#e9ecef"
BLUE = "#d6e6f5"
NEW = "#ffe8cc"
EDGE = "#343a40"
NEWEDGE = "#d9480f"


def box(ax, x, y, w, h, text, fc=GREY, ec=EDGE, lw=1.0, fs=8.3, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.008",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=EDGE, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10,
                                 color=color, lw=0.9, linestyle=ls, shrinkA=0, shrinkB=0))


def line(ax, pts, color=EDGE, ls="-"):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=0.9, linestyle=ls)


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["svg.hashsalt"] = "vA"
    fig, ax = plt.subplots(figsize=(12.0, 4.4))
    ax.set_xlim(-0.005, 1.005)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # one column grid for all lanes: five columns of width W with gap G; verdict on the right
    W, G, X0 = 0.125, 0.022, 0.165
    col = [X0 + k * (W + G) for k in range(5)]
    span2 = 2 * W + G  # a box spanning two columns
    R2, R3, R1 = (0.78, 0.14), (0.42, 0.21), (0.08, 0.14)  # (y, height) of the S2, S3, S1 rows
    c2, c3, c1 = R2[0] + R2[1] / 2, R3[0] + R3[1] / 2, R1[0] + R1[1] / 2
    VX, VW = col[4] + W + 0.025, 0.085
    vx = VX + VW / 2

    # inputs, centred on the S3 row and on the S1 row
    box(ax, 0.008, c3 - 0.09, 0.127, 0.18, "Claim sentence $x$\n(Russian,\nlabel-blind)", fc="white", bold=True)
    box(ax, 0.008, c1 - 0.07, 0.127, 0.25, "Gold tables $T_d$\ncells with\nprovenance\n(paper, table,\nrow, column)",
        fc="white", bold=True)

    # lane S2: direct judge
    ax.text(col[0], R2[0] + R2[1] + 0.025, "$S_2$: direct LLM judge (baseline)", fontsize=8.5, style="italic")
    box(ax, col[0], R2[0], span2, R2[1], "LLM judge (1.7B-14B)\nsentence + linearised tables\n+ frozen checklist")
    box(ax, col[2], R2[0], span2, R2[1], "Confidence gate (RQ2)\n$s(x)=\\max(p_{cons},p_{contra})\\geq\\tau$", fc=BLUE)

    # lane S3: proposed verifier
    ax.text(col[0], R3[0] + R3[1] + 0.025, "$S_3$: neuro-symbolic verifier (proposed)", fontsize=8.5, style="italic",
            color=NEWEDGE)
    texts = ["Parser LLM\n(sees no table)\nprompted 0.6B-14B\nor LoRA 0.6B (RQ3)",
             "Claim tuple $\\hat c$\nanalyte, values,\nunit, kind,\nwater body, site,\nyears, flags",
             "Symbolic linker\nontology id,\nunit conversion,\ncell selection $M$",
             "Scope checks\nnorm, citation,\nother object, year\n$\\Rightarrow$ abstain",
             "Value check\n$|v_c-v'|\\leq\\epsilon(v_c)$"]
    styles = [dict(fc=NEW, ec=NEWEDGE, lw=1.5), dict(fc="white"), {}, dict(fc=NEW, ec=NEWEDGE, lw=1.5), {}]
    for x, tx, st in zip(col, texts, styles):
        box(ax, x, R3[0], W, R3[1], tx, **st)

    # lane S1: rules
    ax.text(col[0], R1[0] + R1[1] + 0.025, "$S_1$ / $S_{1g}$: rule-based baselines", fontsize=8.5, style="italic")
    box(ax, col[0], R1[0], span2, R1[1], "Regex extractor\n(50-substance dictionary,\nnorm / citation / year filters)")

    # output
    box(ax, VX, R3[0] - 0.06, VW, R3[1] + 0.12, "Verdict\nconsistent\ncontradicts\nabstain\n+ matched\ncell",
        fc="white", bold=True)

    # claim -> one bus -> three lanes
    bus = 0.15
    line(ax, [(0.135, c3), (bus, c3)])
    line(ax, [(bus, c1), (bus, c2)])
    for y in (c2, c3, c1):
        arrow(ax, bus, y, col[0], y)
    # gold tables (dashed): to the judge over the top, to the linker below the S3 row
    top = 0.985
    xj = col[0] + span2 * 0.85
    line(ax, [(0.008, c1 + 0.12), (-0.002, c1 + 0.12), (-0.002, top), (xj, top)], ls="--")
    arrow(ax, xj, top, xj, R2[0] + R2[1], ls="--")
    yd = R3[0] - 0.06
    xd = col[2] + W * 0.3
    line(ax, [(0.0715, c1 + 0.18), (0.0715, yd), (xd, yd)], ls="--")
    arrow(ax, xd, yd, xd, R3[0], ls="--")
    # S2 chain -> verdict
    arrow(ax, col[1] + W, c2, col[2], c2)
    line(ax, [(col[3] + W, c2), (vx, c2)])
    arrow(ax, vx, c2, vx, R3[0] + R3[1] + 0.06)
    # S3 chain
    for k in range(4):
        arrow(ax, col[k] + W, c3, col[k + 1], c3)
    arrow(ax, col[4] + W, c3, VX, c3)
    # S1 -> linker, entering right of the dashed table input
    xr = col[2] + W * 0.7
    line(ax, [(col[1] + W, c1), (xr, c1)])
    arrow(ax, xr, c1, xr, R3[0])

    ax.text(0.02, 0.005, "Orange: proposed components (small fine-tuned parser; symbolic scope checks with abstention).  "
            "Blue: selective-prediction control for the judge.  Dashed: gold tables.", fontsize=7.6, color="#495057")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT + ".png", dpi=250, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(OUT + ".svg", bbox_inches="tight", metadata={"Date": None, "Creator": None})
    print("wrote", OUT + ".png", OUT + ".svg")


if __name__ == "__main__":
    main()
