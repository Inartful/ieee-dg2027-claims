"""Architecture diagram for the IEEE DG 2027 variant-A manuscript.

Writes docs/ieee_dg2027/fig0_architecture.{png,svg}. Deterministic; re-running
overwrites the same files (no timestamps embedded).
Run with any Python that has matplotlib (system Python 3.14 in this workspace).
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

    # Inputs
    box(ax, 0.0, 0.56, 0.12, 0.18, "Claim sentence $x$\n(Russian,\nlabel-blind)", fc="white", bold=True)
    box(ax, 0.0, 0.18, 0.12, 0.24, "Gold tables $T_d$\ncells with\nprovenance\n(paper, table,\nrow, column)",
        fc="white", bold=True)

    # Lane S2: direct judge
    ax.text(0.16, 0.945, "$S_2$: direct LLM judge (baseline)", fontsize=8.5, style="italic")
    box(ax, 0.16, 0.78, 0.24, 0.14, "LLM judge (1.7B-14B)\nsentence + linearised tables\n+ frozen checklist")
    box(ax, 0.44, 0.78, 0.22, 0.14, "Confidence gate (RQ2)\n$s(x)=\\max(p_{cons},p_{contra})\\geq\\tau$", fc=BLUE)

    # Lane S3: proposed verifier
    ax.text(0.16, 0.655, "$S_3$: neuro-symbolic verifier (proposed)", fontsize=8.5, style="italic",
            color=NEWEDGE)
    box(ax, 0.16, 0.42, 0.13, 0.21, "Parser LLM\n(sees no table)\nprompted 0.6B-14B\nor LoRA 0.6B (RQ3)",
        fc=NEW, ec=NEWEDGE, lw=1.5)
    box(ax, 0.315, 0.42, 0.14, 0.21, "Claim tuple $\\hat c$\nanalyte, values,\nunit, kind,\nwater body, site,\nyears, flags",
        fc="white")
    box(ax, 0.48, 0.42, 0.13, 0.21, "Symbolic linker\nontology id,\nunit conversion,\ncell selection $M$")
    box(ax, 0.635, 0.42, 0.13, 0.21, "Scope checks\nnorm, citation,\nother object, year\n$\\Rightarrow$ abstain",
        fc=NEW, ec=NEWEDGE, lw=1.5)
    box(ax, 0.79, 0.42, 0.10, 0.21, "Value check\n$|v_c-v'|$\n$\\leq\\epsilon(v_c)$")

    # Lane S1: rules
    ax.text(0.16, 0.255, "$S_1$ / $S_{1g}$: rule-based baselines", fontsize=8.5, style="italic")
    box(ax, 0.16, 0.08, 0.29, 0.15, "Regex extractor\n(50-substance dictionary,\nnorm / citation / year filters)")

    # Output
    box(ax, 0.915, 0.36, 0.085, 0.33, "Verdict\nconsistent\ncontradicts\nabstain\n+ matched\ncell",
        fc="white", bold=True)

    # Claim -> three lanes
    line(ax, [(0.12, 0.65), (0.14, 0.65)])
    line(ax, [(0.14, 0.155), (0.14, 0.85)])
    arrow(ax, 0.14, 0.85, 0.16, 0.85)
    arrow(ax, 0.14, 0.525, 0.16, 0.525)
    arrow(ax, 0.14, 0.155, 0.16, 0.155)
    # Tables -> judge (top route) and -> linker (bottom route), dashed
    line(ax, [(0.12, 0.38), (0.13, 0.38), (0.13, 0.995), (0.37, 0.995)], ls="--")
    arrow(ax, 0.37, 0.995, 0.37, 0.92, ls="--")
    line(ax, [(0.12, 0.30), (0.545, 0.30)], ls="--")
    arrow(ax, 0.545, 0.30, 0.545, 0.42, ls="--")
    # S2 chain
    arrow(ax, 0.40, 0.85, 0.44, 0.85)
    line(ax, [(0.66, 0.85), (0.957, 0.85)])
    arrow(ax, 0.957, 0.85, 0.957, 0.69)
    # S3 chain
    for x0, x1 in [(0.29, 0.315), (0.455, 0.48), (0.61, 0.635), (0.765, 0.79), (0.89, 0.915)]:
        arrow(ax, x0, 0.525, x1, 0.525)
    # S1 -> linker
    line(ax, [(0.45, 0.155), (0.575, 0.155)])
    arrow(ax, 0.575, 0.155, 0.575, 0.42)

    ax.text(0.16, 0.015, "Orange: proposed components (small fine-tuned parser; symbolic scope checks with "
            "abstention).  Blue: selective-prediction control for the judge.  Dashed: gold tables.",
            fontsize=8, color="#495057")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT + ".png", dpi=250, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(OUT + ".svg", bbox_inches="tight", metadata={"Date": None, "Creator": None})
    print("wrote", OUT + ".png", OUT + ".svg")


if __name__ == "__main__":
    main()
