#!/usr/bin/env python3
"""Generate the board-validated GSNN paper figures."""
from __future__ import annotations
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

mpl.use("Agg")
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 260,
})

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#20344d"
BLUE = "#dce9f5"
BLUE_E = "#376b9b"
GREEN = "#dff2e5"
GREEN_E = "#2d7a4d"
AMBER = "#fff0cf"
AMBER_E = "#a96b00"
GRAY = "#eceff2"
GRAY_E = "#7a818b"
SLATE = "#32465e"
WHITE = "#ffffff"
BODY = "#263747"

def box(ax, x, y, w, h, title, body="", fc=BLUE, ec=BLUE_E, title_size=7.3, body_size=5.9, bold=True, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.018",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))
    if body:
        ax.text(x+w/2, y+h*0.63, title, ha="center", va="center", fontsize=title_size,
                fontweight="bold" if bold else "normal", color=NAVY, zorder=3)
        ax.text(x+w/2, y+h*0.28, body, ha="center", va="center", fontsize=body_size,
                color=BODY, linespacing=1.12, zorder=3)
    else:
        ax.text(x+w/2, y+h/2, title, ha="center", va="center", fontsize=title_size,
                fontweight="bold" if bold else "normal", color=NAVY, zorder=3)

def arrow(ax, x1, y1, x2, y2, color=SLATE, lw=0.95, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=7,
                                 linewidth=lw, color=color, zorder=1, shrinkA=0, shrinkB=0))

def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 3.15))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.text(2, 96, "GSNN template-aware compilation and board deployment pipeline", fontsize=8.2, fontweight="bold", color=NAVY)

    # Input row
    box(ax, 2, 79, 28, 12, "MLIR network structure", "topology, shapes, two YOLO heads", title_size=7.0, body_size=5.7)
    box(ax, 36, 79, 28, 12, "Caffe weights", "conv, bias, BN, Scale parameters", title_size=7.0, body_size=5.7)
    box(ax, 70, 79, 28, 12, "Manifest / demo contract", "DDR heads, output order, loader", title_size=7.0, body_size=5.7)

    # Compiler row 1
    box(ax, 2, 59, 21.5, 12, "Frontend parsing", "MLIR + Caffe + manifest", title_size=6.7, body_size=5.4)
    box(ax, 26.3, 59, 21.5, 12, "Unified Block IR", "op, shape, weights, head", title_size=6.7, body_size=5.4)
    box(ax, 50.6, 59, 21.5, 12, "Fusion + BN folding", "Conv-BN-Scale-ReLU; epsilon fix", fc=GREEN, ec=GREEN_E, title_size=6.7, body_size=5.2)
    box(ax, 74.9, 59, 21.5, 12, "Layout + head plan", "addresses, alignment, heads", title_size=6.5, body_size=5.4)

    # Compiler row 2
    box(ax, 2, 37, 29, 12, "Template mapping", "conv / pool / upsample / concat", fc=AMBER, ec=AMBER_E, title_size=7.0, body_size=5.5)
    box(ax, 35.5, 37, 29, 12, "Resource binding", "input / filter / post / output", fc=AMBER, ec=AMBER_E, title_size=7.0, body_size=5.5)
    box(ax, 69, 37, 29, 12, "Assembly + deployment", "tables, symbols, bundles, metadata", title_size=6.8, body_size=5.4)

    # Output row
    out_y = 18; out_h = 10
    outs = [
        ("JSON IR", "lowered graph"),
        ("GSNN ASM", "4-engine tables"),
        ("Weights", "packed params"),
        ("Bundles", "memory / expect"),
        ("Deployment", "loader + manifest"),
    ]
    xs = [2, 21.5, 41, 60.5, 80]
    for x, (t, b) in zip(xs, outs):
        box(ax, x, out_y, 17.5, out_h, t, b, fc=GRAY, ec=GRAY_E, title_size=6.6, body_size=5.0)

    # Board row band
    ax.add_patch(FancyBboxPatch((2, 2), 96, 11, boxstyle="round,pad=0.003,rounding_size=0.02",
                                facecolor="#f4f7fb", edgecolor="#9fb2c7", linewidth=0.8, zorder=2))
    ax.text(4.2, 7.5, "Board deployment", ha="left", va="center", fontsize=6.8, fontweight="bold", color=NAVY)
    ax.text(24, 7.5, "GSNN runtime  ->  dual YOLO heads (8x8x18, 16x16x18, FP16)  ->  CPU decode/NMS  ->  vehicle demo",
            ha="left", va="center", fontsize=5.5, color=BODY)

    # Arrows: inputs to compiler
    for x in (16, 50, 84):
        arrow(ax, x, 79, x, 73.2)
    # Row 1 left-to-right
    for x1, x2 in ((23.5, 26.3), (47.8, 50.6), (72.1, 74.9)):
        arrow(ax, x1, 65, x2, 65)
    # Wrap from row 1 to row 2
    arrow(ax, 85.6, 59, 85.6, 54)
    arrow(ax, 85.6, 54, 16.5, 54)
    arrow(ax, 16.5, 54, 16.5, 49.2)
    # Row 2 left-to-right
    for x1, x2 in ((31, 35.5), (64.5, 69)):
        arrow(ax, x1, 43, x2, 43)
    # Row 2 down to artifacts
    arrow(ax, 83.5, 37, 91, 28.2)
    for x in (10.8, 30.3, 49.8, 69.3, 88.8):
        arrow(ax, x, 18, x, 13.4)

    fig.savefig(OUT/"fig1_architecture.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT/"fig1_architecture.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

def fig_bn_convergence():
    labels = ["Before $\\epsilon$ fix\n(8/26 exact)", "After $\\epsilon=10^{-5}$\n(17/26 exact)"]
    match = [0.99565652, 0.99999101]
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(3.2, 1.95))
    ax.bar(x, match, color=[GRAY_E, GREEN_E], width=0.55, edgecolor=["#5d6670", GREEN_E])
    ax.set_ylim(0.99, 1.002)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=5.8)
    ax.set_ylabel("Element match rate", fontsize=6.2); ax.tick_params(labelsize=5.5)
    for i, v in enumerate(match):
        ax.text(i, v + 0.0010, f"{v:.6f}", ha="center", va="bottom", fontsize=5.8, color=NAVY)
    ax.set_title("BN-folding convergence over 26 parameter blocks", fontsize=6.8, color=NAVY)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT/"fig3_bn_convergence.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT/"fig3_bn_convergence.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

if __name__ == "__main__":
    fig_architecture()
    fig_bn_convergence()
    print("GENERATED", OUT)
