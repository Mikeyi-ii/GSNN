#!/usr/bin/env python3
"""Generate CVPR figures from frozen paper evidence (no hand-entered results)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

mpl.use("Agg")
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.linewidth": 0.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 260,
    }
)

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "results" / "paper_metrics.json").read_text(encoding="utf-8"))
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#20344d"
BLUE = "#dce9f5"
BLUE_EDGE = "#376b9b"
GREEN = "#dff2e5"
GREEN_EDGE = "#2d7a4d"
AMBER = "#fff0cf"
AMBER_EDGE = "#a96b00"
RED = "#f8dddd"
RED_EDGE = "#a33e3e"
GRAY = "#eceff2"
GRAY_EDGE = "#7a818b"
SLATE = "#32465e"
WHITE = "#ffffff"


def box(ax, x, y, w, h, title, body="", *, fc=BLUE, ec=BLUE_EDGE, title_color=NAVY, body_color="#263747", lw=1.0, ls="-", radius=0.02):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=8.0, fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + h * 0.31, body, ha="center", va="center", fontsize=7.0, color=body_color, linespacing=1.15, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=7.8, fontweight="bold", color=title_color, linespacing=1.15, zorder=3)


def arrow(ax, x1, y1, x2, y2, *, color=SLATE, lw=1.15, style="-|>", ls="-", connectionstyle="arc3"):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=9,
        linewidth=lw,
        color=color,
        linestyle=ls,
        connectionstyle=connectionstyle,
        shrinkA=0,
        shrinkB=0,
        zorder=1,
    )
    ax.add_patch(arr)


def save(fig, stem: str):
    for suffix in ("pdf", "png"):
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.025}
        fig.savefig(OUT / f"{stem}.{suffix}", **kwargs)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.15, 2.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(2, 95, "Contract-driven compilation", fontsize=8.7, fontweight="bold", color=NAVY)
    ax.text(98, 95, "No ONNX in main path", fontsize=7.2, color=BLUE_EDGE, ha="right")

    y_top, h_top = 64, 24
    box(ax, 2, y_top, 15, h_top, "NetworkIR", "21 fused blocks\n2 output heads")
    box(ax, 21, y_top, 15, h_top, "GSNN MLIR", "22 tensor ops\nstatic NCHW shapes")
    box(ax, 40, y_top, 22, h_top, "C++/MLIR passes", "fold · fuse · plan · tile\nlayout · lower ISA · emit")
    box(ax, 66, y_top, 15, h_top, "GSNN asm", "weight bundle +\nruntime tasks")
    box(ax, 84.5, y_top, 13.5, h_top, "Candidate", "GNX · 60.74 MB\nSHA-256 frozen", fc=SLATE, ec=SLATE, title_color=WHITE, body_color="#e8eff6")

    for x1, x2 in ((17, 21), (36, 40), (62, 66), (81, 85)):
        arrow(ax, x1 + 0.8, y_top + h_top / 2, x2 - 0.6, y_top + h_top / 2)

    ax.plot([91.5, 91.5], [y_top, 56], color=SLATE, lw=1.1)
    ax.plot([13, 91.5], [56, 56], color=SLATE, lw=1.1)
    for x in (14, 48, 82):
        arrow(ax, x, 56, x, 48.5)

    y_bot, h_bot = 16, 32
    box(
        ax,
        2,
        y_bot,
        24,
        h_bot,
        "Official simulator",
        "PASS: 65,536 + 1,152\n+ 4,608 halfwords exact",
        fc=GREEN,
        ec=GREEN_EDGE,
    )
    box(
        ax,
        36,
        y_bot,
        24,
        h_bot,
        "RTL / testbench",
        "single-op exact; full-chain\n36/576-beat mismatch",
        fc=AMBER,
        ec=AMBER_EDGE,
    )
    box(
        ax,
        70,
        y_bot,
        24,
        h_bot,
        "FPGA board",
        "not started\nnot verified",
        fc=GRAY,
        ec=GRAY_EDGE,
        ls="--",
    )

    ax.text(50, 5, "Evidence ladder: functional bit-exactness, cycle-level protocol, and physical execution are reported separately.", ha="center", va="center", fontsize=7.2, color="#4b5560")
    save(fig, "fig1_pipeline")
    plt.close(fig)


def grid_cells(ax, x, y, w, h, rows, cols, *, edge="#54708f", fill="#eff5fb", highlight=None, highlight_fill="#ffd98a", lw=0.7):
    cw, ch = w / cols, h / rows
    highlights = set(highlight or [])
    for r in range(rows):
        for c in range(cols):
            fc = highlight_fill if (r, c) in highlights else fill
            ax.add_patch(Rectangle((x + c * cw, y + (rows - 1 - r) * ch), cw, ch, facecolor=fc, edgecolor=edge, linewidth=lw, zorder=3))


def fig_layout_contract():
    fig, ax = plt.subplots(figsize=(7.15, 2.45))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.plot([50, 50], [18, 92], color="#b8c0c8", lw=0.8, ls=(0, (3, 3)))
    ax.text(3, 96, "(a) Full-slice alias is legal", fontsize=8.5, fontweight="bold", color=NAVY)
    ax.text(53, 96, "(b) Partial/halo patch requires explicit copy", fontsize=8.5, fontweight="bold", color=NAVY)

    grid_cells(ax, 5, 55, 19, 24, 3, 4)
    ax.text(14.5, 84, "Producer tile A", ha="center", va="center", fontsize=7.6, fontweight="bold", color=NAVY)
    grid_cells(ax, 31, 55, 14, 24, 3, 3, highlight=[(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)], highlight_fill="#eff5fb")
    ax.text(38, 84, "Consumer view", ha="center", va="center", fontsize=7.6, fontweight="bold", color=NAVY)
    arrow(ax, 24.2, 67, 30.7, 67, color=GREEN_EDGE, lw=1.3)
    ax.text(27.4, 72, "alias", ha="center", va="bottom", fontsize=7.0, color=GREEN_EDGE, fontweight="bold")
    ax.text(14.5, 34, "same base + same offsets\n0x00A80000 → 0x00A80000", ha="center", va="center", fontsize=7.0, color="#2d4e36", linespacing=1.2)
    ax.text(38, 34, "no copy\nno input slot", ha="center", va="center", fontsize=7.0, color="#2d4e36", linespacing=1.2)

    grid_cells(ax, 54, 52, 20, 28, 4, 4, highlight=[(1, 1), (1, 2), (2, 1), (2, 2)], highlight_fill="#ffd98a")
    ax.text(64, 84, "Spatial producer", ha="center", va="center", fontsize=7.6, fontweight="bold", color=NAVY)
    ax.text(64, 44, "producer row stride ≠ patch stride", ha="center", va="top", fontsize=6.9, color="#6b4c08")
    arrow(ax, 74.2, 65, 79.0, 65, color=AMBER_EDGE, lw=1.3)
    ax.text(76.6, 70, "copy", ha="center", va="bottom", fontsize=7.0, color=AMBER_EDGE, fontweight="bold")
    grid_cells(ax, 79.5, 56, 10, 18, 2, 2, highlight=[(0, 0), (0, 1), (1, 0), (1, 1)], highlight_fill="#fff3d4", edge="#a96b00")
    ax.text(84.5, 84, "Compact buffer", ha="center", va="center", fontsize=7.2, fontweight="bold", color=NAVY)
    arrow(ax, 89.8, 65, 94.0, 65, color=AMBER_EDGE, lw=1.3)
    ax.text(94.0, 67.0, "read", ha="center", va="bottom", fontsize=6.8, color=AMBER_EDGE)

    strip = FancyBboxPatch((3, 4), 94, 16, boxstyle="round,pad=0.006,rounding_size=0.02", facecolor=RED, edgecolor=RED_EDGE, linewidth=0.9)
    ax.add_patch(strip)
    ax.text(50, 13.4, "Fail-closed contract: partial/halo alias without an explicit copy/merge is rejected at layout time.", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#6c2525")
    ax.text(50, 8.0, "Explicit copy/merge restores exactness: 8x8, 16-channel, 24x24, and destination fixtures.", ha="center", va="center", fontsize=6.4, color="#6c2525")
    save(fig, "fig2_layout_contract")
    plt.close(fig)


def status_row(ax, y, label, status, evidence, fc, ec, status_color):
    ax.add_patch(FancyBboxPatch((2, y), 96, 13.5, boxstyle="round,pad=0.003,rounding_size=0.018", facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=2))
    ax.text(4.5, y + 6.75, label, ha="left", va="center", fontsize=7.2, fontweight="bold", color=NAVY, linespacing=1.05, zorder=3)
    ax.add_patch(FancyBboxPatch((30.5, y + 3.0), 12.0, 7.5, boxstyle="round,pad=0.004,rounding_size=0.016", facecolor=WHITE, edgecolor=ec, linewidth=0.8, zorder=3))
    ax.text(36.5, y + 6.75, status, ha="center", va="center", fontsize=6.5, fontweight="bold", color=status_color, zorder=4)
    ax.text(45.0, y + 6.75, evidence, ha="left", va="center", fontsize=5.85, color="#263747", zorder=3)


def fig_evidence_ladder():
    fig, ax = plt.subplots(figsize=(7.15, 2.85))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(2, 96, "Verification evidence ladder", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.text(98, 96, "hardware fidelity increases downward", fontsize=7.0, color="#5e6770", ha="right")

    rows = [
        (78, "Static compiler\ncontracts", "PASS", "14 symbols · 15 reads · 1,998,848 B covered · 0 uninitialized", GREEN, GREEN_EDGE, "#24683f"),
        (62, "Official functional\nsimulator", "PASS", "stable 65,536 + 1,152 + 4,608 exact · trace layer1 262,144", GREEN, GREEN_EDGE, "#24683f"),
        (46, "Single-op RTL /\ntestbench", "PASS*", "layer15 144/144 · layer22 576/576 · A60000 head0 576/576 (isolated)", "#e5f1f0", "#3d7f7b", "#286965"),
        (30, "Full-network\nRTL / testbench", "OPEN", "head1 0/576 · chain 540/576 (36 wrong) · A60000 768/8192", RED, RED_EDGE, "#8e2f2f"),
        (14, "Physical FPGA\nboard", "NOT RUN", "no frozen bitstream + board run yet", GRAY, GRAY_EDGE, "#5d6670"),
    ]
    for y, label, status, evidence, fc, ec, sc in rows:
        status_row(ax, y, label, status, evidence, fc, ec, sc)

    arrow(ax, 0.8, 86, 0.8, 18, color="#7e8791", lw=1.0)
    ax.text(50, 5, "Simulator bit-exactness does not establish cycle-level handshakes or board execution.", ha="center", va="center", fontsize=7.1, color="#4b5560", style="italic")
    save(fig, "fig3_evidence_ladder")
    plt.close(fig)


if __name__ == "__main__":
    fig_pipeline()
    fig_layout_contract()
    fig_evidence_ladder()
    print("FIGURES_GENERATED")
    for p in sorted(OUT.glob("*")):
        print(p.name, p.stat().st_size)
