"""Shared style for the paper figures (scripts 24 and 44): matplotlib settings, figure widths, the label, order
and colour of each model, panel letters and the homolog-count axis.

Sizes follow the usual two-column journal page: 89 mm (one column), 120 mm (one and a half) and 183 mm (two
columns), with 6-7 pt sans-serif text at final size. Figures are saved at exactly the requested size, as PNG and
as PDF with embedded TrueType fonts. Colours: one hue per model family (RiNALMo blues, AIDO.RNA purples), darker
for the larger model; every pair of model colours stays apart (CIELAB distance above 17) under simulated
deuteranopia, protanopia and tritanopia.
"""
import math

import matplotlib
import matplotlib.pyplot as plt

MM = 1 / 25.4
SINGLE, MID, DOUBLE = 89, 120, 183   # figure widths, mm

LABELS = {"rinalmo_micro": "RiNALMo micro", "rinalmo_mega": "RiNALMo mega", "rinalmo_giga": "RiNALMo giga",
          "rna_fm": "RNA-FM", "aido_rna_650m": "AIDO.RNA 650M", "aido_rna_1.6b": "AIDO.RNA 1.6B",
          "rna_km": "RNA-km", "ernie_rna": "ERNIE-RNA", "ernie_rna_layer0": "ERNIE-RNA pairing prior only",
          "aido_dna_300m": "AIDO.DNA 300M (DNA)"}
ORDER = list(LABELS)   # the order of models in every figure
COLORS = {"rinalmo_micro": "#9ecae1", "rinalmo_mega": "#2171b5", "rinalmo_giga": "#08306b", "rna_fm": "#d55e00",
          "aido_rna_650m": "#cc79a7", "aido_rna_1.6b": "#882255", "rna_km": "#e69f00", "ernie_rna": "#009e73",
          "ernie_rna_layer0": "0.45", "aido_dna_300m": "0.55"}
CORPUS_COLORS = {"rna_fm": COLORS["rna_fm"], "rinalmo": COLORS["rinalmo_mega"], "aido_rna": COLORS["aido_rna_1.6b"],
                 "rna_km": COLORS["rna_km"], "ernie_rna": COLORS["ernie_rna"]}
ZERO = {"color": "0.6", "lw": 0.6, "zorder": 0}   # reference line at zero


def use_style():
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 6.5,
        "axes.labelsize": 6.5, "axes.titlesize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.3,
        "legend.labelspacing": 0.35, "legend.handletextpad": 0.5,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.titlepad": 3,
        "axes.labelpad": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
        "lines.linewidth": 1.0, "lines.markersize": 3.5, "errorbar.capsize": 1.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300, "figure.dpi": 150,
    })


def figure(width_mm, height_mm, nrows=1, ncols=1, letters=False, **kw):
    """Figure of exactly this size with constrained layout; letters=True keeps a strip free for panel letters."""
    fig, axes = plt.subplots(nrows, ncols, figsize=(width_mm * MM, height_mm * MM), layout="constrained", **kw)
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=1.5 / 72, wspace=0.03, hspace=0.03)
    if letters:
        fig.suptitle(" ", fontsize=8)   # the layout keeps this line free; panel_letters writes into it
    return fig, axes


def panel_letters(fig, axes, letters):
    """Bold lowercase letters on one line above the panels, each at the left edge of its panel (axis labels
    included). Call after everything else is drawn."""
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in axes]
    y = max(b.y1 for b in boxes) + 1.5 * fig.dpi / 72
    for b, letter in zip(boxes, letters):
        fx, fy = fig.transFigure.inverted().transform((b.x0, y))
        fig.text(fx, fy, letter, fontsize=8, fontweight="bold", ha="left", va="bottom").set_in_layout(False)


def save(fig, figures, name):
    for ext in ("png", "pdf"):
        fig.savefig(figures / f"{name}.{ext}")
    plt.close(fig)


def homolog_axis(ax, top, label="Homologs in the pretraining corpus"):
    """Ticks for a log(1 + homologs) axis that reaches `top` (in log units)."""
    ticks = [t for t in [0, 10, 100, 1e3, 1e4, 1e5, 1e6] if math.log1p(t) <= top + 0.5]
    ax.set_xticks([math.log1p(t) for t in ticks])
    ax.set_xticklabels([f"{int(t)}" if t < 1e3 else f"{int(t / 1e3)}k" if t < 1e6 else "1M" for t in ticks])
    ax.set_xticks([math.log1p(1)], minor=True)
    if label:
        ax.set_xlabel(label)
