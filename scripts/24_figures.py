"""Figures for the paper, from committed results (scripts 19 and 23) and script 19's analysis tables.

Usage: python scripts/24_figures.py   (environment-extra.yml)

Writes to paths.figures_dir, each as .png and .pdf, styled by rnalm_exposure.figure_style:
  exposure_slopes     main exposure slope per model (F1 per 10x homologs) with 95% CI; filled marker =
                      within-family permutation p < 0.05; ERNIE-RNA also with its APC-off readout (open square)
  exposure_curves     GAMM curve of the exposure effect per model (script 23), log scale, with +-2 SE bands
  exposure_cloud_<m>  every test sequence's F1 against homologs, per model, with the median per count bin
  size_gain_by_family how much the larger model's F1 advantage grows with exposure within each family (slope of
                      the per-sequence F1 difference on log_homologs), against the family's mean exposure; RiNALMo
                      giga vs micro and AIDO.RNA 1.6B vs 650M; families with at least min_family_size sequences
"""
import json
import math

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

from rnalm_exposure.config import load_config, repo_path  # noqa: E402
from rnalm_exposure.figure_style import (COLORS, DOUBLE, LABELS, ORDER, SINGLE, ZERO, figure,  # noqa: E402
                                         homolog_axis, save, use_style)

LN10 = math.log(10)


def main():
    use_style()
    config = load_config()
    results, figures = repo_path(config["paths"]["results_dir"]), repo_path(config["paths"]["figures_dir"])
    figures.mkdir(parents=True, exist_ok=True)
    analysis = json.loads((results / "19_analysis_real.json").read_text())["models"]
    shape = json.loads((results / "23_shape_checks.json").read_text())
    models = [m for m in ORDER if m in analysis]
    cap = config["analysis"]["max_length"]   # such a model is shown on its sequences up to that length, as fitted
    labels = {m: LABELS[m] + (f" (≤{cap[m]} nt)" if m in cap else "") for m in models}

    # one row per model (main fit, with its permutation p); ERNIE-RNA also gets its APC-off readout, the only
    # readout that changes its slope (a sensitivity fit: no permutation, drawn as an open square)
    rows = []
    for m in models:
        rows.append((labels[m], analysis[m]["main"]["terms"]["log_homologs"],
                     analysis[m]["main"]["permutation"]["log_homologs"]["p"], COLORS[m]))
        if m == "ernie_rna" and "readout_apc_off" in analysis[m]:
            rows.append((LABELS[m] + ", APC off", analysis[m]["readout_apc_off"]["terms"]["log_homologs"], None,
                         COLORS[m]))
    fig, ax = figure(SINGLE, 12 + 5.6 * len(rows))
    for i, (label, t, p, color) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([t["ci_low"] * LN10, t["ci_high"] * LN10], [y, y], color=color, lw=1.2, solid_capstyle="butt")
        filled = p is not None and p < 0.05
        ax.plot(t["estimate"] * LN10, y, "s" if p is None else "o", ms=4.5, color=color,
                mfc=color if filled else "white", mew=1.1)
    ax.axvline(0, **ZERO)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("F1 change per 10-fold increase\nin homologs (95% CI)")
    key = {"color": "0.3", "ls": "none", "ms": 4.5, "mew": 1.1}
    ax.legend(handles=[Line2D([], [], marker="o", mfc="0.3", label="permutation P < 0.05", **key),
                       Line2D([], [], marker="o", mfc="white", label="permutation P ≥ 0.05", **key),
                       Line2D([], [], marker="s", mfc="white", label="APC-off readout", **key)],
              loc="upper right")
    save(fig, figures, "exposure_slopes")

    n_rows = math.ceil(len(models) / 3)
    fig, axes = figure(DOUBLE, 8 + 46 * n_rows, n_rows, 3, sharey=True, squeeze=False)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    for ax, m in zip(axes.flat, models):
        c = pd.DataFrame(shape[m]["gamm"]["curve"])
        x = np.log1p(c["homologs"])
        ax.fill_between(x, c["gain"] - 2 * c["se"], c["gain"] + 2 * c["se"], color=COLORS[m], alpha=0.2, lw=0)
        ax.plot(x, c["gain"], color=COLORS[m], lw=1.2)
        ax.axhline(0, **ZERO)
        ax.set_title(labels[m])
        homolog_axis(ax, x.max(), label=None)
    fig.supxlabel("Homologs in the pretraining corpus", fontsize=6.5)
    fig.supylabel("F1 change relative to 0 homologs", fontsize=6.5)
    save(fig, figures, "exposure_curves")

    table_dir = repo_path(config["paths"]["processed_dir"]) / "analysis" / "real"
    edges = config["analysis"]["shape_checks"]["bins"]
    for m in models:
        d = pd.read_csv(table_dir / f"{m}.tsv", sep="\t")
        if m in cap:
            d = d[d["length"] <= cap[m]].reset_index(drop=True)
        n = np.round(np.expm1(d["log_homologs"]))
        fig, ax = figure(61, 48)   # three panels across a two-column page
        ax.scatter(d["log_homologs"], d["f1_primary"], s=1.2, color="0.6", alpha=0.3, lw=0)
        for lo, hi in zip(edges, edges[1:] + [math.inf]):
            k = (n >= lo) & (n < hi)
            if k.sum() < 20:
                continue
            x = math.log1p(lo) if hi - lo == 1 else math.log1p(math.sqrt(max(lo, 1) * min(hi - 1, n[k].max())))
            q1, med, q3 = np.quantile(d["f1_primary"][k], [0.25, 0.5, 0.75])
            ax.plot([x, x], [q1, q3], color="tab:blue", lw=1.2, solid_capstyle="butt")
            ax.plot(x, med, "o", color="tab:blue", ms=3.5)
        homolog_axis(ax, d["log_homologs"].max())
        ax.set_ylabel("F1")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(labels[m])
        save(fig, figures, f"exposure_cloud_{m}")

    pairs = [("rinalmo_micro", "rinalmo_giga"), ("aido_rna_650m", "aido_rna_1.6b")]
    fams = pd.read_csv(results / "15_families.tsv", sep="\t").dropna(subset=["family"])
    names = dict(zip(fams["family"], fams["family_name"]))   # Rfam accession -> name
    min_n = config["analysis"]["shape_checks"]["min_family_size"]
    fig, axes = figure(DOUBLE, 72, 1, 2, sharey=True)
    for ax, (small, big) in zip(axes, pairs):
        if small not in models or big not in models:
            continue
        a = pd.read_csv(table_dir / f"{small}.tsv", sep="\t").set_index("seq_id")
        b = pd.read_csv(table_dir / f"{big}.tsv", sep="\t").set_index("seq_id")
        d = a[["family", "log_homologs"]].assign(gain=b["f1_primary"] - a["f1_primary"])
        rows = []
        for fam, g in d.groupby("family"):
            if len(g) >= min_n and g["log_homologs"].std() > 0:
                rows.append((fam, len(g), g["log_homologs"].mean(), np.polyfit(g["log_homologs"], g["gain"], 1)[0]))
        f = pd.DataFrame(rows, columns=["family", "n", "mean_exposure", "slope"])
        ax.scatter(f["mean_exposure"], f["slope"] * LN10, s=2 + f["n"] / 12, color=COLORS[big], alpha=0.55, lw=0)
        # the five largest families, each labelled below and just right of its point, on its own row with the
        # leftmost lowest, so that no label or leader line crosses another
        for k, (_, r) in enumerate(f.nlargest(5, "n").sort_values("mean_exposure").iterrows()):
            ax.annotate(names.get(r["family"], r["family"]), (r["mean_exposure"], r["slope"] * LN10), fontsize=6,
                        xytext=(r["mean_exposure"], -0.62 + 0.09 * k), va="center",
                        textcoords=offset_copy(ax.transData, fig, x=8, units="points"),
                        arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.5, "shrinkA": 1, "shrinkB": 0,
                                    "relpos": (0, 0.5)})
        ax.axhline(0, **ZERO)
        homolog_axis(ax, f["mean_exposure"].max(), label="Family mean exposure (homologs in the pretraining corpus)")
        ax.set_title(f"{LABELS[big]} minus {LABELS[small]}")
    axes[0].set_ylabel("Slope of the F1 difference\nper 10-fold increase in homologs")
    save(fig, figures, "size_gain_by_family")


if __name__ == "__main__":
    main()
