"""Figures for the training experiment and the recovery tests, from committed results.

Usage: python scripts/44_experiment_figures.py   (environment-extra.yml)

Writes to paths.figures_dir, each as .png and .pdf, styled by rnalm_exposure.figure_style:
  training_effect     b: own-set minus other-set F1 by injected epoch (script 29), 95% CI, with the own-set and
                      other-set models against the replay-only model (seed 0, script 40) as open markers;
                      top axis: RiNALMo's median dose multiple. c: per-pair estimate at the last epoch
                      (own minus other per sequence, mean over seeds, family mean, the two sides of a pair
                      weighted equally, as script 29)
  training_dose       a: gain against mean times-seen dose per checkpoint (RiNALMo, script 40) with the
                      observational slope through the origin; b: probe on every head (script 39, refit at each
                      checkpoint) against the frozen head (script 29) at the first and last epoch; c: within-family
                      gain against within-family homolog-count dose at the last epoch (both centred per family,
                      binned into deciles of the dose)
  recovery            a: masked-letter loss, unseen minus seen (script 32); b: by identity of the unseen
                      sequence's closest corpus hit; c: by RiNALMo cluster size (script 33); d: exact-span rate
                      seen and unseen by span length (script 36)
  ernie_rna_prior     ERNIE-RNA (script 41): own-set minus other-set precision, recall and F1 of the frozen head by
                      epoch, primary (a) and APC off (b), 95% CI; in a, also F1 of the alternative head (map 10
                      head 5, primary readout, script 49); c: correlation of the frozen head's map with the
                      pairing prior by checkpoint (mean over families; own-set, other-set and replay-only models)
  training_design     a: the crossover design (counts from script 26 and the config)
  corpus_lengths      length distribution of each built corpus (script 46) on a log axis, with the published
                      description of each corpus: RhoFold+'s length quartiles and maximum for RNA-FM, the stated
                      length limits for the others; last panel: all corpora as cumulative distributions
  alternative_head    mean F1 of the head chosen on the high-exposure half of the selection pool minus that of the
                      frozen head, by homolog bin, per model (scripts 25, 18 and 13)
"""
import json
from collections import defaultdict

import matplotlib
import matplotlib.patches
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from rnalm_exposure.config import load_config, repo_path  # noqa: E402
from rnalm_exposure.figure_style import (COLORS, CORPUS_COLORS, DOUBLE, LABELS, MID, MM, ORDER, ZERO,  # noqa: E402
                                         figure, panel_letters, save, use_style)
from rnalm_exposure.pair_balance import read_tsv, scores  # noqa: E402

TRAINED = {m: LABELS[m] for m in ORDER if m in ("rinalmo_micro", "rinalmo_mega", "rna_fm", "ernie_rna")}
RECOVERY = {m: LABELS[m] for m in ORDER if m in ("rinalmo_micro", "rinalmo_mega", "rinalmo_giga", "rna_fm",
                                                 "aido_rna_650m", "aido_rna_1.6b", "aido_dna_300m")}
KEY = {"color": "0.3", "ls": "none"}   # legend entries that explain a marker shape, in neutral grey


def two_lines(label):
    """Model name on two lines, for tick labels under narrow groups."""
    return label.replace(" ", "\n", 1)


def dose_block(d):
    """Script 40's output for one model; a model with assumed epoch counts gives the first count's block
    (entries on the homolog-count scale and the replay-only contrasts do not depend on it)."""
    return next(iter(d["by_assumed_pretraining_epochs"].values())) if "by_assumed_pretraining_epochs" in d else d


def errbar(ax, x, s, **kw):
    kw = {"elinewidth": 0.8, "capthick": 0.8, **kw}
    ax.errorbar(x, s["estimate"], yerr=[[s["estimate"] - s["ci_low"]], [s["ci_high"] - s["estimate"]]], **kw)


def per_sequence_gain(results, key, eval_rows, seeds, epoch):
    a = [scores(results, key, f"A_s{sd}_e{epoch}", "eval") for sd in seeds]
    b = [scores(results, key, f"B_s{sd}_e{epoch}", "eval") for sd in seeds]
    return {r["seq_id"]: float(np.mean([(x[r["seq_id"]] - y[r["seq_id"]]) * (1 if r["set"] == "A" else -1)
                                        for x, y in zip(a, b)])) for r in eval_rows}


def main():
    use_style()
    config = load_config()
    results, figures = repo_path(config["paths"]["results_dir"]), repo_path(config["paths"]["figures_dir"])
    figures.mkdir(parents=True, exist_ok=True)
    exp = config["training_experiment"]
    seeds, epochs = exp["training"]["seeds"], sorted(exp["training"]["checkpoints_at_epochs"])
    last = epochs[-1]
    eval_rows = read_tsv(results / "26_eval_sequences.tsv")
    assign = {r["family"]: r for r in read_tsv(results / "26_assignment.tsv")}
    t29 = {k: json.loads((results / f"29_training_analysis_{k}.json").read_text()) for k in TRAINED}
    t40 = {k: dose_block(json.loads((results / f"40_dose_response_{k}.json").read_text())) for k in TRAINED}
    t39 = {k: json.loads((results / f"39_probe_analysis_{k}.json").read_text()) for k in TRAINED}

    # training_effect
    fig, (ax, bx) = figure(DOUBLE, 70, 1, 2, letters=True, gridspec_kw={"width_ratios": [1.45, 1]})
    off = np.linspace(-0.18, 0.18, len(TRAINED))
    for o, (k, lab) in zip(off, TRAINED.items()):
        for i, e in enumerate(epochs):
            errbar(ax, i + o, t29[k]["by_checkpoint"][str(e)], fmt="o", color=COLORS[k], ms=4,
                   label=lab if i == 0 else None)
            for name, mk in (("own_minus_replay_only_s0", "^"), ("zero_dose_other_minus_replay_only_s0", "v")):
                ax.plot(i + o + 0.05, t40[k][name][str(e)]["estimate"], mk, mfc="none", color=COLORS[k], ms=3.2,
                        mew=0.7)
    ax.axhline(0, **ZERO)
    ax.set_xticks(range(len(epochs)))
    ax.set_xticklabels([str(e) for e in epochs])
    ax.set_xlabel("Injected epochs")
    ax.set_ylabel("F1, own set minus other set")
    top = ax.secondary_xaxis("top")
    top.set_xticks(range(len(epochs)))
    top.set_xticklabels([f"{t40['rinalmo_mega']['dose_multiple'][str(e)]['median']:.1f}×" for e in epochs])
    top.set_xlabel("Median RiNALMo dose multiple (injected / pretraining presentations)")
    ax.plot([], [], "^", mfc="none", mew=0.7, label="own set minus replay only", **KEY)
    ax.plot([], [], "v", mfc="none", mew=0.7, label="other set minus replay only", **KEY)
    ax.legend(loc="upper left")
    for j, (k, lab) in enumerate(TRAINED.items()):
        g = per_sequence_gain(results, k, eval_rows, seeds, last)
        fam = defaultdict(list)
        for r in eval_rows:
            fam[r["family"]].append(g[r["seq_id"]])
        sides = defaultdict(lambda: defaultdict(list))
        for f, v in fam.items():
            sides[assign[f]["pair"]][assign[f]["set"]].append(np.mean(v))
        pairs = sorted(p for p, s in sides.items() if len(s) == 2)
        vals = [(np.mean(sides[p]["A"]) + np.mean(sides[p]["B"])) / 2 for p in pairs]
        bx.scatter(np.full(len(vals), j) + np.random.default_rng(j).uniform(-0.15, 0.15, len(vals)), vals,
                   s=7, color=COLORS[k], alpha=0.8, lw=0)
        bx.plot([j - 0.25, j + 0.25], [np.mean(vals)] * 2, color="k", lw=1)
    bx.axhline(0, **ZERO)
    bx.set_xticks(range(len(TRAINED)))
    bx.set_xticklabels([two_lines(v) for v in TRAINED.values()])
    bx.set_ylabel(f"F1, own set minus other set, per pair (epoch {last})")
    panel_letters(fig, (ax, bx), "bc")   # panel a of the paper figure is the design schematic
    save(fig, figures, "training_effect")

    # training_dose
    fig, (ax, bx, cx) = figure(DOUBLE, 62, 1, 3, letters=True)
    for k in ("rinalmo_micro", "rinalmo_mega"):
        pc = t40[k]["per_checkpoint"]
        xs = [pc[str(e)]["mean_dose_times_seen"] for e in epochs]
        for x, e in zip(xs, epochs):
            errbar(ax, x, pc[str(e)]["gain"], fmt="o", color=COLORS[k])
        obs = t40[k]["observational_comparison"]["times_seen"]["observational"]["estimate"]
        xx = np.linspace(0, max(xs) * 1.05, 20)
        ax.plot(xx, obs * xx, "--", color=COLORS[k], lw=0.8)
        ax.plot([], [], "o", color=COLORS[k], label=TRAINED[k])
    ax.plot([], [], "--", color="0.3", lw=0.8, label="observational slope")
    ax.axhline(0, **ZERO)
    ax.set_xlabel("Mean added dose, times-seen scale (ln units)")
    ax.set_ylabel("F1, own set minus other set")
    ax.legend(loc="upper left", handlelength=2.4)
    for j, k in enumerate(TRAINED):
        for i, e in enumerate((epochs[0], last)):
            x = j + (i - 0.5) * 0.4
            errbar(bx, x - 0.07, t29[k]["by_checkpoint"][str(e)], fmt="o", color=COLORS[k])
            errbar(bx, x + 0.07, t39[k]["estimates"][f"probe_refit_e{e}"], fmt="s", mfc="white", mew=0.8,
                   color=COLORS[k])
    bx.axhline(0, **ZERO)
    bx.set_xticks(range(len(TRAINED)))
    bx.set_xticklabels([two_lines(v) for v in TRAINED.values()])
    bx.set_xlabel(f"Model; left pair epoch {epochs[0]}, right pair epoch {last}")
    bx.plot([], [], "o", label="frozen head", **KEY)
    bx.plot([], [], "s", mfc="white", mew=0.8, label="probe on every head", **KEY)
    lo, hi = bx.get_ylim()
    bx.set_ylim(lo, hi + 0.2 * (hi - lo))   # room for the legend above the data
    bx.legend(loc="upper right")
    bx.set_ylabel("F1, own set minus other set")
    for k in TRAINED:
        own_corpus = k in exp.get("model_data", {})
        rows = read_tsv(results / (f"26_eval_sequences_{k}.tsv" if own_corpus else "26_eval_sequences.tsv"))
        g = per_sequence_gain(results, k, rows, seeds, last)
        fam = defaultdict(list)
        for r in rows:
            fam[r["family"]].append((float(r["delta_log_exposure"]), g[r["seq_id"]]))
        pts = np.array([(x - np.mean([a for a, _ in v]), y - np.mean([b for _, b in v]))
                        for v in fam.values() if len(v) > 1 for x, y in v])
        edges = np.quantile(pts[:, 0], np.linspace(0, 1, 11))
        idx = np.clip(np.searchsorted(edges, pts[:, 0], side="right") - 1, 0, 9)
        cx.plot([pts[idx == b, 0].mean() for b in range(10)], [pts[idx == b, 1].mean() for b in range(10)],
                "o-", color=COLORS[k], ms=2.5, lw=0.8, label=TRAINED[k])
    cx.axhline(0, **ZERO)
    cx.axvline(0, **ZERO)
    cx.set_xlabel("Added dose, homolog-count scale (ln units),\ncentred within family")
    cx.set_ylabel(f"F1 gain at epoch {last}, centred within family")
    cx.legend(loc="upper right")
    panel_letters(fig, (ax, bx, cx), "abc")
    save(fig, figures, "training_dose")

    # recovery
    r32 = json.loads((results / "32_recovery_analysis.json").read_text())["models"]
    r33 = json.loads((results / "33_recovery_by_cluster_size.json").read_text())["models"]
    r36 = json.loads((results / "36_verbatim_analysis.json").read_text())["models"]
    fig, axes = figure(DOUBLE, 76, 1, 4, letters=True)
    ax, bx, cx, dx = axes
    models = [m for m in RECOVERY if m in r32]
    for j, m in enumerate(models):
        errbar(ax, j, r32[m]["loss"]["all"], fmt="o", color=COLORS[m])
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([RECOVERY[m] for m in models], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Masked-letter loss,\nunseen minus seen (nats)")
    bins = ["below_0.95", "0.95_to_0.99", "0.99_and_above"]
    off = np.linspace(-0.3, 0.3, len(models))
    for o, m in zip(off, models):
        for i, b in enumerate(bins):
            errbar(bx, i + o, r32[m]["loss"][f"unseen_identity_{b}"], fmt="o", color=COLORS[m], ms=2.8)
    bx.set_xticks(range(len(bins)))
    bx.set_xticklabels(["< 0.95", "0.95–0.99", "≥ 0.99"])
    bx.set_xlabel("Identity of the unseen sequence's\nclosest corpus hit")
    cbins = list(next(iter(r33.values()))["loss"])
    rin = [m for m in RECOVERY if m in r33 and m.startswith("rinalmo")]
    for o, m in zip(np.linspace(-0.18, 0.18, len(rin)), rin):
        for i, b in enumerate(cbins):
            errbar(cx, i + o, r33[m]["loss"][b], fmt="o", color=COLORS[m], ms=2.8)
    cx.set_xticks(range(len(cbins)))
    cx.set_xticklabels([b.replace("_to_", "–").replace("_and_above", "+") for b in cbins])
    cx.set_xlabel("RiNALMo cluster size\nof the seen sequence")
    for a in (bx, cx):
        a.set_ylabel("Loss, unseen minus seen (nats)")
    spans = sorted({int(s.split("_")[1]) for m in r36 for s in r36[m]["rates"]["seen"]})
    for m in [m for m in RECOVERY if m in r36]:
        for status, ls in (("seen", "-"), ("unseen", ":")):
            dx.plot(spans, [r36[m]["rates"][status][f"span_{s}"]["exact_rate"] for s in spans], ls, marker="o", ms=2,
                    color=COLORS[m])
    dx.set_xscale("log")
    dx.set_xticks(spans)
    dx.set_xticklabels([str(s) for s in spans])
    dx.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    dx.set_xlabel("Span length (nt)")
    dx.set_ylabel("Share of spans recovered exactly")
    dx.legend(handles=[Line2D([], [], color="0.3", ls="-", label="seen"),
                       Line2D([], [], color="0.3", ls=":", label="unseen")], loc="upper right")
    for a in (ax, bx, cx):
        a.axhline(0, **ZERO)
    fig.legend(handles=[Line2D([], [], color=COLORS[m], marker="o", ls="none", label=RECOVERY[m]) for m in models],
               loc="outside lower center", ncols=len(models), columnspacing=1.2, handletextpad=0.2)
    panel_letters(fig, axes, "abcd")
    save(fig, figures, "recovery")

    # ernie_rna_prior
    p41 = json.loads((results / "41_prior_checks.json").read_text())
    p49 = json.loads((results / "49_alternative_head_checkpoints.json").read_text())
    alt, frozen = p49["alternative_head"], p49["frozen_head"]
    frozen_label = f"F1, map {frozen['layer']} head {frozen['head']} (frozen)"   # legend is drawn in a (primary)
    fig, axes = figure(DOUBLE, 62, 1, 3, letters=True)
    # every series here is ERNIE-RNA, so the measures are told apart by marker shape and grey level; the model's
    # green is kept for the alternative head and for panel c
    measures = (("precision", "^", "0.55"), ("recall", "v", "0.55"), ("f1_frozen", "o", "k"))
    for a, readout in ((axes[0], "primary"), (axes[1], "apc_off")):
        for o, (measure, marker, color) in zip((-0.21, -0.07, 0.07), measures):
            for i, e in enumerate(epochs):
                errbar(a, i + o, p41["own_minus_other"][f"{measure}_{readout}"][str(e)], fmt=marker, color=color,
                       ms=3.2, label=(frozen_label if measure == "f1_frozen" else measure.capitalize()) if i == 0 else None)
        a.axhline(0, **ZERO)
        a.set_xticks(range(len(epochs)))
        a.set_xticklabels([str(e) for e in epochs])
        a.set_xlabel("Injected epochs")
        a.set_ylabel("Own set minus other set")
        a.set_title("Primary readout" if readout == "primary" else "APC off")
    # a: F1 of the alternative head (script 49; primary readout, its own threshold fixed for every checkpoint)
    for i, e in enumerate(epochs):
        errbar(axes[0], i + 0.21, p49["own_minus_other"]["f1_alternative_head"][str(e)], fmt="D",
               color=COLORS["ernie_rna"], ms=3, label=f"F1, map {alt['layer']} head {alt['head']}" if i == 0 else None)
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo, hi + 0.42 * (hi - lo))   # room for the legend above the data
    axes[0].legend(loc="upper left")
    xs = [0, *epochs]
    lv = p41["levels"]["prior_r"]
    for arm, ls in (("own", "-"), ("other", "--"), ("replay_only", ":")):
        axes[2].plot(xs, [lv["released"], *(lv[str(e)][arm] for e in epochs)], ls, marker="o", ms=2,
                     color=COLORS["ernie_rna"], label={"own": "own-set model", "other": "other-set model",
                                                       "replay_only": "replay-only model"}[arm])
    axes[2].set_xticks(xs)
    axes[2].set_xlabel("Injected epochs (0 = released model)")
    axes[2].set_ylabel("Correlation of the frozen head's map\nwith the pairing prior")
    axes[2].legend(loc="upper right", handlelength=2.8)
    panel_letters(fig, axes, "abc")
    save(fig, figures, "ernie_rna_prior")

    training_design(config, results, figures)
    corpus_lengths(config, results, figures)
    alternative_head(config, results, figures)


def box(ax, x, y, w, h, text, fc="white", ec="0.3", fs=6.5, weight="normal"):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                                   fc=fc, ec=ec, lw=0.6, mutation_aspect=183 / 72))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=weight,
            linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "-|>", "color": "0.3", "lw": 0.6,
                                                    "mutation_scale": 6, "shrinkA": 0, "shrinkB": 0})


def training_design(config, results, figures):
    """Schematic of the crossover design; every count comes from script 26's outputs or the config."""
    exp = config["training_experiment"]
    tr = exp["training"]
    inj = json.loads((results / "26_injection_sets.json").read_text())
    assign = read_tsv(results / "26_assignment.tsv")
    n_eval = len(read_tsv(results / "26_eval_sequences.tsv"))
    fam = defaultdict(set)
    pairs = defaultdict(set)
    for r in assign:
        fam[r["set"]].add(r["family"])
        pairs[r["pair"]].add(r["set"])
    strata = defaultdict(set)
    for r in assign:
        strata[r["stratum"]].add(r["pair"])
    both = sum(1 for s in pairs.values() if len(s) == 2)
    fam_both = sum(1 for r in assign if len(pairs[r["pair"]]) == 2)
    split = exp["strata_split"]
    a, b = inj["injected"]["A"], inj["injected"]["B"]
    passes = ", ".join(str(e) for e in tr["checkpoints_at_epochs"])
    seed_text = f"(seeds {', '.join(map(str, exp['replay']['seeds']))})"
    fill = {"in": "#f0f0f0", "A": "#dbe9f6", "B": "#fde0c5", "out": "#f0f0f0"}

    fig = plt.figure(figsize=(DOUBLE * MM, 72 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.035, 0.56, 0.225, 0.30, f"{inj['families']} Rfam families\nin {inj['units']} clan units\n\n"
        f"homologs added to RNAcentral\nafter every training snapshot\n({inj['surviving']:,} candidates)", fc=fill["in"])
    box(ax, 0.035, 0.06, 0.225, 0.38, f"Pairs by baseline F1 within\ntwo strata of median homologs\n\n"
        f"≤ {split}: {len(strata['low'])} pairs\n> {split}: {len(strata['mid'])} pairs\n\ncoin flip within each pair",
        fc=fill["in"])
    arrow(ax, 0.1475, 0.56, 0.1475, 0.44)
    box(ax, 0.315, 0.56, 0.165, 0.24, f"Set A\n{len(fam['A'])} families\n{a['sequences']:,} sequences\n"
        f"({a['nt'] / 1e6:.2f}M nt)", fc=fill["A"])
    box(ax, 0.315, 0.13, 0.165, 0.24, f"Set B\n{len(fam['B'])} families\n{b['sequences']:,} sequences\n"
        f"({b['nt'] / 1e6:.2f}M nt)", fc=fill["B"])
    arrow(ax, 0.26, 0.30, 0.315, 0.62)
    arrow(ax, 0.26, 0.25, 0.315, 0.25)
    tokens = f"{tr['tokens_per_run'] / 1e6:.0f}M tokens"
    box(ax, 0.535, 0.64, 0.165, 0.20, f"Model A\nreplay + set A\n{seed_text}", fc=fill["A"])
    box(ax, 0.535, 0.36, 0.165, 0.20, "Model 0\nreplay only\n(seed 0)", fc="white")
    box(ax, 0.535, 0.08, 0.165, 0.20, f"Model B\nreplay + set B\n{seed_text}", fc=fill["B"])
    arrow(ax, 0.48, 0.68, 0.535, 0.74)
    arrow(ax, 0.48, 0.25, 0.535, 0.18)
    ax.text(0.6175, 0.94, f"from released weights; {tokens} per run with replay of the original corpus;\n"
            f"injected set shown {tr['injected_epochs']} times; checkpoints after injected passes {passes}",
            ha="center", va="center", fontsize=6, linespacing=1.25)
    box(ax, 0.755, 0.19, 0.24, 0.54,
        f"For each family:\nD = F1, model trained on its set\n− F1, model trained on\nthe other set\n\n"
        f"pair-balanced mean over\nthe {both} pairs with families\nin both sets ({fam_both} families;\n"
        f"{n_eval} evaluation sequences,\nfrozen head)\n\nmodel 0: zero-dose reference", fc=fill["out"], fs=6)
    for y0, y1 in ((0.74, 0.52), (0.46, 0.46), (0.18, 0.40)):
        arrow(ax, 0.70, y0, 0.755, y1)
    fig.text(0.006, 0.99, "a", fontsize=8, fontweight="bold", ha="left", va="top")
    save(fig, figures, "training_design")


def corpus_lengths(config, results, figures):
    d = json.loads((results / "46_corpus_lengths.json").read_text())["corpora"]
    pub = config["tables"]["published_corpus"]
    ref = config["corpora"]["rna_fm"]["reference_fingerprint"]
    limits = {"rinalmo": (config["corpora"]["rinalmo"]["min_length"], config["corpora"]["rinalmo"]["max_length"],
                          "length filter of the paper"),
              "rna_km": (None, config["models"]["rna_km"]["pretraining_max_length"], "pretraining fragments (not applied)"),
              "ernie_rna": (None, config["training_experiment"]["model_data"]["ernie_rna"]["max_length"],
                            "length range of the authors' file")}
    names = {"rna_fm": "RNA-FM", "rinalmo": "RiNALMo", "aido_rna": "AIDO.RNA", "rna_km": "RNA-km", "ernie_rna": "ERNIE-RNA"}
    colors = CORPUS_COLORS
    xlim = (5, 2e6)
    fig, axes = figure(DOUBLE, 118, 2, 3)
    for ax, (c, s) in zip(axes.flat, d.items()):
        e = np.array(s["histogram_log10_edges"])
        h = np.array(s["histogram_counts"]) / s["sequences"]
        ax.stairs(h, 10 ** e, color=colors[c], fill=True, alpha=0.3, lw=0)
        ax.stairs(h, 10 ** e, color=colors[c], lw=0.7)
        ax.set_xscale("log")
        for q, ls in (("q1", ":"), ("median", "-"), ("q3", ":")):
            ax.plot([s[q]] * 2, [0, h.max() * 1.06], color=colors[c], ls=ls, lw=0.8)   # stops below the legend
        ax.set_xlim(*xlim)
        ax.set_ylim(0, h.max() * 1.95)   # room for the legend above the bars
        if c == "rna_fm":
            top = h.max() * 1.14
            for q in ("min_length", "q1", "median", "q3", "max_length"):
                ax.plot(ref[q], top, "v", color="k", ms=3.5, mew=0)
            ax.plot([], [], "v", color="k", ms=3.5, mew=0, ls="none", label="published (RhoFold+):\nmin, quartiles, max")
        lo, hi, what = limits.get(c, (None, None, None))
        if hi:
            span = f"{lo}–{hi:,}" if lo else f"up to {hi:,}"
            ax.axvspan(lo or xlim[0], hi, color="0.9", lw=0, zorder=0, label=f"{what}:\n{span} nt")
        ax.plot([], [], "-", color=colors[c], label=f"rebuilt: median {s['median']:,.0f} nt\n(dotted: quartiles)")
        published = f"{pub[c]['sequences']:,}" if c == "rna_fm" else f"{pub[c]['sequences'] / 1e6:.1f}M"
        ax.set_title(f"{names[c]}\n{s['sequences']:,} sequences (published {published})")
        ax.set_xlabel("Sequence length (nt)")
        ax.set_ylabel("Share of sequences per bin")
        ax.legend(loc="upper left", fontsize=5.5)
    cx = axes.flat[len(d)]
    for c, s in d.items():
        e = np.array(s["histogram_log10_edges"])
        cx.plot(10 ** e[1:], np.cumsum(s["histogram_counts"]) / s["sequences"], color=colors[c], label=names[c])
    cx.set_xscale("log")
    cx.set_xlim(*xlim)
    cx.set_title("All corpora")
    cx.set_xlabel("Sequence length (nt)")
    cx.set_ylabel("Cumulative share of sequences")
    cx.legend(loc="center right")
    for a in axes.flat[len(d) + 1:]:
        a.set_visible(False)
    save(fig, figures, "corpus_lengths")


def alternative_head(config, results, figures):
    corpus = config["validation"]["exposure_corpus"]
    models = {m: LABELS[m] for m in ORDER if m in ("rinalmo_micro", "rinalmo_mega", "rinalmo_giga", "rna_fm",
                                                   "aido_rna_650m", "aido_rna_1.6b", "rna_km", "ernie_rna")}
    edges = [0, 1, 10, 100, 1000, 10000, 100000]
    labels = ["0", "1–9", "10–99", "100–999", "1,000–\n9,999", "10,000–\n99,999", "≥ 100,000"]
    fig, ax = figure(MID, 72)
    for m, lab in models.items():
        alt = {r["seq_id"]: float(r["f1"]) for r in read_tsv(results / f"25_alternative_head_{m}.tsv")}
        frozen = {r["seq_id"]: float(r["f1"]) for r in read_tsv(results / f"18_test_scores_{m}.tsv")
                  if r["readout"] == "primary"}
        hom = {r["seq_id"]: int(r["homologs"]) for r in read_tsv(results / f"13_exposure_{corpus[m]}.tsv")}
        ys = []
        for i, lo in enumerate(edges):
            hi = edges[i + 1] if i + 1 < len(edges) else np.inf
            ids = [s for s in alt if lo <= hom[s] < hi]
            ys.append(np.mean([alt[s] - frozen[s] for s in ids]))
        ax.plot(range(len(edges)), ys, "o-", color=COLORS[m], ms=3, lw=1, label=lab)
    ax.axhline(0, **ZERO)
    ax.set_xticks(range(len(edges)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Homologs in the pretraining corpus")
    ax.set_ylabel("Mean F1, alternative head minus frozen head")
    fig.legend(loc="outside right center")
    save(fig, figures, "alternative_head")


if __name__ == "__main__":
    main()
