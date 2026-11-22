"""Figures for the training experiment and the recovery tests, from committed results.

Usage: python scripts/44_experiment_figures.py   (environment-extra.yml)

Writes to paths.figures_dir, each as .png and .pdf:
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

from rnalm_exposure.config import load_config, repo_path
from rnalm_exposure.pair_balance import read_tsv, scores

TRAINED = {"rinalmo_micro": "RiNALMo micro", "rinalmo_mega": "RiNALMo mega", "rna_fm": "RNA-FM",
           "ernie_rna": "ERNIE-RNA"}
RECOVERY = {"rna_fm": "RNA-FM", "rinalmo_micro": "RiNALMo micro", "rinalmo_mega": "RiNALMo mega",
            "rinalmo_giga": "RiNALMo giga", "aido_rna_650m": "AIDO.RNA 650M", "aido_rna_1.6b": "AIDO.RNA 1.6B",
            "aido_dna_300m": "AIDO.DNA 300M (DNA)"}
COLORS = {"rinalmo_micro": "#9ecae1", "rinalmo_mega": "#3182bd", "rinalmo_giga": "#08519c", "rna_fm": "#e6550d",
          "ernie_rna": "#31a354", "aido_rna_650m": "#bcbddc", "aido_rna_1.6b": "#756bb1", "aido_dna_300m": "0.5"}


def save(fig, figures, name):
    for ext in ("png", "pdf"):
        fig.savefig(figures / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def dose_block(d):
    """Script 40's output for one model; a model with assumed epoch counts gives the first count's block
    (entries on the homolog-count scale and the replay-only contrasts do not depend on it)."""
    return next(iter(d["by_assumed_pretraining_epochs"].values())) if "by_assumed_pretraining_epochs" in d else d


def errbar(ax, x, s, **kw):
    ax.errorbar(x, s["estimate"], yerr=[[s["estimate"] - s["ci_low"]], [s["ci_high"] - s["estimate"]]], **kw)


def per_sequence_gain(results, key, eval_rows, seeds, epoch):
    a = [scores(results, key, f"A_s{sd}_e{epoch}", "eval") for sd in seeds]
    b = [scores(results, key, f"B_s{sd}_e{epoch}", "eval") for sd in seeds]
    return {r["seq_id"]: float(np.mean([(x[r["seq_id"]] - y[r["seq_id"]]) * (1 if r["set"] == "A" else -1)
                                        for x, y in zip(a, b)])) for r in eval_rows}


def main():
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
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.3, 1]}, layout="constrained")
    off = np.linspace(-0.12, 0.12, len(TRAINED))
    for o, (k, lab) in zip(off, TRAINED.items()):
        for i, e in enumerate(epochs):
            errbar(ax, i + o, t29[k]["by_checkpoint"][str(e)], fmt="o", color=COLORS[k], ms=6, capsize=2,
                   label=lab if i == 0 else None)
            for name, mk in (("own_minus_replay_only_s0", "^"), ("zero_dose_other_minus_replay_only_s0", "v")):
                ax.plot(i + o + 0.04, t40[k][name][str(e)]["estimate"], mk, mfc="none", color=COLORS[k], ms=5)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xticks(range(len(epochs)))
    ax.set_xticklabels([str(e) for e in epochs])
    ax.set_xlabel("Injected epochs")
    ax.set_ylabel("F1, own set minus other set")
    top = ax.secondary_xaxis("top")
    top.set_xticks(range(len(epochs)))
    top.set_xticklabels([f"{t40['rinalmo_mega']['dose_multiple'][str(e)]['median']:.1f}x" for e in epochs])
    top.set_xlabel("RiNALMo median dose multiple (injected / pretraining presentations)")
    ax.plot([], [], "^", mfc="none", color="0.3", label="own set minus replay only")
    ax.plot([], [], "v", mfc="none", color="0.3", label="other set minus replay only")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title("b", loc="left", fontweight="bold")   # panel a of the paper figure is the design schematic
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
                   s=14, color=COLORS[k], alpha=0.8)
        bx.plot([j - 0.25, j + 0.25], [np.mean(vals)] * 2, color="k", lw=1.5)
    bx.axhline(0, color="0.6", lw=0.8)
    bx.set_xticks(range(len(TRAINED)))
    bx.set_xticklabels(list(TRAINED.values()), fontsize=8)
    bx.set_ylabel(f"F1, own minus other, per pair (epoch {last})")
    bx.set_title("c", loc="left", fontweight="bold")
    save(fig, figures, "training_effect")

    # training_dose
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
    for k in ("rinalmo_micro", "rinalmo_mega"):
        pc = t40[k]["per_checkpoint"]
        xs = [pc[str(e)]["mean_dose_times_seen"] for e in epochs]
        for x, e in zip(xs, epochs):
            errbar(ax, x, pc[str(e)]["gain"], fmt="o", color=COLORS[k], capsize=2)
        obs = t40[k]["observational_comparison"]["times_seen"]["observational"]["estimate"]
        xx = np.linspace(0, max(xs) * 1.05, 20)
        ax.plot(xx, obs * xx, "--", color=COLORS[k], lw=1, label=f"{TRAINED[k]}: observational slope")
        ax.plot([], [], "o", color=COLORS[k], label=f"{TRAINED[k]}: experiment")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("Mean added dose, times-seen scale (ln units)")
    ax.set_ylabel("F1 gain, own minus other")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("a", loc="left", fontweight="bold")
    for j, k in enumerate(TRAINED):
        for i, e in enumerate((epochs[0], last)):
            x = j + (i - 0.5) * 0.35
            errbar(bx, x - 0.06, t29[k]["by_checkpoint"][str(e)], fmt="o", color=COLORS[k], capsize=2)
            errbar(bx, x + 0.06, t39[k]["estimates"][f"probe_refit_e{e}"], fmt="s", mfc="none", color=COLORS[k], capsize=2)
    bx.axhline(0, color="0.6", lw=0.8)
    bx.set_xticks(range(len(TRAINED)))
    bx.set_xticklabels([f"{v}\n(e{epochs[0]}, e{last})" for v in TRAINED.values()], fontsize=7)
    bx.plot([], [], "o", color="0.3", label="frozen head")
    bx.plot([], [], "s", mfc="none", color="0.3", label="probe on every head")
    bx.legend(fontsize=7, frameon=False, loc="upper right")
    bx.set_ylabel("F1, own minus other")
    bx.set_title("b", loc="left", fontweight="bold")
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
                "o-", color=COLORS[k], ms=4, lw=1, label=TRAINED[k])
    cx.axhline(0, color="0.6", lw=0.8)
    cx.axvline(0, color="0.6", lw=0.8)
    cx.set_xlabel("Added dose, homolog count, centred within family")
    cx.set_ylabel(f"F1 gain at epoch {last}, centred within family")
    cx.legend(fontsize=7, frameon=False)
    cx.set_title("c", loc="left", fontweight="bold")
    save(fig, figures, "training_dose")

    # recovery
    r32 = json.loads((results / "32_recovery_analysis.json").read_text())["models"]
    r33 = json.loads((results / "33_recovery_by_cluster_size.json").read_text())["models"]
    r36 = json.loads((results / "36_verbatim_analysis.json").read_text())["models"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), layout="constrained")
    ax, bx, cx, dx = axes
    models = [m for m in RECOVERY if m in r32]
    for j, m in enumerate(models):
        errbar(ax, j, r32[m]["loss"]["all"], fmt="o", color=COLORS[m], capsize=2)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([RECOVERY[m] for m in models], rotation=40, ha="right", fontsize=7)
    ax.set_ylabel("Masked-letter loss, unseen minus seen (nats)")
    bins = ["below_0.95", "0.95_to_0.99", "0.99_and_above"]
    off = np.linspace(-0.25, 0.25, len(models))
    for o, m in zip(off, models):
        for i, b in enumerate(bins):
            errbar(bx, i + o, r32[m]["loss"][f"unseen_identity_{b}"], fmt="o", color=COLORS[m], ms=4, capsize=1.5,
                   label=RECOVERY[m] if i == 0 else None)
    bx.set_xticks(range(len(bins)))
    bx.set_xticklabels(["< 0.95", "0.95-0.99", ">= 0.99"])
    bx.set_xlabel("Identity of the unseen sequence's closest corpus hit")
    bx.legend(fontsize=6, frameon=False)
    cbins = list(next(iter(r33.values()))["loss"])
    rin = [m for m in ("rinalmo_micro", "rinalmo_mega", "rinalmo_giga") if m in r33]
    for o, m in zip(np.linspace(-0.15, 0.15, len(rin)), rin):
        for i, b in enumerate(cbins):
            errbar(cx, i + o, r33[m]["loss"][b], fmt="o", color=COLORS[m], ms=4, capsize=1.5,
                   label=RECOVERY[m] if i == 0 else None)
    cx.set_xticks(range(len(cbins)))
    cx.set_xticklabels([b.replace("_to_", "-").replace("_and_above", "+") for b in cbins])
    cx.set_xlabel("RiNALMo cluster size of the seen sequence")
    cx.legend(fontsize=6, frameon=False)
    spans = sorted({int(s.split("_")[1]) for m in r36 for s in r36[m]["rates"]["seen"]})
    for m in [m for m in RECOVERY if m in r36]:
        for status, ls in (("seen", "-"), ("unseen", ":")):
            dx.plot(spans, [r36[m]["rates"][status][f"span_{s}"]["exact_rate"] for s in spans], ls, marker="o", ms=3,
                    color=COLORS[m], label=RECOVERY[m] if status == "seen" else None)
    dx.set_xscale("log")
    dx.set_xticks(spans)
    dx.set_xticklabels([str(s) for s in spans])
    dx.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    dx.set_xlabel("Span length (nt); solid seen, dotted unseen")
    dx.set_ylabel("Exact span recovery rate")
    dx.legend(fontsize=6, frameon=False)
    for a in (ax, bx, cx):
        a.axhline(0, color="0.6", lw=0.8)
    for a, letter in zip(axes, "abcd"):
        a.set_title(letter, loc="left", fontweight="bold")
    save(fig, figures, "recovery")

    # ernie_rna_prior
    p41 = json.loads((results / "41_prior_checks.json").read_text())
    p49 = json.loads((results / "49_alternative_head_checkpoints.json").read_text())
    alt, frozen = p49["alternative_head"], p49["frozen_head"]
    frozen_label = f"F1, map {frozen['layer']} head {frozen['head']} (frozen)"   # legend is drawn in a (primary)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    for a, readout, letter in ((axes[0], "primary", "a"), (axes[1], "apc_off", "b")):
        for o, (measure, color) in zip((-0.18, -0.06, 0.06), (("precision", "#3182bd"), ("recall", "#e6550d"),
                                                             ("f1_frozen", "k"))):
            for i, e in enumerate(epochs):
                errbar(a, i + o, p41["own_minus_other"][f"{measure}_{readout}"][str(e)], fmt="o", color=color, ms=4,
                       capsize=2, label=(frozen_label if measure == "f1_frozen" else measure) if i == 0 else None)
        a.axhline(0, color="0.6", lw=0.8)
        a.set_xticks(range(len(epochs)))
        a.set_xticklabels([str(e) for e in epochs])
        a.set_xlabel("Injected epochs")
        a.set_title(f"{letter}  {'primary' if readout == 'primary' else 'APC off'}", loc="left", fontweight="bold")
    # a: F1 of the alternative head (script 49; primary readout, its own threshold fixed for every checkpoint)
    for i, e in enumerate(epochs):
        errbar(axes[0], i + 0.18, p49["own_minus_other"]["f1_alternative_head"][str(e)], fmt="D", color="#31a354",
               ms=4, capsize=2, label=f"F1, map {alt['layer']} head {alt['head']}" if i == 0 else None)
    axes[0].set_ylabel("Own set minus other set")
    axes[0].legend(fontsize=7, frameon=False)
    xs = [0, *epochs]
    lv = p41["levels"]["prior_r"]
    for arm, ls in (("own", "-"), ("other", "--"), ("replay_only", ":")):
        axes[2].plot(xs, [lv["released"], *(lv[str(e)][arm] for e in epochs)], ls, marker="o", ms=3, color="#31a354",
                     label=arm.replace("_", "-"))
    axes[2].set_xlabel("Injected epochs (0 = released)")
    axes[2].set_ylabel("Map correlation with the pairing prior")
    axes[2].legend(fontsize=7, frameon=False)
    axes[2].set_title("c", loc="left", fontweight="bold")
    save(fig, figures, "ernie_rna_prior")

    training_design(config, results, figures)
    corpus_lengths(config, results, figures)
    alternative_head(config, results, figures)


def box(ax, x, y, w, h, text, fc="white", ec="0.3", fs=8, weight="normal"):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                                   fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=weight, wrap=True)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "-|>", "color": "0.3", "lw": 1})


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

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.01, 0.62, 0.2, 0.3, f"{inj['families']} Rfam families\nin {inj['units']} clan units\n\nhomologs added to RNAcentral\n"
        f"after every training snapshot\n({inj['surviving']:,} candidates)", fc="#f0f0f0")
    box(ax, 0.01, 0.12, 0.2, 0.36, f"Pairs by baseline F1 within\ntwo strata of median homologs\n\n"
        f"≤ {split}: {len(strata['low'])} pairs\n> {split}: {len(strata['mid'])} pairs\n\ncoin flip within each pair",
        fc="#f0f0f0")
    arrow(ax, 0.11, 0.62, 0.11, 0.48)
    box(ax, 0.27, 0.62, 0.17, 0.25, f"Set A\n{len(fam['A'])} families\n{a['sequences']:,} sequences\n({a['nt'] / 1e6:.2f}M nt)",
        fc="#dbe9f6")
    box(ax, 0.27, 0.17, 0.17, 0.25, f"Set B\n{len(fam['B'])} families\n{b['sequences']:,} sequences\n({b['nt'] / 1e6:.2f}M nt)",
        fc="#fde0c5")
    arrow(ax, 0.21, 0.38, 0.27, 0.72)
    arrow(ax, 0.21, 0.26, 0.27, 0.28)
    tokens = f"{tr['tokens_per_run'] / 1e6:.0f}M tokens"
    box(ax, 0.52, 0.70, 0.2, 0.2, f"Model A\nreplay + set A\n(seeds {', '.join(map(str, exp['replay']['seeds']))})", fc="#dbe9f6")
    box(ax, 0.52, 0.40, 0.2, 0.2, "Model 0\nreplay only\n(seed 0)", fc="white")
    box(ax, 0.52, 0.10, 0.2, 0.2, f"Model B\nreplay + set B\n(seeds {', '.join(map(str, exp['replay']['seeds']))})", fc="#fde0c5")
    arrow(ax, 0.44, 0.745, 0.52, 0.80)
    arrow(ax, 0.44, 0.295, 0.52, 0.20)
    ax.text(0.62, 0.965, f"from released weights; {tokens} per run with replay of the original corpus;\n"
            f"injected set shown {tr['injected_epochs']} times; checkpoints after injected passes {passes}",
            ha="center", va="center", fontsize=7.5)
    box(ax, 0.77, 0.26, 0.205, 0.5,
        f"For each family:\nD = F1, model trained on its set\n− F1, model trained on\nthe other set\n\n"
        f"pair-balanced mean over\nthe {both} pairs with families\nin both sets ({fam_both} families;\n"
        f"{n_eval} evaluation sequences,\nfrozen head)\n\nmodel 0: zero-dose reference", fc="#eeeeee", fs=7.5)
    for y in (0.80, 0.50, 0.20):
        arrow(ax, 0.72, y, 0.77, 0.51)
    ax.set_title("a", loc="left", fontweight="bold")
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
    colors = {"rna_fm": COLORS["rna_fm"], "rinalmo": COLORS["rinalmo_mega"], "aido_rna": COLORS["aido_rna_1.6b"],
              "rna_km": "#8c564b", "ernie_rna": COLORS["ernie_rna"]}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, (c, s) in zip(axes.flat, d.items()):
        e = np.array(s["histogram_log10_edges"])
        h = np.array(s["histogram_counts"]) / s["sequences"]
        ax.stairs(h, 10 ** e, color=colors[c], fill=True, alpha=0.35)
        ax.stairs(h, 10 ** e, color=colors[c])
        ax.set_xscale("log")
        for q, ls in (("q1", ":"), ("median", "-"), ("q3", ":")):
            ax.axvline(s[q], color=colors[c], ls=ls, lw=1)
        ax.set_xlim(5, 2e6)
        ax.set_ylim(0, h.max() * 1.45)   # room for the legend above the bars
        if c == "rna_fm":
            top = h.max() * 1.12
            for q in ("min_length", "q1", "median", "q3", "max_length"):
                ax.plot(ref[q], top, "v", color="k", ms=6)
            ax.plot([], [], "v", color="k", label="published (RhoFold+): min, quartiles, max")
        lo, hi, what = limits.get(c, (None, None, None))
        if hi:
            span = f"{lo}-{hi:,}" if lo else f"up to {hi:,}"
            ax.axvspan(lo or 5, hi, color="0.88", zorder=0, label=f"{what}: {span} nt")
        ax.plot([], [], "-", color=colors[c], label=f"rebuilt: median {s['median']:,.0f} nt (dotted: quartiles)")
        ax.set_title(f"{names[c]}: {s['sequences']:,} sequences (published {pub[c]['sequences'] / 1e6:.1f}M)"
                     if c != "rna_fm" else f"{names[c]}: {s['sequences']:,} sequences (published {pub[c]['sequences']:,})",
                     fontsize=9)
        ax.set_xlabel("Sequence length (nt, log scale)")
        ax.set_ylabel("Share of sequences per bin")
        ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    cx = axes.flat[len(d)]
    for c, s in d.items():
        e = np.array(s["histogram_log10_edges"])
        cx.plot(10 ** e[1:], np.cumsum(s["histogram_counts"]) / s["sequences"], color=colors[c], label=names[c])
    cx.set_xscale("log")
    cx.set_xlabel("Sequence length (nt, log scale)")
    cx.set_ylabel("Cumulative share of sequences")
    cx.legend(fontsize=7, frameon=False)
    for a in axes.flat[len(d) + 1:]:
        a.set_visible(False)
    save(fig, figures, "corpus_lengths")


def alternative_head(config, results, figures):
    corpus = config["validation"]["exposure_corpus"]
    models = {"rna_fm": "RNA-FM", "rinalmo_micro": "RiNALMo micro", "rinalmo_mega": "RiNALMo mega",
              "rinalmo_giga": "RiNALMo giga", "aido_rna_650m": "AIDO.RNA 650M", "aido_rna_1.6b": "AIDO.RNA 1.6B",
              "rna_km": "RNA-km", "ernie_rna": "ERNIE-RNA"}
    colors = dict(COLORS, rna_km="#8c564b")
    edges = [0, 1, 10, 100, 1000, 10000, 100000]
    labels = ["0", "1-9", "10-99", "100-999", "1k-10k", "10k-100k", ">= 100k"]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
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
        ax.plot(range(len(edges)), ys, "o-", color=colors[m], ms=4, lw=1.2, label=lab)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xticks(range(len(edges)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Homologs in the training corpus")
    ax.set_ylabel("Mean F1, alternative head minus frozen head")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    save(fig, figures, "alternative_head")


if __name__ == "__main__":
    main()
