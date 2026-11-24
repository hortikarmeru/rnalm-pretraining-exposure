"""Dose response of the training experiment across checkpoints, next to the observational exposure slope.

Usage: python scripts/40_training_dose_response.py <model key> [--simulate]   (environment-extra.yml; after script 28)
  --simulate: every checkpoint is the released model (script 28 "released") plus a known effect of
  0.05 F1 per unit of dose on its own set's families, a generic +0.01 shift of model B on every
  sequence and noise, to check the estimates recover them before real results are used.

Dose per eval sequence q at injected epoch e (n = injected homologs, c = clusters among its corpus
homologs, script 21; config training_experiment.dose):
  times seen (main): x_q(e) = ln(1 + P c + e n) - ln(1 + P c), P = pretraining_epochs. RiNALMo saw about
    one sequence per cluster per epoch, so P c approximates how often the model saw q's relatives;
    each injected homolog is seen once per injected epoch. Paired with script 19's cluster_count fit:
    at a fixed number of epochs, a log change in presentations is a log change in clusters (that slope is
    per unit of ln(1 + c), so it is rescaled to units of ln(1 + P c), averaged over the eval sequences).
  homolog count: delta_log_exposure from script 26 (no epoch term), paired with script 19's main fit.
Both are natural-log units, so every slope is F1 per ln unit, the units of script 19's log_homologs.
A model in dose.overrides (RNA-FM: epoch count not published, corpus not clustered) reads its own eval
table (script 26 <model>: dose against its own corpus), takes c = its corpus homologs, and gets the
whole analysis once per assumed epoch count (P in pretraining_epochs), with the homolog-count dose as
primary; (e) below adds a third dose counting homologs at >= dose.high_identity identity only, on both
sides: ln(1 + c_hi + n_hi) - ln(1 + c_hi), with n_hi the injected homologs (script 26) and c_hi the corpus
homologs (script 13's hits.tsv for that corpus, counted as script 13 counts homologs) at that identity.

Unit of analysis, as in script 29: own-minus-other F1 per sequence (mean over seeds), mean per
family, mean per side of a pair, the two sides weighted equally; pairs with one side only are left
out. That gives V_p(e) (gain) and X_p(e) (dose) per pair. Estimates:
  (a) per checkpoint: beta(e) = mean_p V_p(e) / mean_p X_p(e) (through the origin: no dose, no difference);
  (b) pooled: through-origin least squares of V_p(e) on X_p(e) over pairs and checkpoints;
  (c) curvature: (b) with an X^2 term added;
  (d) trend over epochs: per pair, the least-squares slope of V_p(e) on log2(e), averaged over pairs
      (sign-flip test over pairs, as in script 29);
  (e) within-family slope at the last checkpoint: per-sequence gain on dose, both centred within family,
      on both dose scales (removes family traits and any difference between model A and model B).
Uncertainty: bootstrap over pairs (a resampled pair brings all its checkpoints and sequences). The
observational slope enters as a normal draw (estimate, SE) paired with each bootstrap draw, for the
difference and ratio of causal and observational slopes.

Also: the zero-dose point (seed 0: the other-set model minus the replay-only model on each family,
pair-balanced; should be about 0), and the effect by set. On one side S of the pairs, the own-minus-
other difference D_S also holds any generic difference g between model B and model A, so
tau_A = D_A + g and tau_B = D_B - g, with g = sentinel mean F1 of model B minus model A (mean over
seeds; held fixed in the bootstrap), over the same two-sided pairs. Seed 0 also gives each side against the replay-only model. One
side is not a randomized contrast, so these get bootstrap intervals but no permutation test.
Also stored: the dose multiple e n / (P c) per checkpoint (median and mean over eval sequences), the share
of dose variance within families, and the own-set model minus the replay-only model (seed 0, pair-balanced).
When script 28 --family has scored every injected arm and seed at training_experiment.family_spillover
epochs, family_spillover gives the same estimand on the injected families' other test sequences (script 45).

Writes results/40_dose_response_<model>[_simulated].json with its .meta.json.
"""
import json
import sys
from collections import defaultdict

import numpy as np

from rnalm_exposure.config import load_config, repo_path
from rnalm_exposure.meta import write_meta
from rnalm_exposure.pair_balance import read_tsv, scores

SIM_SLOPE, SIM_GENERIC, SIM_SD = 0.05, 0.01, 0.03   # --simulate only

NOTES = [
    "Continued training at a constant learning rate of 1e-5, after pretraining ended, is not the original schedule.",
    "Injected homologs are recent sequences and are not cluster-subsampled, so each one counts as a draw per epoch.",
    "The observational slope spans the whole exposure range; eval sequences have at most max_corpus_homologs "
    "corpus homologs, and the observational slope carries confounding and error in measured exposure.",
    "The times-seen scale assumes six pretraining epochs of one sequence per cluster, on the approximated corpus.",
    "The replay-only comparison has one seed.",
    "The sentinel generic effect g uses the selection pool and the sentinel tests, as in script 29.",
]


NOTES_ASSUMED_EPOCHS = [
    "Continued training at a constant learning rate of 1e-5, after pretraining ended, is not the original schedule.",
    "The homolog-count dose (delta_log_exposure against this model's corpus, paired with script 19's main fit) "
    "is the primary scale for this model; it does not depend on the number of pretraining epochs, so its entries "
    "are the same under every assumed count.",
    "ASSUMPTION: the number of pretraining epochs is not published. The times-seen scale is computed under each "
    "assumed epoch count over the corpus (the keys of by_assumed_pretraining_epochs); these are assumptions, not estimates.",
    "The corpus has no clusters: c is the number of corpus homologs, each assumed seen once per pretraining epoch, "
    "and the times-seen slope is compared with script 19's main fit, rescaled to units of ln(1 + P c).",
    "within_family_last.homolog_count_high_identity counts only homologs at >= dose.high_identity identity to the "
    "eval sequence, among the injected sequences and among the corpus sequences alike.",
    "The observational slope spans the whole exposure range; eval sequences have at most max_corpus_homologs "
    "homologs in the replay corpus used to select them, and the observational slope carries confounding and error "
    "in measured exposure.",
    "The replay-only comparison has one seed.",
    "The sentinel generic effect g uses the selection pool and the sentinel tests, as in script 29.",
]


def interval(draws):
    lo, hi = np.nanquantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def summary(est, draws):
    lo, hi = interval(draws)
    return {"estimate": float(est), "ci_low": lo, "ci_high": hi}


def homologs_at(hits_path, ids, min_identity):
    """{query: distinct targets at >= min_identity identity} from script 13's hits.tsv (query, target,
    identity, query coverage; a pair can have several rows): script 13's homolog count at a higher identity."""
    targets = {q: set() for q in ids}
    for line in open(hits_path):
        q, t, ident = line.split("\t", 3)[:3]
        if q in targets and float(ident) >= min_identity:
            targets[q].add(t)
    return {q: len(v) for q, v in targets.items()}


def family_spillover(results, key, seeds, assign, fs, cfg):
    """Own-set minus other-set F1 (frozen head, primary, mean over seeds) on the non-eval test sequences of
    the injected families (script 45 groups, script 28 --family scores), per family, pair-balanced as script
    29, at fs["epochs"]: zero-dose (every family with >= 1 such sequence; and >= fs["min_sequences"]),
    incidental-dose, zero-dose split at the median best identity to the injected set (at or below / above; 0 = nothing
    aligns over 80% of the sequence), and the eval
    sequences on the zero-dose pairs with the zero-dose / eval ratio (the same bootstrap draws of pairs)."""
    groups = read_tsv(results / "45_family_sequences.tsv")
    evals = read_tsv(results / "26_eval_sequences.tsv")
    zero_ident = [float(r["best_identity_injected"]) for r in groups if r["group"] == "zero_dose"]
    median_ident = float(np.median(zero_ident))

    def pair_values(gain, rows):
        fam = defaultdict(list)
        for r in rows:
            fam[r["family"]].append(gain[r["seq_id"]])
        sides = defaultdict(dict)
        for f, v in fam.items():
            sides[assign[f]["pair"]].setdefault(assign[f]["set"], []).append(np.mean(v))
        return {p: float((np.mean(x["A"]) + np.mean(x["B"])) / 2) for p, x in sides.items() if len(x) == 2}

    def test(vals, ref=None):
        pairs = sorted(p for p in vals if ref is None or p in ref)
        v = np.array([vals[p] for p in pairs])
        rng = np.random.default_rng(cfg["seed"])
        idx = rng.integers(0, len(v), size=(cfg["bootstrap"], len(v)))
        null = rng.choice([-1, 1], size=(cfg["sign_flip_permutations"], len(v))) @ v / len(v)
        k = int(np.sum(np.abs(null) >= abs(v.mean()) - 1e-12))
        out = summary(v.mean(), v[idx].mean(1)) | {"pairs": len(pairs), "p_sign_flip": (k + 1) / (len(null) + 1)}
        if ref is not None:   # the eval estimate on the same pairs, and the ratio, with the same resampled pairs
            r = np.array([ref[p] for p in pairs])
            out["eval_same_pairs"] = summary(r.mean(), r[idx].mean(1))
            out["ratio_to_eval"] = summary(v.mean() / r.mean(), v[idx].mean(1) / r[idx].mean(1))
        return out

    res = {"median_best_identity_zero_dose": median_ident, "by_epoch": {}}
    for e in fs["epochs"]:
        def f1(arm, sd):
            fam_rows = read_tsv(results / f"28_scores_{key}_{arm}_s{sd}_e{e}_family.tsv")
            return {r["seq_id"]: float(r["f1"]) for r in fam_rows if r["readout"] == "primary"} | \
                scores(results, key, f"{arm}_s{sd}_e{e}", "eval")
        a, b = [f1("A", sd) for sd in seeds], [f1("B", sd) for sd in seeds]
        rows = groups + evals
        gain = {r["seq_id"]: float(np.mean([(x[r["seq_id"]] - y[r["seq_id"]]) * (1 if r["set"] == "A" else -1)
                                            for x, y in zip(a, b)])) for r in rows}
        ev = pair_values(gain, evals)
        zero = [r for r in groups if r["group"] == "zero_dose"]
        n_zero = defaultdict(int)
        for r in zero:
            n_zero[r["family"]] += 1
        sets = {"zero_dose": zero,
                f"zero_dose_families_with_at_least_{fs['min_sequences']}":
                    [r for r in zero if n_zero[r["family"]] >= fs["min_sequences"]],
                "zero_dose_identity_at_or_below_median": [r for r in zero if float(r["best_identity_injected"]) <= median_ident],
                "zero_dose_identity_above_median": [r for r in zero if float(r["best_identity_injected"]) > median_ident],
                "incidental_dose": [r for r in groups if r["group"] == "incidental_dose"]}
        entry = {}
        for name, rs in sets.items():
            pv = pair_values(gain, rs)
            # the estimate uses the pairs with such sequences on both sides (and an eval value)
            used = [r for r in rs if assign[r["family"]]["pair"] in pv and assign[r["family"]]["pair"] in ev]
            entry[name] = test(pv, ev) | {"sequences": len(rs), "families": len({r["family"] for r in rs}),
                                          "sequences_in_estimate": len(used),
                                          "families_in_estimate": len({r["family"] for r in used})}
        entry["eval"] = test(ev)
        res["by_epoch"][str(e)] = entry
    return res


def analyse(config, key, simulate, dcfg, notes):
    exp, results = config["training_experiment"], repo_path(config["paths"]["results_dir"])
    cfg = exp["analysis"]
    own_corpus = key in exp.get("model_data", {})   # script 26 <model>: dose against that model's corpus
    eval_rows = read_tsv(results / (f"26_eval_sequences_{key}.tsv" if own_corpus else "26_eval_sequences.tsv"))
    assign = {r["family"]: r for r in read_tsv(results / "26_assignment.tsv")}
    if dcfg["cluster_table"]:
        clusters = {r["seq_id"]: int(r["clusters"]) for r in read_tsv(results / dcfg["cluster_table"])}
        clusters = {r["seq_id"]: clusters.get(r["seq_id"], 0) for r in eval_rows}
    else:   # a corpus without clusters: every corpus homolog counts as one sequence seen per pretraining epoch
        clusters = {r["seq_id"]: int(r["corpus_homologs"]) for r in eval_rows}
    seeds = exp["training"]["seeds"]
    epochs = sorted(exp["training"]["checkpoints_at_epochs"])
    last = epochs[-1]
    P = dcfg["pretraining_epochs"]
    set_of = {r["seq_id"]: r["set"] for r in eval_rows}
    rng = np.random.default_rng(cfg["seed"])

    def dose(r, e):
        c, n = clusters.get(r["seq_id"], 0), int(r["injected_homologs"])
        return float(np.log1p(P * c + e * n) - np.log1p(P * c))

    cache = {}

    def f1(arm, seed, epoch, role="eval"):
        if (arm, seed, epoch, role) in cache:   # read (and, simulated, drawn) once, so every estimate sees the same values
            return cache[arm, seed, epoch, role]
        s = scores(results, key, "released" if simulate else f"{arm}_s{seed}_e{epoch}", role)
        if simulate:
            x = {r["seq_id"]: dose(r, epoch) for r in eval_rows}
            s = {q: v + (SIM_SLOPE * x[q] if set_of.get(q) == arm else 0.0) + (SIM_GENERIC if arm == "B" else 0.0)
                 + rng.normal(0, SIM_SD) for q, v in s.items()}
        cache[arm, seed, epoch, role] = s
        return s

    # per sequence: gain (own - other, mean over seeds) and dose, at every checkpoint
    gain = {e: defaultdict(list) for e in epochs}
    for e in epochs:
        for sd in seeds:
            a, b = f1("A", sd, e), f1("B", sd, e)
            for r in eval_rows:
                q = r["seq_id"]
                gain[e][q].append(a[q] - b[q] if r["set"] == "A" else b[q] - a[q])
    gain = {e: {q: float(np.mean(v)) for q, v in g.items()} for e, g in gain.items()}
    x = {e: {r["seq_id"]: dose(r, e) for r in eval_rows} for e in epochs}
    d_count = {r["seq_id"]: float(r["delta_log_exposure"]) for r in eval_rows}

    def side_means(values):
        """{pair: {set: mean over the side's families of the family mean}}."""
        fams = defaultdict(list)
        for r in eval_rows:
            fams[r["family"]].append(values[r["seq_id"]])
        sides = defaultdict(lambda: defaultdict(list))
        for f, v in fams.items():
            sides[assign[f]["pair"]][assign[f]["set"]].append(np.mean(v))
        return {p: {s: float(np.mean(v)) for s, v in ss.items()} for p, ss in sides.items()}

    first = side_means(gain[last])
    pairs = sorted(p for p, ss in first.items() if len(ss) == 2)
    n_pairs = len(pairs)
    boot = rng.integers(0, n_pairs, size=(cfg["bootstrap"], n_pairs))

    def balanced(values):
        sm = side_means(values)
        return np.array([(sm[p]["A"] + sm[p]["B"]) / 2 for p in pairs])

    V = np.stack([balanced(gain[e]) for e in epochs], axis=1)   # [pairs, checkpoints]
    X = np.stack([balanced(x[e]) for e in epochs], axis=1)
    Xc = balanced(d_count)
    out = {"model": key, "simulated": simulate, "pairs": n_pairs, "epochs": epochs, "notes": notes}
    if notes is None:
        del out["notes"]

    # (a) per checkpoint, both scales
    beta_draws = {}
    out["per_checkpoint"] = {}
    for k, e in enumerate(epochs):
        bd = V[boot, k].mean(1) / X[boot, k].mean(1)
        cd = V[boot, k].mean(1) / Xc[boot].mean(1)
        beta_draws[str(e)] = {"times_seen": bd, "homolog_count": cd}
        out["per_checkpoint"][str(e)] = {
            "gain": summary(V[:, k].mean(), V[boot, k].mean(1)),
            "mean_dose_times_seen": float(X[:, k].mean()), "mean_dose_homolog_count": float(Xc.mean()),
            "slope_times_seen": summary(V[:, k].mean() / X[:, k].mean(), bd),
            "slope_homolog_count": summary(V[:, k].mean() / Xc.mean(), cd)}

    # (b) pooled through-origin slope and (c) curvature, times-seen scale
    def pooled(v, xx):
        return float((v * xx).sum() / (xx * xx).sum())

    def curved(v, xx):
        coef, *_ = np.linalg.lstsq(np.stack([xx.ravel(), xx.ravel() ** 2], 1), v.ravel(), rcond=None)
        return coef

    pooled_draws = np.array([pooled(V[i], X[i]) for i in boot])
    beta_draws["pooled"] = {"times_seen": pooled_draws}
    out["pooled_slope_times_seen"] = summary(pooled(V, X), pooled_draws)
    cd = np.array([curved(V[i], X[i]) for i in boot])
    c = curved(V, X)
    out["curvature_times_seen"] = {"linear": summary(c[0], cd[:, 0]), "quadratic": summary(c[1], cd[:, 1])}

    # (d) trend over epochs: per-pair slope on log2(epoch)
    t = np.log2(epochs)
    slopes = ((V - V.mean(1, keepdims=True)) * (t - t.mean())).sum(1) / ((t - t.mean()) ** 2).sum()
    null = rng.choice([-1, 1], size=(cfg["sign_flip_permutations"], n_pairs)) @ slopes / n_pairs
    k_extreme = int(np.sum(np.abs(null) >= abs(slopes.mean()) - 1e-12))
    out["trend_per_doubling"] = summary(slopes.mean(), slopes[boot].mean(1)) | {
        "p_sign_flip": (k_extreme + 1) / (len(null) + 1)}

    # (e) within-family slope at the last checkpoint, both scales
    out["within_family_last"] = {}
    pair_of_family = {f: r["pair"] for f, r in assign.items()}
    scales = [("times_seen", x[last]), ("homolog_count", d_count)]
    if "injected_homologs_high_identity" in eval_rows[0]:   # count dose from the homologs >= dose.high_identity only
        paths = config["paths"]
        hits = (repo_path(paths["exposure_dir"].format(processed_dir=paths["processed_dir"]))
                / exp["model_data"][key]["replay_corpus"] / "hits.tsv")
        c_hi = homologs_at(hits, [r["seq_id"] for r in eval_rows], dcfg["high_identity"])
        scales.append(("homolog_count_high_identity", {
            r["seq_id"]: float(np.log1p(c_hi[r["seq_id"]] + int(r["injected_homologs_high_identity"]))
                               - np.log1p(c_hi[r["seq_id"]])) for r in eval_rows}))
    for scale, dv in scales:
        sxy, sxx = defaultdict(float), defaultdict(float)
        fams = defaultdict(list)
        for r in eval_rows:
            fams[r["family"]].append(r["seq_id"])
        for f, qs in fams.items():
            xs = np.array([dv[q] for q in qs])
            ys = np.array([gain[last][q] for q in qs])
            xs, ys = xs - xs.mean(), ys - ys.mean()
            p = pair_of_family[f]
            sxy[p] += float((xs * ys).sum())
            sxx[p] += float((xs * xs).sum())
        a = np.array([sxy[p] for p in pairs])
        b = np.array([sxx[p] for p in pairs])
        out["within_family_last"][scale] = summary(a.sum() / b.sum(), a[boot].sum(1) / b[boot].sum(1))

    # causal vs observational slope
    fits = json.loads((results / "19_analysis_real.json").read_text())["models"][key]
    out["observational_comparison"] = {}
    for scale, fit in dcfg["observational_fits"].items():
        term = dict(fits[fit]["terms"]["log_homologs"])
        # script 19's cluster_count slope is per unit of ln(1 + c); one such unit is 6(1 + c)/(1 + 6c) units of
        # ln(1 + 6c), so per unit of the times-seen dose it is the slope times (1 + 6c)/(6(1 + c)), averaged over
        # the eval sequences. The homolog-count dose is already in the main fit's units.
        factor = (float(np.mean([(1 + P * clusters[r["seq_id"]]) / (P * (1 + clusters[r["seq_id"]])) for r in eval_rows]))
                  if scale == "times_seen" else 1.0)
        term["estimate"], term["se"] = term["estimate"] * factor, term["se"] * factor
        obs = rng.normal(term["estimate"], term["se"], size=dcfg["observational_draws"])
        comp = {"observational": {"fit": fit, "unit_factor": factor, "estimate": term["estimate"], "se": term["se"]}}
        for label, draws in beta_draws.items():
            if scale not in draws:
                continue
            bd = draws[scale]
            n = min(len(bd), len(obs))
            est = (out["pooled_slope_times_seen"]["estimate"] if label == "pooled"
                   else out["per_checkpoint"][label][f"slope_{scale}"]["estimate"])
            comp[label] = {"difference": summary(est - term["estimate"], bd[:n] - obs[:n]),
                           "ratio": summary(est / term["estimate"], bd[:n] / obs[:n])}
        out["observational_comparison"][scale] = comp

    # zero-dose point: other-set model minus replay-only, seed 0
    out["zero_dose_other_minus_replay_only_s0"] = {}
    for e in epochs:
        a, b, z = f1("A", 0, e), f1("B", 0, e), f1("0", 0, e)
        v = {r["seq_id"]: (b if r["set"] == "A" else a)[r["seq_id"]] - z[r["seq_id"]] for r in eval_rows}
        bal = balanced(v)
        out["zero_dose_other_minus_replay_only_s0"][str(e)] = summary(bal.mean(), bal[boot].mean(1))

    # by set
    out["by_set"] = {}
    for e in epochs:
        g = []
        for sd in seeds:
            sa, sb = f1("A", sd, e, "sentinel"), f1("B", sd, e, "sentinel")
            g.append(np.mean([sb[q] - sa[q] for q in sa]))
        g = float(np.mean(g))
        sm = side_means(gain[e])
        a0, b0, z = f1("A", 0, e), f1("B", 0, e), f1("0", 0, e)
        own0 = side_means({r["seq_id"]: (a0 if r["set"] == "A" else b0)[r["seq_id"]] - z[r["seq_id"]] for r in eval_rows})
        oth0 = side_means({r["seq_id"]: (b0 if r["set"] == "A" else a0)[r["seq_id"]] - z[r["seq_id"]] for r in eval_rows})
        xs = side_means(x[e])
        entry = {"generic_B_minus_A_sentinel": g}
        tau = {}
        for s, sign in (("A", 1), ("B", -1)):
            ps = pairs   # two-sided pairs only, as everywhere else, so tau_B - tau_A below matches the two entries
            bs = boot
            D = np.array([sm[p][s] for p in ps])
            tau[s] = D + sign * g
            side_x = np.array([xs[p][s] for p in ps])
            mean_x = float(side_x.mean())
            own = np.array([own0[p][s] for p in ps])
            oth = np.array([oth0[p][s] for p in ps])
            entry[s] = {"pairs": len(ps), "D": summary(D.mean(), D[bs].mean(1)),
                        "tau": summary(tau[s].mean(), tau[s][bs].mean(1)),
                        "mean_dose_times_seen": mean_x,
                        "tau_per_dose": summary(tau[s].mean() / mean_x, tau[s][bs].mean(1) / side_x[bs].mean(1)),
                        "own_minus_replay_only_s0": summary(own.mean(), own[bs].mean(1)),
                        "other_minus_replay_only_s0": summary(oth.mean(), oth[bs].mean(1))}
        diff = np.array([(sm[p]["B"] - g) - (sm[p]["A"] + g) for p in pairs])
        entry["tau_B_minus_tau_A"] = summary(diff.mean(), diff[boot].mean(1))
        out["by_set"][str(e)] = entry

    fam_of = defaultdict(list)
    for r in eval_rows:
        fam_of[r["family"]].append(r["seq_id"])

    def family_mean(values, s):
        return float(np.mean([np.mean([values[q] for q in qs]) for f, qs in fam_of.items() if assign[f]["set"] == s]))

    out["dose_by_set"] = {s: {"families": sum(assign[f]["set"] == s for f in fam_of),
                              "family_mean_times_seen": {str(e): family_mean(x[e], s) for e in epochs},
                              "family_mean_homolog_count": family_mean(d_count, s)} for s in ("A", "B")}

    # dose multiple: injected presentations over pretraining presentations, e n / (P c), per eval sequence
    # (sequences with c = 0 have no pretraining presentations and are counted, not averaged)
    c_arr = np.array([clusters.get(r["seq_id"], 0) for r in eval_rows], dtype=float)
    n_arr = np.array([int(r["injected_homologs"]) for r in eval_rows], dtype=float)
    has_c = c_arr > 0
    out["dose_multiple"] = {"sequences_without_pretraining_presentations": int((~has_c).sum())} | {
        str(e): {"median": float(np.median(e * n_arr[has_c] / (P * c_arr[has_c]))),
                 "mean": float(np.mean(e * n_arr[has_c] / (P * c_arr[has_c])))} for e in epochs}

    # share of the eval sequences' dose variance that lies within families (sums of squares)
    def within_share(values):
        within = sum(float(((np.array([values[q] for q in qs]) - np.mean([values[q] for q in qs])) ** 2).sum())
                     for qs in fam_of.values())
        v = np.array([values[r["seq_id"]] for r in eval_rows])
        return within / float(((v - v.mean()) ** 2).sum())

    out["within_family_dose_variance_share"] = {"times_seen_last": within_share(x[last]),
                                                "homolog_count": within_share(d_count)}

    # own-set model minus replay-only on each eval family, seed 0, pair-balanced (beside the zero-dose point)
    out["own_minus_replay_only_s0"] = {}
    for e in epochs:
        a, b, z = f1("A", 0, e), f1("B", 0, e), f1("0", 0, e)
        bal = balanced({r["seq_id"]: (a if r["set"] == "A" else b)[r["seq_id"]] - z[r["seq_id"]] for r in eval_rows})
        out["own_minus_replay_only_s0"][str(e)] = summary(bal.mean(), bal[boot].mean(1))

    fs = exp.get("family_spillover")
    if fs and not simulate and all((results / f"28_scores_{key}_{arm}_s{sd}_e{e}_family.tsv").exists()
                                   for e in fs["epochs"] for arm in ("A", "B") for sd in seeds):
        out["family_spillover"] = family_spillover(results, key, seeds, assign, fs, cfg)

    return out


def main():
    config = load_config()
    key = sys.argv[1]
    simulate = "--simulate" in sys.argv
    dcfg = config["training_experiment"]["dose"]
    if key not in dcfg.get("overrides", {}):
        out = analyse(config, key, simulate, dcfg, NOTES)
    else:   # pretraining epoch count unknown: the times-seen scale under each assumed count
        d = {**dcfg, **dcfg["overrides"][key]}
        out = {"model": key, "simulated": simulate, "primary_scale": d["primary_scale"], "notes": NOTES_ASSUMED_EPOCHS,
               "by_assumed_pretraining_epochs": {str(P): analyse(config, key, simulate, {**d, "pretraining_epochs": P}, None)
                                                 for P in d["pretraining_epochs"]}}
    results = repo_path(config["paths"]["results_dir"])
    name = f"40_dose_response_{key}{'_simulated' if simulate else ''}.json"
    path = results / name
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    write_meta(path, config, packages=["numpy"])


if __name__ == "__main__":
    main()
