"""Tables 1-4 and Supplementary Tables S1-S10 of the paper, from committed results.

Usage: python scripts/47_tables.py   (after scripts 46, 25, 48 and 49; environment.yml)

Writes tables.output_dir/<table>.csv and <table>.md for each table (cells as printed in the paper), plus
results/tables/47_tables.meta.json. Every cell comes from a results/ file named in the builder below,
except Supplementary Table S3, which reads the hit table of script 13 (tables.hit_identity.corpus).

Number formats: F1 effects and slopes to 3 decimals (exposure slopes per 10x homologs = stored
per-ln estimate x ln 10); size interactions to 4 decimals per natural-log homolog per log10
parameter, as stored; P values to 2 significant figures, permutation P (999 refits) to 3 decimals.
"""
import csv
import json
import math
from collections import defaultdict

import numpy as np

from rnalm_exposure.config import load_config, repo_path
from rnalm_exposure.meta import write_meta
from rnalm_exposure.queries import query_sequences

LN10 = math.log(10)
MINUS = "−"
LABELS = {"rna_fm": "RNA-FM", "rinalmo_micro": "RiNALMo micro", "rinalmo_mega": "RiNALMo mega",
          "rinalmo_giga": "RiNALMo giga", "aido_rna_650m": "AIDO.RNA 650M", "aido_rna_1.6b": "AIDO.RNA 1.6B",
          "rna_km": "RNA-km", "ernie_rna": "ERNIE-RNA", "ernie_rna_layer0": "ERNIE-RNA pairing prior only (floor)",
          "aido_dna_300m": "AIDO.DNA-300M (floor)", "rna_msm": "RNA-MSM (single sequence)"}
EIGHT = ["rna_fm", "rinalmo_micro", "rinalmo_mega", "rinalmo_giga", "aido_rna_650m", "aido_rna_1.6b", "rna_km",
         "ernie_rna"]
TRAINED = ["rinalmo_micro", "rinalmo_mega", "rna_fm", "ernie_rna"]
RECOVERY = ["rna_fm", "rinalmo_micro", "rinalmo_mega", "rinalmo_giga", "aido_rna_650m", "aido_rna_1.6b",
            "aido_dna_300m"]
CORPUS_LABELS = {"rna_fm": "RNA-FM", "rinalmo": "RiNALMo", "aido_rna": "AIDO.RNA", "rna_km": "RNA-km",
                 "ernie_rna": "ERNIE-RNA", "next_release": "Next release (18.0)", "post_snapshot": "Placebo"}
SET_LABELS = {"archiveii": "ArchiveII", "bprna_ts0": "bpRNA-TS0", "bprna_new": "bpRNA-new",
              "archive_nofam": "Archive-NoFam"}
# how each model drew its pretraining sequences (model papers; Methods)
SAMPLING = {"rna_fm": "single sequences", "rinalmo": "one sequence per 70% cluster per epoch",
            "aido_rna": "single sequences", "rna_km": "80% clusters with equal probability",
            "ernie_rna": "single sequences (records of the file)"}
CORPUS_TEXT = {"rna_fm": "RNAcentral 19.0 active", "rinalmo": "RNAcentral 22.0 active + Rfam 14.9 + RefSeq 216 NR_/XR_",
               "aido_rna": "RNAcentral 24.0 active + inactive", "rna_km": "RNAcentral 22.0 active (approximation)",
               "ernie_rna": "authors' pretraining file (Figshare dataset0)"}


# ---------- formatting ----------

def num(x, d=3, sign=True):
    """Signed number with a true minus; a value that rounds to zero keeps its sign only if negative
    and sign is False (interval bounds, as in '[-0.000, 0.006]')."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    s = f"{abs(x):.{d}f}"
    if x < 0 and (float(s) != 0 or not sign):
        return MINUS + s
    if sign and float(s) != 0:
        return "+" + s
    return s


def est(e, d=3, scale=1.0, sign=True):
    """'+0.045 [0.025, 0.067]' from a dict with estimate, ci_low, ci_high (sign=False for ratios)."""
    return (f"{num(e['estimate'] * scale, d, sign)} "
            f"[{num(e['ci_low'] * scale, d, False)}, {num(e['ci_high'] * scale, d, False)}]")


def pval(p):
    """Two significant figures; P values that are exact multiples of 1/10,000 (sign-flip tests) keep
    their four decimals; below 10^-4, scientific notation."""
    if p is None:
        return "n/a"
    if p >= 0.995:
        return "1.0"
    if p < 0.001 and abs(p * 10000 - round(p * 10000)) < 1e-9 and p >= 1e-4:
        return f"{p:.4f}"
    if p >= 1e-4:
        return f"{p:#.2g}"
    m, e = f"{p:.1e}".split("e")
    sup = str(int(e)).replace("-", "⁻").translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{m} × 10{sup}"


def perm(p):
    return f"{p:.3f}" if p < 0.995 else "1.0"


def count(n):
    return f"{int(n):,}"


def f3(x):
    return f"{x:.3f}"


# ---------- output ----------

class Tables:
    def __init__(self, out_dir):
        self.out_dir, self.written = out_dir, []

    def write(self, name, title, header, rows, notes=""):
        with open(self.out_dir / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        lines = [f"**{title}**", ""] if title else []
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        if notes:
            lines += ["", notes]
        (self.out_dir / f"{name}.md").write_text("\n".join(lines) + "\n")
        self.written.append(name)


# ---------- inputs ----------

class Results:
    def __init__(self, config):
        self.config, self.dir = config, repo_path(config["paths"]["results_dir"])
        self._cache = {}

    def json(self, name):
        if name not in self._cache:
            self._cache[name] = json.loads((self.dir / f"{name}.json").read_text())
        return self._cache[name]

    def tsv(self, name):
        with open(self.dir / name) as f:
            return list(csv.DictReader(f, delimiter="\t"))

    def model_file(self, prefix, model):
        """The script 08/09/17 output that holds a model (outputs are split by implementation)."""
        for impl in ("multimolecule", "genbio", "rnakm"):
            d = self.json(f"{prefix}_{impl}")
            if model in d["models"]:
                return d["models"][model]
        raise KeyError(model)

    def test_f1(self, model, readout="primary"):
        if (model, readout) not in self._cache:
            self._cache[(model, readout)] = {r["seq_id"]: float(r["f1"]) for r in self.tsv(f"18_test_scores_{model}.tsv")
                                             if r["readout"] == readout}
        return self._cache[(model, readout)]

    def homologs(self, corpus):
        return {r["seq_id"]: int(r["homologs"]) for r in self.tsv(f"13_exposure_{corpus}.tsv")}

    def corpus(self, model):
        return self.config["validation"]["exposure_corpus"][model]

    def dose_block(self, model, assumed=None):
        """Script 40's output; models with assumed pretraining epoch counts hold one block per count
        (entries on the homolog-count scale and replay-only contrasts are the same in every block)."""
        d = self.json(f"40_dose_response_{model}")
        if "by_assumed_pretraining_epochs" not in d:
            return d
        blocks = d["by_assumed_pretraining_epochs"]
        return blocks[str(assumed)] if assumed is not None else next(iter(blocks.values()))

    def eval_rows(self, model):
        own = model in self.config["training_experiment"].get("model_data", {})
        return self.tsv(f"26_eval_sequences_{model}.tsv" if own else "26_eval_sequences.tsv")


def slope(term):
    return {k: term[k] * LN10 for k in ("estimate", "ci_low", "ci_high")}


# ---------- main tables ----------

def table1(R, T):
    pub = R.config["tables"]["published_corpus"]
    clusters = R.json("21_cluster_counts_rinalmo")["clusters"]
    rows = []
    for m in EIGHT:
        c = R.corpus(m)
        built = R.json(f"11_corpus_{c}")["sequences"]
        params = count(R.model_file("08_model_memory", m)["parameters"])
        rep = R.model_file("09_wang_reproduction", m)
        dedup = R.config["corpora"][c].get("dedup", "containment")
        b = count(built) + (f" ({count(clusters)} clusters)" if c == "rinalmo" else "")
        p = pub[c]
        ps = count(p["sequences"]) + (f" ({count(p['clusters'])} clusters)" if "clusters" in p else "")
        rows.append([LABELS[m], params + (" (encoder)" if m == "rna_km" else ""), CORPUS_TEXT[c], dedup, b, ps,
                     SAMPLING[c], f"{f3(rep['median_f1'])} ({f3(rep['target']['median_f1'])})"])
    T.write("table1", "Table 1. Models, reconstructed corpora and reproduction of Wang et al. (2026).",
            ["Model", "Parameters", "Exposure corpus", "Deduplication", "Sequences (rebuilt)",
             "Sequences (published)", "Pretraining sampling", "Median F1, ours (Wang et al.)"], rows,
            "Containment: 100% identity by exact containment on both strands (the rule of CD-HIT-EST -c 1.0 -r 1); "
            "exact: identical sequences removed (SeqKit rmdup -s). Published sizes are the round numbers the model "
            "papers give (RNA-km: 512-nt fragments). Median F1 on Wang et al.'s 70 TS structures with heads chosen "
            "on VL1, as they chose them; Wang et al.'s values in parentheses. RiNALMo micro, mega and giga share one "
            "corpus, and AIDO.RNA 650M and 1.6B share another.")


def table2(R, T):
    A = R.json("19_analysis_real")["models"]
    rows = []

    def row(label, fit, f1, permutation=True):
        t = fit["terms"]["log_homologs"]
        pm = fit.get("permutation") if permutation else None
        rows.append([label, count(fit["n"]), count(fit["n_families"]), f3(np.median(list(f1.values()))),
                     est(slope(t)), pval(t["p"]),
                     f"{perm(pm['log_homologs']['p'])} ({pm['log_homologs']['k']})" if pm else "not run",
                     count(pm["refits_singular"]) if pm else "n/a"])

    for m in EIGHT:
        row(LABELS[m] + (" (up to 512 nt)" if m == "rna_km" else ""), A[m]["main"], R.test_f1(m))
    row("RNA-km, all lengths", A["rna_km"]["all_lengths"], R.test_f1("rna_km"), permutation=False)
    row("ERNIE-RNA, APC off", A["ernie_rna"]["readout_apc_off"], R.test_f1("ernie_rna", "apc_off"), permutation=False)
    row(LABELS["ernie_rna_layer0"], A["ernie_rna_layer0"]["main"], R.test_f1("ernie_rna_layer0"))
    dna = R.test_f1("aido_dna_300m")
    rows.append([LABELS["aido_dna_300m"], count(len(dna)), "n/a", f3(np.median(list(dna.values()))), "not fitted",
                 "n/a", "n/a", "n/a"])
    T.write("table2", "Table 2. Exposure slopes from the main mixed model.",
            ["Model", "n", "Family groups", "Median test F1", "Slope per 10× homologs [95% CI]",
             "P (Satterthwaite)", "Permutation P (k)", "Singular refits (of 999)"], rows,
            "Model: F1 ~ log homologs + ViennaRNA F1 + log length + test set + (1 + log homologs | family), REML. "
            "P: two-sided Satterthwaite t test. Permutation P: exposure shuffled within families, 999 refits, "
            "p = (k + 1)/1,000, with k the refits whose |t| reached the observed value. Median test F1 is over all "
            "10,063 test sequences with the frozen head of the row's readout. The APC-off and all-length fits are "
            "sensitivity fits and received no permutation test.")


def table3(R, T):
    epochs = sorted(R.config["training_experiment"]["training"]["checkpoints_at_epochs"])
    last = str(epochs[-1])
    rows = []
    for m in TRAINED:
        t29 = R.json(f"29_training_analysis_{m}")
        d40 = R.dose_block(m)
        delta = np.median([float(r["delta_log_exposure"]) for r in R.eval_rows(m)])
        if "by_assumed_pretraining_epochs" in R.json(f"40_dose_response_{m}"):
            blocks = R.json(f"40_dose_response_{m}")["by_assumed_pretraining_epochs"]
            mult = " / ".join(f"{blocks[p]['dose_multiple'][last]['median']:.1f}×" for p in blocks)
            mult = f"epoch {last}: {mult} at {' / '.join(blocks)} assumed epochs"
        else:
            mult = ", ".join(f"{d40['dose_multiple'][str(e)]['median']:.1f}×" for e in epochs)
        g = t29["generic_effect_sentinel_f1"]
        cells = [LABELS[m], f"{delta:.2f}", mult]
        cells += [est(t29["by_checkpoint"][str(e)]) for e in epochs]
        cells += [pval(t29["by_checkpoint"][last]["p_sign_flip"]), est(t29["manipulation_check_loss"]),
                  f"{num(g['B_minus_A_s0'])} / {num(g['B_minus_A_s1'])}",
                  est(d40["zero_dose_other_minus_replay_only_s0"][last]), est(d40["own_minus_replay_only_s0"][last]),
                  t29["verdict"]]
        rows.append(cells)
        if "secondary_readouts" in t29:
            for readout, s in t29["secondary_readouts"].items():
                rows.append([f"{LABELS[m]}, {readout.replace('_', ' ').replace('apc', 'APC')}", "", ""]
                            + [est(s["by_checkpoint"][str(e)]) for e in epochs]
                            + [pval(s["last"]["p_sign_flip"]), "", "", "", "", "outside the verdict"])
    for m in ("rinalmo_giga", "aido_rna_650m", "aido_rna_1.6b"):
        rows.append([LABELS[m]] + ["pending"] * (len(rows[0]) - 1))
    T.write("table3", "Table 3. Continued training with injected homologs: own-set minus other-set F1 by injected epoch.",
            ["Model", "Homolog-count dose (median Δ ln)", "Median dose multiple",
             *[f"Epoch {e}" for e in epochs], f"P (epoch {last})", f"Masked-token loss, own − other (nats, epoch {last})",
             "Sentinel F1, B − A (seed 0 / 1)", f"Other set − replay only (epoch {last})",
             f"Own set − replay only (epoch {last})", "Verdict"], rows,
            "Estimates are pair-balanced means over 14 pairs (36 families) of the per-family difference in mean F1 "
            "between the model trained on the family's set and the model trained on the other set (frozen primary "
            "head, both seeds), with 95% pair-bootstrap intervals (10,000 resamples) and two-sided sign-flip P "
            "(9,999 flips). Homolog-count dose: median over the 562 evaluation sequences of ln(1 + corpus + injected "
            "homologs) − ln(1 + corpus homologs). Dose multiple: median of injected over original presentations "
            "at epochs 1, 2, 4 and 8 (RiNALMo, 6 pretraining epochs, clusters among corpus homologs); RNA-FM and "
            "ERNIE-RNA under 1, 5 or 20 assumed pretraining epochs. Replay-only contrasts use seed 0. "
            "RiNALMo giga and AIDO.RNA have not been trained.")


def table4(R, T):
    A, S = R.json("19_analysis_real")["models"], R.json("23_shape_checks")
    rec = R.json("32_recovery_analysis")["models"]
    order = ["rinalmo_micro", "rinalmo_mega", "rinalmo_giga", "rna_km", "rna_fm", "aido_rna_650m", "aido_rna_1.6b",
             "ernie_rna"]
    rows = [["Pretraining sampling"] + [SAMPLING[R.corpus(m)] for m in order],
            ["Within-family permutation P (main fit)"] + [perm(A[m]["main"]["permutation"]["log_homologs"]["p"]) for m in order],
            ["Held-out-family boosting, within-family permutation P"]
            + [perm(S[m]["boosting"]["permutation"]["within_family"]["p"]) for m in order],
            ["Masked-letter loss gap, unseen − seen (nats)"] + [est(rec[m]["loss"]["all"]) if m in rec else "not run" for m in order]]
    slope_row = ["Continued training: within-family dose slope at epoch 8"]
    for m in order:
        if m not in TRAINED:
            slope_row.append("not trained" if m in ("rinalmo_giga", "aido_rna_650m", "aido_rna_1.6b") else "not run")
            continue
        scale = "times_seen" if m.startswith("rinalmo") else "homolog_count"
        slope_row.append(est(R.dose_block(m)["within_family_last"][scale]))
    rows.append(slope_row)
    T.write("table4", "Table 4. Evidence of a within-family exposure effect, by how each model sampled its corpus.",
            ["Measure"] + [LABELS[m] for m in order], rows,
            "Boosting: gradient boosting on ViennaRNA F1, log length and test set with and without exposure, "
            "fivefold cross-validation grouped by family; P from 999 within-family shuffles of exposure. Loss gap: "
            "family-bootstrap 95% CI over 2,000 matched pairs. Within-family dose slope: per-sequence gain on dose, "
            "both centred within family, with 95% pair-bootstrap CI; times-seen dose for RiNALMo, homolog-count dose "
            "for RNA-FM and ERNIE-RNA. RNA-km's released code defines no training loss.")


# ---------- supplementary tables ----------

def table_s1(R, T):
    fp, ref = R.json("06_corpus_fingerprints"), R.json("06_corpus_fingerprints")["reference"]
    rows = []
    for name, c in fp["candidates"].items():
        d = R.json(f"05_dedup_{name}")
        L = c["letters"]
        label = name.replace("_active_inactive", " active + inactive").replace("_species_specific", " species-specific")
        rows.append([label.replace("_", " "), count(d["input_records"]), count(c["sequences"]),
                     f"{100 * (c['sequences'] / ref['sequences'] - 1):+.2f}%".replace("-", MINUS),
                     count(c["min_length"]), count(c["q1"]), count(c["median"]), count(c["q3"]), count(c["max_length"]),
                     f"{c['mean_length']:.1f}", count(c["under_1023"]), f"{L['X']} / {L['I']} / {L['F']}"])
    L = ref["letters"]
    rows.append(["Published (Shen et al., 2024)", "about 27 million", count(ref["sequences"]), "", count(ref["min_length"]),
                 count(ref["q1"]), count(ref["median"]), count(ref["q3"]), count(ref["max_length"]),
                 f"{ref['mean_length']:.1f}", count(ref["under_1023"]), f"{L['X']} / {L['I']} / {L['F']}"])
    T.write("table_s1a", "Supplementary Table S1. a, RNA-FM corpus candidates after deduplication by containment.",
            ["Candidate", "Records", "Sequences", "vs published", "Min", "Q1", "Median", "Q3", "Max", "Mean",
             "Under 1,023 nt", "X / I / F"], rows,
            "Lengths in nt. Published values from the RhoFold+ Supplementary Information (Shen et al., 2024).")
    rows = []
    for m in ["rna_fm", "rinalmo_micro", "rinalmo_mega", "rinalmo_giga", "aido_rna_650m", "aido_rna_1.6b", "rna_km",
              "ernie_rna", "rna_msm"]:
        r = R.model_file("09_wang_reproduction", m)
        t = r["target"]
        rows.append([LABELS[m], f"{r['layer']}, {r['head']}, {r['threshold']:.3f}",
                     f"{f3(r['median_f1'])} ({f3(t['median_f1'])})", f"{f3(r['mean_f1'])} ({f3(t['mean_f1'])})",
                     f"{f3(r['median_mcc'])} ({f3(t['median_mcc'])})"])
    T.write("table_s1b", "Supplementary Table S1. b, Reproduction of Wang et al. (2026).",
            ["Model", "Layer, head, threshold (chosen on VL1)", "Median F1 (Wang)", "Mean F1 (Wang)", "Median MCC (Wang)"],
            rows, "70 TS structures. Wang et al.'s values from their Supplementary Table 4 in parentheses; RNA-MSM's are "
                  "with multiple sequence alignments, ours with single sequences. ERNIE-RNA's layer is its map index.")


def table_s2(R, T):
    ts, fam, vi = R.json("12_test_sets")["per_set"], R.json("15_families")["per_set"], R.json("14_vienna")["per_set"]
    rows = []
    for s, d in ts.items():
        rows.append([SET_LABELS[s], count(d["files"]), count(d.get("non_acgu", 0)), count(d.get("over_length_cutoff", 0)),
                     count(d.get("no_reference_pairs", 0)), count(d.get("duplicate_within_set", 0)),
                     count(d.get("duplicate_within_set_conflicting", 0)), count(d.get("duplicate_across_sets", 0)),
                     count(d["kept"]), count(fam[s]["with_family"]), count(fam[s]["families"]), f3(vi[s]["mean_f1"])])
    rows.append(["All", count(sum(d["files"] for d in ts.values())), "", "", "", "", "", "",
                 count(sum(d["kept"] for d in ts.values())), count(sum(fam[s]["with_family"] for s in ts)), "", ""])
    T.write("table_s2a", "Supplementary Table S2. a, Test-set filtering.",
            ["Test set", "Files", "Non-ACGU", "Over 1,022 nt", "No reference pairs", "Within-set duplicates",
             "Conflicting copies", "Shared with an earlier set", "Kept", "With Rfam family", "Rfam families",
             "ViennaRNA mean F1"], rows,
            "Removed counts are files. Filters ran in the order of the columns. Families: lowest-E-value cmscan hit at "
            "E ≤ 1 (Infernal 1.1.4, Rfam 15.0).")
    corpora = ["rna_fm", "rinalmo", "aido_rna", "rna_km", "ernie_rna", "next_release", "post_snapshot"]
    hom = {c: R.homologs(c) for c in corpora}
    test_ids = list(R.test_f1("rna_fm"))
    rows = []
    for s in ts:
        ids = [i for i in test_ids if i.split(":", 1)[0] == s]
        rows.append([SET_LABELS[s], count(len(ids))] + [count(np.median([hom[c][i] for i in ids])) for c in corpora])
    rows.append(["All", count(len(test_ids))] + [count(np.median([hom[c][i] for i in test_ids])) for c in corpora])
    exact = [count(R.json(f"16_exposure_checks_{c}")["exact_match"]) if (R.dir / f"16_exposure_checks_{c}.json").exists()
             else "" for c in corpora]
    rows.append(["Queries contained verbatim (of 10,173)", ""] + exact)
    withh = [count(R.json(f"13_exposure_{c}")["with_homologs"]) for c in corpora]
    rows.append(["Queries with at least one homolog (of 10,173)", ""] + withh)
    T.write("table_s2b", "Supplementary Table S2. b, Median homolog count of the test sequences in each corpus.",
            ["Test set", "Sequences"] + [CORPUS_LABELS[c] for c in corpora], rows,
            "Homolog: corpus sequence ≥ 80% identical over ≥ 80% of the query's length. The last two rows "
            "count all 10,173 queries (test sequences and the 110 selection-pool sequences). Next release: RNAcentral "
            "18.0 active (RNA-FM); placebo: sequences added to RNAcentral after every training snapshot.")


def table_s3(R, T):
    spec = R.config["tables"]["hit_identity"]
    lengths = {q: len(s) for q, s in query_sequences(R.config).items()}
    edges = spec["length_bins"]
    lo, hi = spec["identity_band"]
    stats = defaultdict(lambda: {"hits": 0, "band": 0, "high": 0, "queries": set()})
    exp_dir = repo_path(R.config["paths"]["exposure_dir"].format(processed_dir=R.config["paths"]["processed_dir"]))
    bin_of = {q: max(i for i, e in enumerate(edges) if L >= e) for q, L in lengths.items()}
    for line in open(exp_dir / spec["corpus"] / "hits.tsv"):
        q, _, ident = line.split("\t", 3)[:3]
        x = float(ident)
        s = stats[bin_of[q]]
        s["hits"] += 1
        s["band"] += lo <= x <= hi
        s["high"] += x >= spec["high_identity"]
        s["queries"].add(q)
    names = [f"{e}–{edges[i + 1] - 1}" if i + 1 < len(edges) else f"≥ {e}" for i, e in enumerate(edges)]
    names[0] = f"< {edges[1]}"
    rows = []
    for i, n in enumerate(names):
        s = stats[i]
        nq = sum(1 for L in lengths.values() if (L >= edges[i]) and (i + 1 == len(edges) or L < edges[i + 1]))
        rows.append([n, count(nq), count(len(s["queries"])), count(s["hits"]),
                     f"{100 * s['band'] / s['hits']:.1f}%" if s["hits"] else "n/a",
                     f"{100 * s['high'] / s['hits']:.1f}%" if s["hits"] else "n/a"])
    T.write("table_s3", f"Supplementary Table S3. Identity of homolog hits by query length ({CORPUS_LABELS[spec['corpus']]} corpus).",
            ["Query length (nt)", "Queries", "Queries with a homolog", "Hits",
             f"Hits at {lo:.2f}–{hi:.2f} identity", f"Hits at ≥ {spec['high_identity']:.2f} identity"], rows,
            "All 10,173 queries; hits are distinct corpus sequences ≥ 80% identical over ≥ 80% of the query "
            "(MMseqs2, E ≤ 10, at least one exact 15-mer). For short queries the E-value cutoff removes the "
            "lower identity band, so counts are lower bounds there.")


def table_s4(R, T):
    A = R.json("19_analysis_real")["models"]
    fits = [("main", "Main"), ("no_dataset_term", "No test-set term"),
            ("dataset_slopes", "Test set × exposure (average slope)"), ("min_length_50", "Without sequences < 50 nt"),
            ("min_length_40", "Without sequences < 40 nt"), ("readout_one_pair_per_base", "One pair per base"),
            ("readout_apc_off", "APC off"), ("next_release", "Next release (RNAcentral 18.0)"),
            ("all_lengths", "All lengths")]
    rows = []
    for m in EIGHT + ["ernie_rna_layer0"]:
        for key, label in fits:
            fit = A[m].get(key)
            if not isinstance(fit, dict) or "terms" not in fit:
                continue
            t = fit["terms"]["log_homologs"]
            rows.append([LABELS[m], label, count(fit["n"]), est(slope(t)), pval(t["p"])])
    T.write("table_s4a", "Supplementary Table S4. a, Sensitivity fits of the main model.",
            ["Model", "Fit", "n", "Slope per 10× homologs [95% CI]", "P"], rows,
            "Same formula and random effects as the main fit unless named. RNA-km's main fit uses sequences up to "
            "512 nt. Each readout variant uses its own frozen head and threshold. Sensitivity fits received no "
            "permutation test.")
    rows = []
    for m in EIGHT:
        r = A[m]["placebo"]["correlation"]
        rows.append([LABELS[m], CORPUS_LABELS["post_snapshot"], f3(r),
                     "not fitted (|r| > 0.7)" if A[m]["placebo"]["status"].startswith("not fitted") else A[m]["placebo"]["status"]])
    rows.append(["RNA-FM", "Next release (18.0) vs 19.0", f"{A['rna_fm']['next_release']['correlation_with_log_homologs']:.5f}", ""])
    T.write("table_s4b", "Supplementary Table S4. b, Correlation of the placebo and next-release counts with exposure.",
            ["Model", "Count", "Pearson r with log homologs", "Placebo term"], rows,
            "The placebo term was to be fitted only if |r| ≤ 0.7 (Dormann et al., 2013), a limit set before any "
            "data existed.")
    H = R.json("48_alternative_head_fits")
    rows = []
    for m in EIGHT:
        f = H[m]["fits"]
        t = {k: f[k]["terms"]["log_homologs"] for k in f}
        rows.append([LABELS[m], count(f["alternative_head"]["n"]), est(slope(t["frozen_head"])),
                     est(slope(t["alternative_head"])), pval(t["alternative_head"]["p"]), est(slope(t["difference"])),
                     pval(t["difference"]["p"])])
    T.write("table_s4c", "Supplementary Table S4. c, Main model with the alternative head.",
            ["Model", "n", "Frozen head, slope per 10× homologs [95% CI]", "Alternative head, slope per 10× homologs [95% CI]",
             "P", "Alternative − frozen [95% CI]", "P"], rows,
            "The main model fitted to F1 from each head on the same sequences. The last two columns give the exposure "
            "slope of the same model fitted to each sequence's difference in F1 (alternative head minus frozen head). "
            "The alternative head is the frozen head's selection rule applied to the high-exposure half of the pool "
            "(Supplementary Table S10). These fits received no permutation test.")


def table_s5(R, T):
    A, J = R.json("19_analysis_real")["models"], R.json("19_analysis_real")["joint_models"]
    rows = []
    for m in EIGHT + ["ernie_rna_layer0"]:
        sf = A[m]["same_family"]
        t = sf["terms"]["log_homologs"]
        cc = A[m].get("cluster_count", {})
        if "terms" in cc:
            c = cc["terms"]["log_homologs"]
            cl = [est(slope(c)), pval(c["p"])]
        else:
            cl = ["n/a", ""]
        rows.append([LABELS[m], count(sf["n"]), count(sf["n_families"]), sf["step"].replace("_", " "), est(slope(t)), pval(t["p"]),
                     f"{sf['correlation_with_log_homologs']:.2f}"] + cl)
    T.write("table_s5a", "Supplementary Table S5. a, Family-level exposure measures.",
            ["Model", "n", "Family groups", "Random effects", "Same-family slope per 10× [95% CI]", "P",
             "r with log homologs", "Cluster-count slope per 10× [95% CI]", "P"], rows,
            "Same-family count: corpus sequences RNAcentral's Rfam scan assigns to the query's family (releases 19.0, "
            "21.0, 22.0 and 24.0), ln(1 + count), on the sequences with a value. Cluster count: distinct 70% linclust "
            "clusters among a query's homologs (RiNALMo corpus). Random effects 'full' = correlated intercept and "
            "slope; otherwise the step the fallback reached.")
    rows = []
    specs = [("main", "without by-family size slopes"), ("by_family_size_slopes", "with by-family size slopes"),
             ("size_categories", "size as three categories")]
    for j, name in (("rinalmo", "RiNALMo (micro, mega, giga)"), ("aido_rna", "AIDO.RNA (650M, 1.6B)")):
        for key, label in specs:
            fit = J[j].get(key)
            if not fit:
                continue
            pm = fit.get("permutation", {})
            for term, t in fit["terms"].items():
                if not term.startswith("log_homologs:"):
                    continue
                tl = term.replace("log_homologs:size_categoryrinalmo_", "exposure × ").replace("log_homologs:size", "exposure × size")
                rows.append([name, label, count(fit["n"]), tl, est(t, 4), pval(t["p"]),
                             perm(pm[term]["p"]) if term in pm else "not run"])
    T.write("table_s5b", "Supplementary Table S5. b, Joint size models.",
            ["Joint model", "Specification", "Rows", "Term", "Estimate [95% CI]", "P", "Permutation P"], rows,
            "Stacked sizes with f1 ~ log homologs × size + ViennaRNA F1 + log length + test set + (1 + log "
            "homologs | family) + (1 | sequence); size = centred log10 parameter count, so the interaction is per "
            "natural-log homolog per log10 parameter. 'With by-family size slopes' adds family slopes for size and "
            "the interaction. Size categories: interaction of exposure with mega and giga against micro. Permutation: "
            "999 within-family shuffles, each sequence keeping one shuffled value across sizes.")
    I42 = R.json("42_joint_size_influence")
    names = {}
    with open(R.dir / "15_families.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            names[r["family"]] = r["family_name"]
    rows = []
    for j, name in (("rinalmo", "RiNALMo"), ("aido_rna", "AIDO.RNA")):
        for key, fit in I42[j].items():
            dropped = fit["dropped"] if isinstance(fit["dropped"], list) else [fit["dropped"]]
            label = ("none" if not dropped else
                     "all five" if len(dropped) > 1 else f"{dropped[0]} ({names.get(dropped[0], '').replace('_', ' ')})")
            rows.append([name, label, f"{100 * fit['share_of_rows_dropped']:.1f}%", count(fit["n"]),
                         est(fit["terms"]["log_homologs:size"], 4), pval(fit["terms"]["log_homologs:size"]["p"])])
    T.write("table_s5c", "Supplementary Table S5. c, Joint models without by-family size slopes, leaving out the five largest families.",
            ["Joint model", "Families left out", "Share of rows", "Rows", "Exposure × size [95% CI]", "P"], rows,
            "The five families with the most test sequences, left out one at a time and together.")


def alternative_head_bins(R, m):
    """Mean F1 of the high-exposure-half head and of the frozen head by homolog bin (script 25 and 18)."""
    alt = {r["seq_id"]: float(r["f1"]) for r in R.tsv(f"25_alternative_head_{m}.tsv")}
    frozen, hom = R.test_f1(m), R.homologs(R.corpus(m))
    edges = [0, 1, 10, 100, 1000, 10000, 100000]
    out = []
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else math.inf
        ids = [s for s in alt if lo <= hom[s] < hi]
        out.append({"lo": lo, "hi": hi, "n": len(ids), "alt": float(np.mean([alt[s] for s in ids])),
                    "frozen": float(np.mean([frozen[s] for s in ids]))})
    return out


def bin_label(lo, hi):
    if lo == 0 and hi == 1:
        return "0"
    return f"≥ {lo:,}" if hi == math.inf else f"{lo:,}–{hi - 1:,}"


def table_s6(R, T):
    S = R.json("23_shape_checks")
    rows = []
    for m in EIGHT + ["ernie_rna_layer0"]:
        s = S[m]
        curve = {c["homologs"]: c for c in s["gamm"]["curve"]}
        b, bo = s["beta"], s["boosting"]
        rows.append([LABELS[m], f"{s['gamm']['edf']:.2f}", num(s['gamm']['aic_smooth'] - s['gamm']['aic_linear'], 1),
                     num(curve[999]["gain"]), num(curve[99999]["gain"]), f"{num(b['f1_per_10x'])} ({pval(b['p'])})",
                     num(bo["mean_gain"]), perm(bo["permutation"]["within_family"]["p"]), perm(bo["permutation"]["global"]["p"])])
    T.write("table_s6a", "Supplementary Table S6. a, Shape of the exposure effect.",
            ["Model", "GAMM edf", "AIC, smooth − linear", "GAMM gain at 999 homologs", "GAMM gain at 99,999 homologs",
             "Beta model, F1 per 10× (P)", "Boosting held-out R² gain", "Within-family P", "Global P"], rows,
            "GAMM: mgcv bam with s(log homologs, k = 8), the main covariates, a family random intercept and a centred "
            "family random slope; gains relative to zero homologs. Beta mixed model (glmmTMB): slope converted to F1 "
            "per 10× at the mean. Boosting: mean gain in held-out R² from adding exposure, fivefold "
            "GroupKFold by family, with within-family and global permutation nulls (999 each).")
    bins = [e["bin"] for e in S["rna_fm"]["bins"]["estimates"]]
    rows = []
    for m in EIGHT + ["ernie_rna_layer0"]:
        e = {x["bin"]: x for x in S[m]["bins"]["estimates"]}
        n = S[m]["bins"]["n"]
        rows.append([LABELS[m]] + [f"{num(e[b]['estimate'])} ({count(n[b])})" for b in bins] + [count(n["1"])])
    T.write("table_s6b", "Supplementary Table S6. b, Exposure in count bins against sequences with one homolog.",
            ["Model"] + [f"{b} homologs" for b in bins] + ["Sequences with 1 homolog"], rows,
            "Fixed-effect estimate of each bin against exactly one homolog (sequences per bin in parentheses), with "
            "the main covariates and a family random intercept.")
    rows = []
    for m in EIGHT:
        for b in alternative_head_bins(R, m):
            rows.append([LABELS[m], bin_label(b["lo"], b["hi"]), count(b["n"]), f3(b["frozen"]), f3(b["alt"]),
                         num(b["alt"] - b["frozen"])])
    T.write("table_s6c", "Supplementary Table S6. c, Head chosen on the high-exposure half of the selection pool against the frozen head.",
            ["Model", "Homologs", "Test sequences", "Frozen head mean F1", "Alternative head mean F1", "Difference"], rows,
            "Mean F1 over the test sequences in each bin of the model's corpus homolog count (Supplementary Fig. S3). "
            "The alternative head is the frozen head's selection rule applied to the high-exposure half of the pool.")


def table_s7(R, T):
    epochs = sorted(R.config["training_experiment"]["training"]["checkpoints_at_epochs"])
    first, last = str(epochs[0]), str(epochs[-1])
    cols = [LABELS[m] for m in TRAINED]
    q = defaultdict(list)
    for m in TRAINED:
        d = R.dose_block(m)
        rin = m.startswith("rinalmo")
        scale = "times_seen" if rin else "homolog_count"
        assumed = list(R.json(f"40_dose_response_{m}").get("by_assumed_pretraining_epochs", {}))
        q["Primary dose scale"].append("times seen" if rin else "homolog count")
        q[f"Gain per unit dose, epoch {first}"].append(est(d["per_checkpoint"][first][f"slope_{scale}"]))
        q[f"Gain per unit dose, epoch {last}"].append(est(d["per_checkpoint"][last][f"slope_{scale}"]))
        obs = d["observational_comparison"][scale]
        q["Observational slope per ln unit (fit)"].append(f"{num(obs['observational']['estimate'], 4)} ({obs['observational']['fit'].replace('_', ' ')})")
        q[f"Ratio to observational slope, epoch {first}"].append(est(obs[first]["ratio"], 2, sign=False))
        q[f"Ratio to observational slope, epoch {last}"].append(est(obs[last]["ratio"], 2, sign=False))
        if assumed:
            blocks = R.json(f"40_dose_response_{m}")["by_assumed_pretraining_epochs"]
            q[f"Ratio, times-seen scale, epoch {last} ({' / '.join(assumed)} assumed epochs)"].append(
                " / ".join(num(blocks[p]['observational_comparison']['times_seen'][last]['ratio']['estimate'], 2, False)
                           for p in assumed))
            q["Pooled through-origin slope, times seen"].append(
                " / ".join(num(blocks[p]["pooled_slope_times_seen"]["estimate"], 4) for p in assumed) + f" ({' / '.join(assumed)} epochs)")
            q["Quadratic term, times seen"].append(
                " / ".join(num(blocks[p]["curvature_times_seen"]["quadratic"]["estimate"], 4) for p in assumed) + f" ({' / '.join(assumed)} epochs)")
        else:
            q[f"Ratio, times-seen scale, epoch {last} (1 / 5 / 20 assumed epochs)"].append("")
            q["Pooled through-origin slope, times seen"].append(est(d["pooled_slope_times_seen"], 4))
            q["Quadratic term, times seen"].append(est(d["curvature_times_seen"]["quadratic"], 4))
        t = d["trend_per_doubling"]
        q["Trend per doubling of passes (P)"].append(f"{est(t)} ({pval(t['p_sign_flip'])})")
        w = d["within_family_last"]
        q[f"Within-family slope, epoch {last}, times seen"].append(est(w["times_seen"]) + ("" if rin else " (1 assumed epoch)"))
        q[f"Within-family slope, epoch {last}, homolog count"].append(est(w["homolog_count"]))
        q[f"Within-family slope, epoch {last}, dose from homologs ≥ 95% identical"].append(
            est(w["homolog_count_high_identity"]) if "homolog_count_high_identity" in w else "not run")
        v = d["within_family_dose_variance_share"]
        q["Within-family share of dose variance"].append(
            f"{v['homolog_count']:.3f}" + (f" (times seen, epoch {last}: {v['times_seen_last']:.3f})" if rin and "times_seen_last" in v else ""))
    T.write("table_s7a", "Supplementary Table S7. a, Dose response.", ["Quantity"] + cols,
            [[k] + v for k, v in q.items()],
            "Pair-balanced quantities with 95% pair-bootstrap intervals (Supplementary Methods, definitions a-e). "
            "Doses in natural-log units. Observational slope: the cluster-count fit for RiNALMo (rescaled to "
            "ln(1 + 6c)) and the main fit otherwise; ratios pair each bootstrap draw with a normal draw of the "
            "observational slope. Continued training at a constant learning rate after the original schedule differs "
            "from pretraining.")
    q = defaultdict(list)
    for m in TRAINED:
        t29, p39 = R.json(f"29_training_analysis_{m}"), R.json(f"39_probe_analysis_{m}")
        for e in (first, last):
            q[f"Frozen head, epoch {e}"].append(est(t29["by_checkpoint"][e]))
            q[f"Probe refitted at each checkpoint, epoch {e}"].append(est(p39["estimates"][f"probe_refit_e{e}"]))
            q[f"Released model's probe, epoch {e}"].append(est(p39["estimates"][f"probe_released_e{e}"]))
        rel = p39["released"]["eval"]
        q["Released model, evaluation mean F1: probe / frozen head"].append(f"{f3(rel['probe_mean_f1'])} / {f3(rel['frozen_head_mean_f1'])}")
        if (R.dir / f"43_head_reselection_{m}.json").exists():
            g = R.json(f"43_head_reselection_{m}")
            key = "f1_own_head_primary"
            q[f"Head re-selected at each checkpoint, epoch {first}"].append(est(g["own_minus_other"][key][first]))
            q[f"Head re-selected at each checkpoint, epoch {last}"].append(est(g["own_minus_other"][key][last]))
            heads = defaultdict(int)
            for ck, s in g["selection"].items():
                heads[f"L{s['primary']['layer']} H{s['primary']['head']}"] += 1
            q["Heads chosen over the 21 checkpoints"].append(", ".join(f"{h} ({n})" for h, n in sorted(heads.items(), key=lambda x: -x[1])))
        else:
            g = R.json("41_prior_checks")
            q[f"Head re-selected at each checkpoint, epoch {first}"].append(est(g["own_minus_other"]["f1_own_head_primary"][first]))
            q[f"Head re-selected at each checkpoint, epoch {last}"].append(est(g["own_minus_other"]["f1_own_head_primary"][last]))
            heads = defaultdict(int)
            for ck, s in g["selection"].items():
                heads[f"map {s['primary']['layer']} H{s['primary']['head']}"] += 1
            q["Heads chosen over the 21 checkpoints"].append(", ".join(f"{h} ({n})" for h, n in heads.items()))
    T.write("table_s7b", "Supplementary Table S7. b, Readouts beyond the frozen head (own set minus other set).",
            ["Readout"] + cols, [[k] + v for k, v in q.items()],
            "Probe: L1 logistic regression (C = 0.15) on every head's contact score, trained on 100 structures from "
            "100 families outside the experiment. Re-selected head: the frozen head's selection rule rerun on each "
            "checkpoint. The 21 checkpoints are the released model, the replay-only model at four epochs and models "
            "A and B at both seeds and four epochs.")
    q = defaultdict(list)
    min_seq = R.config["training_experiment"]["family_spillover"]["min_sequences"]
    med = R.dose_block(TRAINED[0])["family_spillover"]["median_best_identity_zero_dose"]
    med_label = ("No alignment to any injected sequence over 80% of length" if med == 0
                 else f"Best identity to an injected sequence at or below the median ({med:.2f})")
    groups = [("zero_dose", "No injected 80/80 homolog"),
              ("zero_dose_identity_at_or_below_median", med_label),
              (f"zero_dose_families_with_at_least_{min_seq}", f"Families with at least {min_seq} such sequences"),
              ("incidental_dose", "With an injected 80/80 homolog (not evaluation sequences)")]
    for m in TRAINED:
        sp = R.dose_block(m)["family_spillover"]["by_epoch"]
        for e in (first, last):
            for key, label in groups:
                g = sp[e][key]
                q[f"{label}, epoch {e}: estimate"].append(f"{est(g)} ({pval(g['p_sign_flip'])})")
                if key == "zero_dose":
                    q[f"{label}, epoch {e}: evaluation sequences, same pairs"].append(est(g["eval_same_pairs"]))
                    q[f"{label}, epoch {e}: ratio"].append(est(g["ratio_to_eval"], 2, sign=False))
        z = sp[last]["zero_dose"]
        q["Sequences in the estimate, of all without an injected 80/80 homolog (families; pairs)"].append(
            f"{count(z['sequences_in_estimate'])} of {count(z['sequences'])} "
            f"({z['families_in_estimate']} of {z['families']}; {z['pairs']})")
    T.write("table_s7c", "Supplementary Table S7. c, Test sequences of the injected families outside the evaluation set.",
            ["Group"] + cols, [[k] + v for k, v in q.items()],
            "Own-set minus other-set F1 on the injected families' test sequences that were not evaluation sequences, "
            "pair-balanced over the pairs with such sequences on both sides, with 95% pair-bootstrap CI and sign-flip "
            "P; ratio to the evaluation estimate on the same pairs from the same bootstrap draws. Sequences of "
            "families in pairs without such sequences on both sides do not enter the estimate.")


def table_s8(R, T):
    p = R.json("41_prior_checks")
    epochs = sorted(int(e) for e in p["own_minus_other"]["f1_frozen_primary"])
    measures = [("f1_frozen_primary", "F1, frozen head, primary", 3), ("f1_frozen_apc_off", "F1, frozen head, APC off", 3),
                ("precision_primary", "Precision, primary", 3), ("recall_primary", "Recall, primary", 3),
                ("precision_apc_off", "Precision, APC off", 3), ("recall_apc_off", "Recall, APC off", 3),
                ("f1_own_head_primary", "F1, head re-selected per checkpoint, primary", 3),
                ("f1_own_head_apc_off", "F1, head re-selected per checkpoint, APC off", 3),
                ("f1_top_k", "F1, top-K pairs (K = reference pairs)", 3),
                ("prior_r", "Correlation of the frozen map with the pairing score", 4),
                ("prior_drop_primary", "F1 cost of zeroing the pairing score, primary", 4),
                ("prior_drop_apc_off", "F1 cost of zeroing the pairing score, APC off", 4)]
    a = R.json("49_alternative_head_checkpoints")
    alt_head = "map {layer} head {head}".format(**a["alternative_head"])
    other_readouts = {"one_pair_per_base": "one pair per base"}
    alternative = [("f1_alternative_head", f"F1, {alt_head}, primary", 3), ("precision_alternative_head", f"Precision, {alt_head}, primary", 3),
                   ("recall_alternative_head", f"Recall, {alt_head}, primary", 3),
                   ("f1_top_k_alternative_head", f"F1, top-K pairs, {alt_head}", 3)]
    alternative += [(f"f1_{v}", f"F1, {alt_head}, {other_readouts[v]}", 3) for v in a["same_head_readouts"]]
    rows = []
    for key, label, d in measures + alternative:
        source = a if (key, label, d) in alternative else p
        o, lv = source["own_minus_other"][key], source["levels"][key]
        rows.append([label] + [num(o[str(e)]["estimate"], d) for e in epochs[:-1]] + [est(o[str(epochs[-1])], d),
                                                                                      pval(o[str(epochs[-1])]["p_sign_flip"]),
                                                                                      num(lv["released"], d, False),
                                                                                      num(lv[str(epochs[-1])]["replay_only"], d, False)])
    sel = defaultdict(int)
    for ck, s in p["selection"].items():
        for readout, h in s.items():
            sel[(readout, h["layer"], h["head"], h["threshold"])] += 1
    T.write("table_s8", "Supplementary Table S8. ERNIE-RNA diagnostics: own set minus other set by injected epoch.",
            ["Measure"] + [f"Epoch {e}" for e in epochs[:-1]] + [f"Epoch {epochs[-1]} [95% CI]", "P",
                                                                 "Released model, mean over the 37 evaluation families of family means",
                                                                 f"Replay-only model, epoch {epochs[-1]}"], rows,
            "Pair-balanced estimates as in Table 3, with 95% pair-bootstrap CI and sign-flip P at the last epoch. "
            "Levels (last two columns) are the mean over the 37 evaluation families of each family's mean, not the "
            "mean over the 562 sequences. Head selection repeated on all 21 checkpoints chose "
            + "; ".join(f"{r.replace('_', ' ').replace('apc', 'APC')}: map {l} head {h}, threshold {t:.1f} ({n} of 21)"
                        for (r, l, h, t), n in sel.items()) + ". "
            + f"M{alt_head[1:]} at threshold {a['alternative_head']['threshold']:.1f} is the head chosen on the high-exposure "
            "half of the validation pool"
            + "".join(f"; the frozen {other_readouts[v]} readout uses the same map and head at threshold {f['threshold']:.3f}"
                      for v, f in a["same_head_readouts"].items()) + ".")


def table_s9(R, T):
    rec, cl, vb = R.json("32_recovery_analysis"), R.json("33_recovery_by_cluster_size"), R.json("36_verbatim_analysis")
    rows = []
    for m in RECOVERY:
        L = rec["models"][m]["loss"]
        dna = rec["minus_dna_control"].get(m, {}).get("loss", {}).get("all")
        rows.append([LABELS[m], f"{est(L['all'])} ({pval(L['all']['p_sign_flip'])})",
                     f"{num(L['adjusted_for_homologs']['estimate'])} ({pval(L['adjusted_for_homologs']['p_sign_flip'])})",
                     f"{num(L['balanced_homologs']['estimate'])} ({pval(L['balanced_homologs']['p_sign_flip'])})"]
                    + [f"{num(L[k]['estimate'])} ({pval(L[k]['p_sign_flip'])})" for k in
                       ("unseen_identity_below_0.95", "unseen_identity_0.95_to_0.99", "unseen_identity_0.99_and_above")]
                    + [f"{num(dna['estimate'])} ({pval(dna['p_sign_flip'])})" if dna else "n/a"])
    ib = rec["identity_bins"]
    T.write("table_s9a", "Supplementary Table S9. a, Masked-letter loss gap (unseen minus seen, nats per masked letter).",
            ["Model", "All pairs [95% CI] (P)", "Homolog-adjusted (P)", f"Homolog-balanced, {rec['balanced_pairs']} pairs (P)",
             f"Unseen identity < 0.95, {ib['below_0.95']} pairs (P)", f"0.95–0.99, {ib['0.95_to_0.99']} pairs (P)",
             f"≥ 0.99, {ib['0.99_and_above']} pairs (P)", "Minus the DNA control (P)"], rows,
            f"{rec['pairs']:,} pairs in {rec['families']} families. Estimates are means over families of family mean pair "
            "gaps, with family-bootstrap 95% CI (10,000) and two-sided sign-flip P over families (9,999).")
    bins = list(cl["bins"])
    rows = [[LABELS[m]] + [f"{num(cl['models'][m]['loss'][b]['estimate'])} ({pval(cl['models'][m]['loss'][b]['p_sign_flip'])})"
                           for b in bins] for m in RECOVERY]
    rows.append(["Pairs (families)"] + [f"{cl['bins'][b]['pairs']} ({cl['bins'][b]['families']})" for b in bins])
    T.write("table_s9b", "Supplementary Table S9. b, Masked-letter loss gap by the seen sequence's RiNALMo cluster size.",
            ["Model"] + [b.replace("_to_", "–").replace("_and_above", " or more") + " members (P)" for b in bins], rows,
            f"{cl['pairs_with_cluster']:,} of {cl['pairs']:,} pairs have a seen sequence in a RiNALMo linclust cluster.")
    spans = ["span_5", "span_10", "span_20", "span_50"]
    rows = []
    for m in RECOVERY:
        v = vb["models"][m]
        ex, holm = v["exact"], v["exact_holm_p"]
        rows.append([LABELS[m], f"{est(ex['pooled']['all'])} ({pval(ex['pooled']['all']['p_sign_flip'])})",
                     f"{num(ex['pooled']['adjusted_for_homologs']['estimate'])} ({pval(ex['pooled']['adjusted_for_homologs']['p_sign_flip'])})"]
                    + [f"{num(ex[s]['all']['estimate'])} ({pval(holm[s])})" for s in spans]
                    + [est(ex[s]["adjusted_for_homologs"]) for s in spans]
                    + [" / ".join(f"{100 * v['rates'][st][s]['exact_rate']:.1f}%" for st in ("seen", "unseen")) for s in spans]
                    + [f"{v['min_k_logp']['auroc']:.3f}"])
    T.write("table_s9c", "Supplementary Table S9. c, Verbatim span recovery (exact share, seen minus unseen).",
            ["Model", "Pooled over span lengths [95% CI] (P)", "Pooled, homolog-adjusted (P)"]
            + [f"{s.split('_')[1]} nt (Holm P)" for s in spans] + [f"{s.split('_')[1]} nt, homolog-adjusted [95% CI]" for s in spans]
            + [f"Exact rate at {s.split('_')[1]} nt, seen / unseen" for s in spans] + ["Min-K% Prob AUROC (K = 20%)"], rows,
            "Two spans of each length per sequence, filled one letter at a time (most confident letter first); a span "
            "counts only if every letter is right. Holm adjustment across the four span lengths. AUROC for telling seen "
            "from unseen sequences by Min-K% Prob on masked probabilities.")
    rows = []
    for key, c in rec["size_contrasts"].items():
        a, b = key.split("_minus_")
        rows.append([f"{LABELS[a]} − {LABELS[b]}", f"{est(c['loss']['all'])} ({pval(c['loss']['all']['p_sign_flip'])})",
                     f"{num(c['loss']['adjusted_for_homologs']['estimate'])} ({pval(c['loss']['adjusted_for_homologs']['p_sign_flip'])})"])
    T.write("table_s9d", "Supplementary Table S9. d, Size contrasts in the masked-letter loss gap.",
            ["Contrast", "All pairs [95% CI] (P)", "Homolog-adjusted (P)"], rows)


def table_s10(R, T):
    fh = json.loads(repo_path(R.config["paths"]["frozen_heads"]).read_text())
    rows = []
    for m in EIGHT + ["ernie_rna_layer0", "aido_dna_300m"]:
        hs = R.model_file("17_head_selection", m)
        sub = "pool" if "pool" in hs["chosen"]["primary"] and "low_exposure" not in hs["chosen"]["primary"] else "low_exposure"
        ch = hs["chosen"]["primary"][sub]
        n = len(hs["subsets"][sub])
        cells = [LABELS[m]]
        for readout in ("primary", "one_pair_per_base", "apc_off"):
            h = fh[m][readout]
            cells.append(f"{'map ' if m.startswith('ernie') else 'L'}{h['layer']} H{h['head']}, {h['threshold']:.3f}")
        alt = hs["chosen"]["primary"].get("high_exposure")
        cells += [f"{n} ({'whole pool' if sub == 'pool' else 'low-exposure half'})", f3(ch["pooled_f1"]),
                  f3(ch["top5"][1]["pooled_f1"]),
                  f"{'map ' if m.startswith('ernie') else 'L'}{alt['layer']} H{alt['head']}, {alt['threshold']:.3f}" if alt and sub != "pool" else "n/a"]
        rows.append(cells)
    T.write("table_s10", "Supplementary Table S10. Frozen heads and thresholds.",
            ["Model", "Primary: head, threshold", "One pair per base", "APC off", "Selection structures",
             "Pooled F1 (primary)", "Runner-up pooled F1", "Head chosen on the high-exposure half"], rows,
            "Heads chosen on the structures of the 96-structure pool whose exposure in the model's corpus is at or "
            "below the model's median over the pool, and frozen before any test sequence was scored (commit c802567; "
            "RNA-km and ERNIE-RNA, 9dc6c84). Threshold grid 0 to 1 in steps of 0.001; pooled F1 over the subset. "
            "ERNIE-RNA's heads come from maps 1-12; its map 0 (the pairing prior) is the floor. The DNA model has no "
            "RNA corpus, so its head came from the whole pool.")


def main():
    config = load_config()
    out_dir = repo_path(config["tables"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    R, T = Results(config), Tables(out_dir)
    for build in (table1, table2, table3, table4, table_s1, table_s2, table_s3, table_s4, table_s5, table_s6, table_s7,
                  table_s8, table_s9, table_s10):
        build(R, T)
        print(build.__name__, flush=True)
    meta = out_dir / "47_tables.json"
    meta.write_text(json.dumps({"tables": T.written}, indent=1))
    write_meta(meta, config, packages=("numpy",))


if __name__ == "__main__":
    main()
