"""ERNIE-RNA's training experiment read with the alternative head (config
training_experiment.alternative_head).

Usage: python scripts/49_alternative_head_checkpoints.py   (GPU; env rnalm-infer; after scripts 25 and 27-29 for the model)

The frozen head was chosen on the low-exposure half of the validation pool. Script 17 also recorded the
head the same rule chooses on the high-exposure half, and script 25 scored the test set with it. Here the
eval sequences are scored with that head and its threshold (taken from script 17's output, fixed for
every checkpoint) under the released model, the replay-only run and both injected arms (every seed and
checkpoint of script 27), with script 18's score_model. For the released model the scores must equal
script 25's. f1_top_k is script 41's threshold-free readout on the alternative head: its K
highest-scoring pairs (symmetrized map, no APC, no sigmoid; K = the number of reference pairs), which
depends on the order of the scores only.

Script 28 already scored every checkpoint with the frozen heads of the readouts in same_head_readouts,
which sit on the same map and head; their rows are read and analysed next to it.

Estimand, as script 29: per family, the mean over its eval sequences and seeds of (value under the model
trained on the family's own set) - (value under the model trained on the other set); A and B sides
averaged with equal weight within each pair, mean over pairs, bootstrap and sign-flip test over pairs
(pair_balance.pair_test). It is given at every checkpoint for F1, precision, recall and f1_top_k of the
alternative head, F1 of each readout in same_head_readouts and F1 of the frozen head (equals script 29).
vs_replay_only and levels are as in script 41.

Writes results/49_alternative_head_checkpoints.json and .tsv (one row per checkpoint and eval sequence)
with the .meta.json.
"""
import csv
import importlib.util
import json

import numpy as np

from rnalm_exposure.config import load_config, repo_path
from rnalm_exposure.meta import write_meta
from rnalm_exposure.pair_balance import family_differences, pair_test, read_tsv

IMPLEMENTATION = "multimolecule"


def script(name):
    spec = importlib.util.spec_from_file_location(name[3:], repo_path(f"scripts/{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    config = load_config()
    paths, exp = config["paths"], config["training_experiment"]
    cfg, results = exp["alternative_head"], repo_path(paths["results_dir"])
    key, readout = cfg["model"], cfg["readout"]
    work = repo_path(exp["work_dir"].format(processed_dir=paths["processed_dir"]))
    device, autocast = config["inference"]["device"], config["inference"]["dtype"] == "float16_autocast"
    frozen = json.loads(repo_path(paths["frozen_heads"]).read_text())[key]
    subset = config["analysis"]["head_specialization"]["alternative_head"]
    chosen = json.loads((results / f"17_head_selection_{IMPLEMENTATION}.json").read_text())["models"][key]["chosen"]
    alt = {k: chosen[readout][subset][k] for k in ("layer", "head", "threshold")}
    for v in cfg["same_head_readouts"]:
        if (frozen[v]["layer"], frozen[v]["head"]) != (alt["layer"], alt["head"]):
            raise RuntimeError(f"{v}: its frozen head is not the alternative head")
    s18, s41 = script("18_score_test_sets"), script("41_prior_checks")

    seeds, epochs = exp["training"]["seeds"], sorted(exp["training"]["checkpoints_at_epochs"])
    checkpoints = {"released": config["inference"]["implementations"][IMPLEMENTATION][key]}
    for arm, sd in [("0", seeds[0]), *((a, sd) for sd in seeds for a in ("A", "B"))]:
        for e in epochs:
            checkpoints[f"{arm}_s{sd}_e{e}"] = str(work / "runs" / f"{key}_{arm}_s{sd}" / f"epoch_{e}")

    eval_rows = read_tsv(results / "26_eval_sequences.tsv")
    eval_ids = {r["seq_id"] for r in eval_rows}
    tests = [r for r in s18.test_records(config) if r["seq_id"] in eval_ids]
    test_set = {r["seq_id"]: float(r["f1"]) for r in read_tsv(results / f"25_alternative_head_{key}.tsv")}

    values = {}
    for tag, path in checkpoints.items():
        ref = {(r["seq_id"], r["readout"]): r for r in read_tsv(results / f"28_scores_{key}_{tag}.tsv")}
        rows, _ = s18.score_model(IMPLEMENTATION, path, {readout: alt}, tests, device, autocast)
        _, top = s41.map_measures(path, tests, alt, device, autocast)
        m = values[tag] = {}
        for r in rows:
            q, tp, fp, fn = r["seq_id"], int(r["tp"]), int(r["fp"]), int(r["fn"])
            if tag == "released" and abs(r["f1"] - test_set[q]) > 1e-6:   # script 25 scored the released model
                raise RuntimeError(f"released model, {q}: F1 {r['f1']} differs from script 25 ({test_set[q]})")
            m[q] = {"f1_alternative_head": float(r["f1"]), "precision_alternative_head": tp / max(tp + fp, 1),
                    "recall_alternative_head": tp / max(tp + fn, 1), "f1_top_k_alternative_head": top[q],
                    "f1_frozen_head": float(ref[(q, readout)]["f1"]),
                    **{f"f1_{v}": float(ref[(q, v)]["f1"]) for v in cfg["same_head_readouts"]}}
        print(tag, {k: round(float(np.mean([m[q][k] for q in eval_ids])), 4) for k in sorted(next(iter(m.values())))},
              flush=True)

    measures = sorted(next(iter(values["released"].values())))
    with open(results / "49_alternative_head_checkpoints.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["checkpoint", "seq_id", "set", *measures])
        for tag in checkpoints:
            for r in eval_rows:
                w.writerow([tag, r["seq_id"], r["set"], *(f"{values[tag][r['seq_id']][k]:.6f}" for k in measures)])

    assign = {r["family"]: r for r in read_tsv(results / "26_assignment.tsv")}
    pair_of = {f: r["pair"] for f, r in assign.items()}
    set_of_family = {f: r["set"] for f, r in assign.items()}
    other = {"A": "B", "B": "A"}
    sets = {r["seq_id"]: r["set"] for r in eval_rows}

    def test(differences):   # {seq_id: [difference per seed]} -> pair-balanced estimate
        return pair_test(family_differences(eval_rows, differences), pair_of, set_of_family, exp["analysis"])

    def value(arm, sd, e, q, k):
        return values[f"{arm}_s{sd}_e{e}"][q][k]

    def family_mean(per_sequence):
        return float(np.mean(list(family_differences(eval_rows, {q: [x] for q, x in per_sequence.items()}).values())))

    out = {"model": key, "frozen_head": frozen[readout], "alternative_head": alt,
           "same_head_readouts": {v: frozen[v] for v in cfg["same_head_readouts"]},
           "own_minus_other": {}, "vs_replay_only": {}, "levels": {}}
    for k in measures:
        out["own_minus_other"][k], out["vs_replay_only"][k] = {}, {}
        out["levels"][k] = {"released": family_mean({q: values["released"][q][k] for q in eval_ids})}
        for e in epochs:
            out["own_minus_other"][k][str(e)] = test(
                {q: [value(s, sd, e, q, k) - value(other[s], sd, e, q, k) for sd in seeds] for q, s in sets.items()})
            vs = {}
            for name, arm_of in (("own", lambda s: s), ("other", other.get)):
                t = test({q: [value(arm_of(s), seeds[0], e, q, k) - value("0", seeds[0], e, q, k)] for q, s in sets.items()})
                vs[name] = {x: t[x] for x in ("estimate", "ci_low", "ci_high", "pairs")}
            out["vs_replay_only"][k][str(e)] = vs
            out["levels"][k][str(e)] = {
                "replay_only": family_mean({q: value("0", seeds[0], e, q, k) for q in sets}),
                "own": family_mean({q: np.mean([value(s, sd, e, q, k) for sd in seeds]) for q, s in sets.items()}),
                "other": family_mean({q: np.mean([value(other[s], sd, e, q, k) for sd in seeds]) for q, s in sets.items()})}
    recorded = json.loads((results / f"29_training_analysis_{key}.json").read_text())["by_checkpoint"]
    for e in epochs:   # the frozen head's estimate here is script 29's
        if abs(out["own_minus_other"]["f1_frozen_head"][str(e)]["estimate"] - recorded[str(e)]["estimate"]) > 1e-12:
            raise RuntimeError(f"epoch {e}: frozen-head estimate differs from script 29")

    path = results / "49_alternative_head_checkpoints.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: {e: [round(t[x], 4) for x in ("estimate", "ci_low", "ci_high", "p_sign_flip")] for e, t in v.items()}
                      for k, v in out["own_minus_other"].items()}, indent=1))
    write_meta(path, config, packages=["torch", "transformers", "multimolecule", "numpy"])


if __name__ == "__main__":
    main()
