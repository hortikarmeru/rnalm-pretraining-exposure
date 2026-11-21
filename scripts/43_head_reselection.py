"""Training experiment with the readout head chosen again at every checkpoint (config
training_experiment.head_reselection).

Usage: python scripts/43_head_reselection.py <model key>   (GPU; env rnalm-infer; after scripts 27-29 for the model)

For the released model, the replay-only run and both injected arms (every seed and checkpoint of
script 27), the head is chosen again exactly as script 17 chose the frozen one (its select function:
the same low-exposure selection structures, eligible layers, threshold grid and pooled F1);
frozen_heads.json is not touched. The eval sequences are then scored with each checkpoint's own head
(script 18's score_model). For the released model the choice must equal script 17's.

Estimand, as script 29: per family, the mean over its eval sequences and seeds of (F1 under the model
trained on the family's own set) - (F1 under the model trained on the other set); A and B sides
weighted equally within each pair, bootstrap and sign-flip test over pairs (pair_balance.pair_test).
Given with each checkpoint's own head and with the frozen head (script 28's scores, equal to script 29).
ERNIE-RNA's version, with its pairing-prior measures, is script 41.

Writes results/43_head_reselection_<model>.json and .tsv (checkpoint, seq_id, set, F1 per head) with
the .meta.json.
"""
import csv
import importlib.util
import json
import sys

from rnalm_exposure.config import load_config, repo_path
from rnalm_exposure.meta import write_meta
from rnalm_exposure.pair_balance import family_differences, pair_test, read_tsv
from rnalm_exposure.readout import thresholds

IMPLEMENTATION = "multimolecule"


def script(name):
    spec = importlib.util.spec_from_file_location(name[3:], repo_path(f"scripts/{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    config = load_config()
    key = sys.argv[1]
    paths, exp = config["paths"], config["training_experiment"]
    results = repo_path(paths["results_dir"])
    work = repo_path(exp["work_dir"].format(processed_dir=paths["processed_dir"]))
    device, autocast = config["inference"]["device"], config["inference"]["dtype"] == "float16_autocast"
    readouts = exp["head_reselection"]["readouts"]
    grid = thresholds(config["readout"]["threshold_grid"])
    eligible = config["readout"]["eligible_layers"].get(key)
    frozen = {v: json.loads(repo_path(paths["frozen_heads"]).read_text())[key][v] for v in readouts}
    s17, s18 = script("17_select_heads"), script("18_score_test_sets")

    seeds, epochs = exp["training"]["seeds"], sorted(exp["training"]["checkpoints_at_epochs"])
    checkpoints = {"released": config["inference"]["implementations"][IMPLEMENTATION][key]}
    for arm, sd in [("0", seeds[0]), *((a, sd) for sd in seeds for a in ("A", "B"))]:
        for e in epochs:
            checkpoints[f"{arm}_s{sd}_e{e}"] = str(work / "runs" / f"{key}_{arm}_s{sd}" / f"epoch_{e}")

    eval_rows = read_tsv(results / "26_eval_sequences.tsv")
    eval_ids = {r["seq_id"] for r in eval_rows}
    tests = [r for r in s18.test_records(config) if r["seq_id"] in eval_ids]
    pool, _ = s17.selection_pool(config)
    groups, _ = s17.subsets(pool, s17.read_exposure(config, config["validation"]["exposure_corpus"][key]),
                            config["validation"]["head_selection_sets"][0])
    low = {"low_exposure": groups["low_exposure"]}
    recorded = json.loads((results / f"17_head_selection_{IMPLEMENTATION}.json").read_text())["models"][key]["chosen"]

    selection, values = {}, {}
    for tag, path in checkpoints.items():
        rows28 = read_tsv(results / f"28_scores_{key}_{tag}.tsv")
        ref = {(r["seq_id"], r["readout"]): r for r in rows28}
        counts = [{**r, **{k: int(r[k]) for k in ("tp", "fp", "fn")}} for r in rows28]
        chosen = s17.select(IMPLEMENTATION, path, pool, low, readouts, grid, device, autocast, "low_exposure", eligible)
        selection[tag] = {}
        for v in readouts:
            c = chosen[v]["low_exposure"]
            selection[tag][v] = {**{k: c[k] for k in ("layer", "head", "threshold", "pooled_f1")},
                                 "frozen_head_pooled_f1": s18.pooled_f1(counts, v, low["low_exposure"])}
        own = {v: {k: selection[tag][v][k] for k in ("layer", "head", "threshold")} for v in readouts}
        if tag == "released":   # this path must give script 17's choice and pooled F1 for the released model
            for v in readouts:
                s = selection[tag][v]
                if own[v] != frozen[v] or max(abs(s[k] - recorded[v]["low_exposure"]["pooled_f1"])
                                              for k in ("pooled_f1", "frozen_head_pooled_f1")) > 1e-9:
                    raise RuntimeError(f"released model: {v} selection {s} differs from script 17")
        own_rows, _ = s18.score_model(IMPLEMENTATION, path, own, tests, device, autocast)
        m = values[tag] = {q: {} for q in eval_ids}
        for r in own_rows:
            v = r["readout"]
            if v not in readouts:
                continue
            if own[v] == frozen[v] and (r["tp"], r["fp"]) != (int(ref[(r["seq_id"], v)]["tp"]), int(ref[(r["seq_id"], v)]["fp"])):
                raise RuntimeError(f"{tag} {r['seq_id']} {v}: frozen-head score differs from script 28")
            m[r["seq_id"]][f"f1_frozen_{v}"] = float(ref[(r["seq_id"], v)]["f1"])
            m[r["seq_id"]][f"f1_own_head_{v}"] = r["f1"]
        print(tag, json.dumps(selection[tag]), flush=True)

    measures = sorted(next(iter(values["released"].values())))
    with open(results / f"43_head_reselection_{key}.tsv", "w", newline="") as f:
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
    out = {"model": key, "frozen_heads": frozen, "selection": selection, "own_minus_other": {}}
    for k in measures:
        out["own_minus_other"][k] = {}
        for e in epochs:
            d = {q: [values[f"{s}_s{sd}_e{e}"][q][k] - values[f"{other[s]}_s{sd}_e{e}"][q][k] for sd in seeds]
                 for q, s in sets.items()}
            out["own_minus_other"][k][str(e)] = pair_test(family_differences(eval_rows, d), pair_of, set_of_family,
                                                          exp["analysis"])
    path = results / f"43_head_reselection_{key}.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: {e: [round(t[x], 4) for x in ("estimate", "ci_low", "ci_high")] for e, t in v.items()}
                      for k, v in out["own_minus_other"].items()}, indent=1))
    write_meta(path, config, packages=["torch", "transformers", "multimolecule", "numpy"])


if __name__ == "__main__":
    main()
