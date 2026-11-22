"""The main per-model fit with F1 from the alternative head (config analysis.alternative_head_fits),
with scripts/48_alternative_head_fits.R.

Usage: python scripts/48_alternative_head_fits.py   (environment.yml; after scripts 19 --real and 25)

Script 25 scored every test sequence with the head chosen on the high-exposure half of the validation
pool (script 17). For each listed model, script 19's main model
  f1 ~ log_homologs + vienna_f1 + log_length + dataset + (1 + log_homologs | family)
is fitted on the same sequences three times: with the frozen head's F1 (must equal script 19's main
fit), with the alternative head's F1, and with the difference (alternative minus frozen) as the
outcome, whose log_homologs term is the difference between the two slopes with its own interval.
Reads script 19's tables and settings; no permutation check.

Writes results/48_alternative_head_fits.json with its .meta.json (R session info included).
"""
import csv
import json
import os
import subprocess

from rnalm_exposure.config import load_config, repo_path
from rnalm_exposure.meta import write_meta


def read_tsv(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    config = load_config()
    paths, analysis = config["paths"], config["analysis"]
    cfg, subset = analysis["alternative_head_fits"], analysis["head_specialization"]["alternative_head"]
    results = repo_path(paths["results_dir"])
    source_dir = repo_path(paths["processed_dir"]) / "analysis" / "real"
    table_dir = source_dir / "alternative_head"
    table_dir.mkdir(exist_ok=True)
    frozen = json.loads(repo_path(paths["frozen_heads"]).read_text())
    selection = {}
    for implementation in config["inference"]["implementations"]:
        path = results / f"17_head_selection_{implementation}.json"
        if path.exists():
            selection.update(json.loads(path.read_text())["models"])

    heads = {}
    for key in cfg["models"]:
        rows = read_tsv(source_dir / f"{key}.tsv")
        primary = {r["seq_id"]: float(r["f1"]) for r in read_tsv(results / f"18_test_scores_{key}.tsv")
                   if r["readout"] == "primary"}
        alt = {r["seq_id"]: float(r["f1"]) for r in read_tsv(results / f"25_alternative_head_{key}.tsv")}
        if any(float(r["f1_primary"]) != primary[r["seq_id"]] for r in rows) or set(alt) != set(primary):
            raise RuntimeError(f"{key}: script 19's table does not match the scores of scripts 18 and 25")
        for r in rows:
            r["f1_alternative_head"] = alt[r["seq_id"]]
            r["f1_difference"] = alt[r["seq_id"]] - float(r["f1_primary"])
        with open(table_dir / f"{key}.tsv", "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]), delimiter="\t")
            w.writeheader()
            w.writerows(rows)
        a = selection[key]["chosen"]["primary"][subset]
        heads[key] = {"frozen_head": frozen[key]["primary"],
                      "alternative_head": {k: a[k] for k in ("layer", "head", "threshold")}}

    out = results / "48_alternative_head_fits.json"
    settings = {"analysis_settings": str(source_dir / "settings.json"), "table_dir": str(table_dir),
                "fit_models": str(repo_path("scripts/19_fit_models.R")), "models": cfg["models"],
                "heads": heads, "out": str(out)}
    settings_path = table_dir / "settings_48.json"
    settings_path.write_text(json.dumps(settings, indent=2))
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    subprocess.run(["Rscript", str(repo_path("scripts/48_alternative_head_fits.R")), str(settings_path)],
                   check=True, env=env)

    fits = json.loads(out.read_text())
    main_fits = json.loads((results / "19_analysis_real.json").read_text())["models"]
    for key in cfg["models"]:   # the frozen-head fit here is script 19's main fit
        a, b = fits[key]["fits"]["frozen_head"], main_fits[key]["main"]
        if a["step"] != b["step"] or a["n"] != b["n"] or abs(a["terms"]["log_homologs"]["estimate"]
                                                               - b["terms"]["log_homologs"]["estimate"]) > 1e-9:
            raise RuntimeError(f"{key}: frozen-head fit differs from script 19's main fit")
        print(key, {name: (f["step"], round(f["terms"]["log_homologs"]["estimate"], 5))
                    for name, f in fits[key]["fits"].items()}, flush=True)
    session = subprocess.run(["Rscript", "-e", "suppressMessages({library(lme4); library(lmerTest)}); sessionInfo()"],
                             capture_output=True, text=True).stdout
    write_meta(out, config, extra={"r_session": session})


if __name__ == "__main__":
    main()
