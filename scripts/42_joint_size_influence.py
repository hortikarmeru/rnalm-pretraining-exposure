"""Joint size models (script 19's main joint specification) refitted without the largest families
(config analysis.joint_size_influence), with scripts/42_joint_size_influence.R.

Usage: python scripts/42_joint_size_influence.py   (environment.yml; after script 19 --real)

Script 19's joint fits with and without by-family slopes for size give different size interactions.
This refits the one without them on all test sequences, without each listed family, and without all
of them, and records the share of rows each removes. Reads script 19's tables and settings.

Writes results/42_joint_size_influence.json with its .meta.json (R session info included).
"""
import json
import os
import subprocess

from rnalm_exposure.config import load_config, repo_path
from rnalm_exposure.meta import write_meta


def main():
    config = load_config()
    paths = config["paths"]
    table_dir = repo_path(paths["processed_dir"]) / "analysis" / "real"
    out = repo_path(paths["results_dir"]) / "42_joint_size_influence.json"
    settings = {"analysis_settings": str(table_dir / "settings.json"),
                "fit_models": str(repo_path("scripts/19_fit_models.R")),
                "families": config["analysis"]["joint_size_influence"]["families"],
                "out": str(out)}
    settings_path = table_dir / "settings_42.json"
    settings_path.write_text(json.dumps(settings, indent=2))
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    subprocess.run(["Rscript", str(repo_path("scripts/42_joint_size_influence.R")), str(settings_path)],
                   check=True, env=env)
    session = subprocess.run(["Rscript", "-e", "suppressMessages({library(lme4); library(lmerTest)}); sessionInfo()"],
                             capture_output=True, text=True).stdout
    write_meta(out, config, extra={"r_session": session})


if __name__ == "__main__":
    main()
