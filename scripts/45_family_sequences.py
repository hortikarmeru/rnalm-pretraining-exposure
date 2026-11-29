"""Test sequences of the training experiment's injected families that are not eval sequences, grouped by
whether their family's injection set holds a homolog of them.

Usage: python scripts/45_family_sequences.py   (environment.yml; after script 26)

For every test sequence whose Rfam family (script 15) is in the experiment (script 26 assignment) and
that is not an eval sequence: the number of sequences of its family's set's base injection set
(work/injected_<set>.fasta; used for every model, while script 26's sets for models with their own data
drop a few near-duplicates from it) it hits at the project rule (script 13's search
settings: >= 80% identity over >= 80% of the query), read from script 26's check search
(work/check_<set>/hits.tsv, every query against that set). zero_dose: no such hit; incidental_dose: one or
more. For the zero-dose sequences, the best identity to any injected sequence of their set among hits
covering >= 80% of them (script 16's search with no identity floor; 0 when nothing aligns).

Writes results/45_family_sequences.tsv (seq_id, family, set, group, injected_homologs,
best_identity_injected) and results/45_family_sequences.json (counts) with its .meta.json.
"""
import csv
import importlib.util
import json
from collections import Counter, defaultdict

from rnalm_exposure.config import load_config, repo_path
from rnalm_exposure.meta import write_meta
from rnalm_exposure.pair_balance import read_tsv
from rnalm_exposure.queries import query_sequences


def script_16():
    spec = importlib.util.spec_from_file_location("exposure_checks", repo_path("scripts/16_exposure_checks.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    config = load_config()
    paths, exp, hs = config["paths"], config["training_experiment"], config["homolog_search"]
    results = repo_path(paths["results_dir"])
    work = repo_path(exp["work_dir"].format(processed_dir=paths["processed_dir"]))
    set_of = {r["family"]: r["set"] for r in read_tsv(results / "26_assignment.tsv")}
    eval_ids = {r["seq_id"] for r in read_tsv(results / "26_eval_sequences.tsv")}
    family = {r["seq_id"]: r["family"] for r in read_tsv(results / "15_families.tsv")}
    test_ids = []
    with open(repo_path(paths["test_sets"].format(processed_dir=paths["processed_dir"]))) as f:
        for line in f:
            test_ids.append(json.loads(line)["seq_id"])
    members = [q for q in test_ids if family.get(q) in set_of and q not in eval_ids]

    hits = {}
    for s in ("A", "B"):
        targets = defaultdict(set)
        for line in open(work / f"check_{s}" / "hits.tsv"):
            q, t = line.split("\t", 2)[:2]
            targets[q].add(t)
        hits[s] = targets
    n_hits = {q: len(hits[set_of[family[q]]].get(q, ())) for q in members}

    s16, seqs = script_16(), query_sequences(config)
    best = {}
    for s in ("A", "B"):
        zero = {q: seqs[q] for q in members if set_of[family[q]] == s and n_hits[q] == 0}
        sw = work / f"family_identity_{s}"
        sw.mkdir(exist_ok=True)
        best.update(s16.search_without_floor(zero, work / f"check_{s}" / "target", sw, hs))

    rows = [{"seq_id": q, "family": family[q], "set": set_of[family[q]],
             "group": "zero_dose" if n_hits[q] == 0 else "incidental_dose", "injected_homologs": n_hits[q],
             "best_identity_injected": round(best.get(q, 0.0), 4) if n_hits[q] == 0 else ""} for q in members]
    out = results / "45_family_sequences.tsv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    counts = {g: dict(Counter(r["set"] for r in rows if r["group"] == g)) for g in ("zero_dose", "incidental_dose")}
    summary = {"members": len(rows), "by_group_and_set": counts,
               "families_with_zero_dose": len({r["family"] for r in rows if r["group"] == "zero_dose"})}
    path = results / "45_family_sequences.json"
    path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    write_meta(path, config, packages=[])


if __name__ == "__main__":
    main()
