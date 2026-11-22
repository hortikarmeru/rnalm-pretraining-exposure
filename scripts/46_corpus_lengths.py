"""Length distribution of every model corpus as built by script 11 (for Supplementary Fig. S1 and Table 1).

Usage: python scripts/46_corpus_lengths.py   (after script 11)

Writes results/46_corpus_lengths.json: for each corpus in tables.corpus_lengths.corpora, the number of
sequences, min, quartiles, max and mean length, the count under 1,023 nt (the statistic the RhoFold+
description of RNA-FM's corpus gives), and a histogram on log10(length) with the bin width in
tables.corpus_lengths.log10_bin_width. Plus its .meta.json.
"""
import json

import numpy as np

from rnalm_exposure.config import load_config, repo_path
from rnalm_exposure.meta import write_meta


def lengths(path):
    """Sequence lengths of a FASTA (one or more sequence lines per record)."""
    out, n = [], None
    with open(path, "rb", buffering=1 << 24) as f:
        for line in f:
            if line.startswith(b">"):
                if n is not None:
                    out.append(n)
                n = 0
            else:
                n += len(line.rstrip())
    if n is not None:
        out.append(n)
    return np.asarray(out, dtype=np.int64)


def main():
    config = load_config()
    paths, spec = config["paths"], config["tables"]["corpus_lengths"]
    corpus_dir = repo_path(paths["processed_dir"]) / "corpora"
    width = spec["log10_bin_width"]
    out = {"log10_bin_width": width, "corpora": {}}
    for name in spec["corpora"]:
        x = lengths(corpus_dir / f"{name}.fasta")
        top = np.ceil(np.log10(x.max()) / width) * width
        edges = np.round(np.arange(0, top + width / 2, width), 6)
        counts, _ = np.histogram(np.log10(x), bins=edges)
        q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
        out["corpora"][name] = {
            "sequences": int(x.size), "min_length": int(x.min()), "q1": float(q1), "median": float(med),
            "q3": float(q3), "max_length": int(x.max()), "mean_length": round(float(x.mean()), 1),
            "under_1023": int((x < 1023).sum()), "total_letters": int(x.sum()),
            "histogram_log10_edges": edges.tolist(), "histogram_counts": counts.tolist()}
        print(name, x.size, med, flush=True)
    path = repo_path(paths["results_dir"]) / "46_corpus_lengths.json"
    path.write_text(json.dumps(out, indent=1))
    write_meta(path, config, packages=("numpy",))


if __name__ == "__main__":
    main()
