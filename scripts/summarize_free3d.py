"""Aggregate seed runs, requiring identical object identities across runs."""

import argparse
import json
from pathlib import Path

import numpy as np

from free3d.evaluation import cluster_interval


def load_runs(paths):
    runs, clusters, seeds = [], None, []
    keys = None
    for path in paths:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        mapping = {(row["scene_id"], row["sample"], str(row["object_id"])): row for row in rows}
        if not rows or len(mapping) != len(rows):
            raise ValueError("Each run needs nonempty, unique object rows")
        if keys is None:
            keys = sorted(mapping)
            clusters = [mapping[key]["cluster_id"] for key in keys]
        if sorted(mapping) != keys or [mapping[key]["cluster_id"] for key in keys] != clusters:
            raise ValueError("Object identities or cluster assignments differ between runs")
        row_seeds = {row["seed"] for row in rows}
        if len(row_seeds) != 1:
            raise ValueError("Each input file must contain exactly one seed")
        seeds.append(next(iter(row_seeds)))
        runs.append([mapping[key]["iou"] for key in keys])
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seed files cannot count as independent runs")
    return np.asarray(runs), clusters, seeds, keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--compare", nargs="+", help="Paired reference runs with the same seeds and objects")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    runs, clusters, seeds, keys = load_runs(args.runs)
    means = runs.mean(1)
    report = {"seeds": seeds, "mean": means.mean(0).tolist(),
              "sample_sd": means.std(0, ddof=1).tolist() if len(means) > 1 else None,
              "cluster_95ci": cluster_interval(runs.mean(0), clusters),
              "per_seed": means.tolist(), "unit": "IoU in [0,1]; SD unit=seed; bootstrap unit=cluster"}
    if args.compare:
        from scipy.stats import t
        reference, other_clusters, other_seeds, other_keys = load_runs(args.compare)
        if set(seeds) != set(other_seeds) or keys != other_keys or clusters != other_clusters or len(seeds) < 2:
            raise ValueError("Paired intervals require >=2 matched seeds, objects and clusters")
        reference = reference[[other_seeds.index(seed) for seed in seeds]]
        delta = means - reference.mean(1)
        mean = delta.mean(0)
        half = t.ppf(0.975, len(seeds) - 1) * delta.std(0, ddof=1) / np.sqrt(len(seeds))
        report["paired_difference"] = {"mean": mean.tolist(), "seed_t_95ci": [list(mean - half), list(mean + half)]}
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
