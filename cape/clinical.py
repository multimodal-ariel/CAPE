"""Run five CAPE fits per clinical operating point on authorized prepared splits."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from . import curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("adni", "womac", "klg", "iliadd"))
    parser.add_argument(
        "--data", type=Path, help="Directory containing the three authorized splits"
    )
    parser.add_argument(
        "--alphas", type=float, nargs="+", help="Subset of the configured alpha grid"
    )
    parser.add_argument(
        "--output", type=Path, help="Private destination for this experiment"
    )
    parser.add_argument(
        "--predictors",
        "--predictor",
        type=Path,
        metavar="DIR",
        help="Reuse DIR/run_<seed>/predictor.h5 for each seed",
    )
    args = parser.parse_args()
    task = args.dataset
    data = args.data or Path("data") / task
    output = args.output or Path("outputs/clinical") / task

    config_dir = Path(__file__).resolve().parents[1] / "configs"
    alphas = json.loads((config_dir / f"{task}.json").read_text())["alphas"]
    if args.alphas:
        if set(args.alphas) - set(alphas):
            parser.error(f"Alpha outside the configured {task} grid")
        alphas = list(dict.fromkeys(args.alphas))
    with (config_dir / "clinical_runs.csv").open() as handle:
        row = next(row for row in csv.DictReader(handle) if row["dataset"] == task)
    seeds = [int(seed) for seed in row["run_seeds"].split()]
    curve.validate_run_seeds(seeds)

    try:
        predictors = curve.prepare_predictors(
            task, data, output, seeds, args.predictors
        )
    except ValueError as error:
        parser.error(str(error))

    summary = []
    for alpha in alphas:
        scores, costs = [], []
        for seed in seeds:
            embedding = output / "embeddings" / f"seed_{seed}" / f"{alpha}.h5"
            inputs = [
                task,
                "--data",
                data,
                "--alpha",
                alpha,
                "--predictor",
                predictors[seed],
            ]
            curve.run_module(
                "cape.train",
                "embedding",
                *inputs,
                "--seed",
                seed,
                "--output",
                embedding,
            )
            curve.run_module(
                "cape.policy",
                *inputs,
                "--embedding",
                embedding,
                "--seed",
                seed,
                "--embedding-seed",
                seed,
                "--output",
                output,
            )
            directory = (
                output / task / f"embedding_{seed}" / f"seed_{seed}" / str(float(alpha))
            )
            metrics = json.loads((directory / "metrics.json").read_text())
            scores.append(metrics["auroc"])
            costs.append(metrics["avg_cost"])
        n = len(seeds)
        summary.append(
            (
                alpha,
                n,
                mean(scores),
                stdev(scores) / n**0.5,
                mean(costs),
                stdev(costs) / n**0.5,
            )
        )
    with (output / "curve.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("alpha", "runs", "auroc", "auroc_se", "mean_cost", "cost_se"))
        writer.writerows(summary)


if __name__ == "__main__":
    main()
