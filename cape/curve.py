"""Fit and evaluate the synthetic curve. Each run has one embedding and cache per alpha."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def validate_run_seeds(seeds):
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("A reported operating point requires five distinct run seeds")


def run_module(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True)


def prepare_predictors(dataset, data, output, seeds, pretrained=None, budget=()):
    root = pretrained or output
    paths = {seed: root / f"run_{seed}" / "predictor.h5" for seed in seeds}
    if pretrained is not None:
        for path in paths.values():
            if not path.is_file():
                raise ValueError(f"Missing seed-specific predictor: {path}")
    else:
        for seed, path in paths.items():
            run_module(
                "cape.train",
                "predictor",
                dataset,
                "--data",
                data,
                "--seed",
                seed,
                "--output",
                path,
                *budget,
            )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--alphas", type=float, nargs="+")
    parser.add_argument("--data", type=Path, default=Path("data/synthetic"))
    parser.add_argument(
        "--predictors",
        "--predictor",
        type=Path,
        metavar="DIR",
        help="Reuse DIR/run_<seed>/predictor.h5 for each seed",
    )
    parser.add_argument(
        "--plot", type=Path, help="Plot a previously aggregated curve CSV and exit"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use a smaller training and planning budget for a smoke test",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--fixed-embeddings",
        type=Path,
        nargs="?",
        const=Path("checkpoints/synthetic"),
        metavar="DIR",
        help="Use DIR/run_<seed>/embeddings/<alpha>.h5 with the matching predictors",
    )
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(
            "outputs/quickstart" if args.quick else "outputs/synthetic-curve"
        )
    if args.plot:
        plot_summary(args.plot, args.output / "curve.png")
        return
    config = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/synthetic.json").read_text()
    )
    try:
        validate_run_seeds(args.seeds)
    except ValueError as error:
        parser.error(str(error))
    alphas = args.alphas or config["alphas"]
    if len(set(alphas)) != len(alphas):
        parser.error("Repeated alpha in sweep")
    if args.fixed_embeddings:
        if args.predictors is None:
            args.predictors = args.fixed_embeddings
        for seed in args.seeds:
            for alpha in alphas:
                embedding = (
                    args.fixed_embeddings / f"run_{seed}" / "embeddings" / f"{alpha}.h5"
                )
                if not embedding.is_file():
                    parser.error(f"Missing embedding {embedding}")
    predictor_budget = (
        ["--limit", "1024", "--epochs", "8", "--masks", "8"] if args.quick else []
    )
    embedding_budget = (
        ["--limit", "256", "--epochs", "2", "--masks", "8"] if args.quick else []
    )
    policy_budget = ["--plans", "64"] if args.quick else []
    try:
        predictors = prepare_predictors(
            "synthetic",
            args.data,
            args.output,
            args.seeds,
            args.predictors,
            predictor_budget,
        )
    except ValueError as error:
        parser.error(str(error))
    rows = []
    for seed in args.seeds:
        for alpha in alphas:
            output = args.output / f"run_{seed}"
            if args.fixed_embeddings:
                embedding = (
                    args.fixed_embeddings / f"run_{seed}" / "embeddings" / f"{alpha}.h5"
                )
            else:
                embedding = output / "embeddings" / f"{alpha}.h5"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "cape.train",
                        "embedding",
                        "synthetic",
                        "--data",
                        str(args.data),
                        "--seed",
                        str(seed),
                        "--alpha",
                        str(alpha),
                        "--output",
                        str(embedding),
                        "--predictor",
                        str(predictors[seed]),
                        *embedding_budget,
                    ],
                    check=True,
                )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cape.policy",
                    "synthetic",
                    "--data",
                    str(args.data),
                    "--seed",
                    str(seed),
                    "--alpha",
                    str(alpha),
                    "--predictor",
                    str(predictors[seed]),
                    "--embedding",
                    str(embedding),
                    "--embedding-seed",
                    str(seed),
                    "--output",
                    str(output),
                    *policy_budget,
                ],
                check=True,
            )
            result = (
                output / "synthetic" / f"embedding_{seed}" / f"seed_{seed}" / str(alpha)
            )
            rows.append(json.loads((result / "metrics.json").read_text()))
    write_summary(rows, args.output / "curve.csv")
    plot_summary(args.output / "curve.csv", args.output / "curve.png")


def plot_summary(path, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with path.open() as handle:
        rows = sorted(
            (
                row
                for row in csv.DictReader(handle)
                if row.get("experiment", "refit_embedding_and_cache")
                == "refit_embedding_and_cache"
            ),
            key=lambda row: float(row["mean_cost"]),
        )

    if not rows or any(int(row["runs"]) != 5 for row in rows):
        raise ValueError("Plotting requires a five-run summary for every alpha")

    def values(column):
        return [float(row[column]) for row in rows]

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.errorbar(
        values("mean_cost"),
        values("accuracy"),
        xerr=values("cost_se"),
        yerr=values("accuracy_se"),
        fmt="D-",
        color="#b00020",
        capsize=3,
    )
    ax.set(
        xlabel="Average realized acquisition cost", ylabel="Accuracy", title="Synthetic"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def write_summary(rows, path):
    lines = []
    for alpha in sorted({row["alpha"] for row in rows}):
        group = [row for row in rows if row["alpha"] == alpha]
        validate_run_seeds([row["partition_seed"] for row in group])
        values = np.array([[row["avg_cost"], row["accuracy"]] for row in group])
        means = values.mean(axis=0)
        se = values.std(ddof=1, axis=0) / np.sqrt(len(group))
        lines.append((alpha, len(group), means[0], se[0], means[1], se[1]))
    if not lines:
        raise ValueError("No synthetic operating points to summarize")
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ("alpha", "runs", "mean_cost", "cost_se", "accuracy", "accuracy_se")
        )
        writer.writerows(lines)


if __name__ == "__main__":
    main()
