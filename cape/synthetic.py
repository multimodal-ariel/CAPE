"""Generate the digit and countdown sequences for the synthetic experiment."""

import argparse
import json
from pathlib import Path

import numpy as np


def running_labels(digits, counter):
    return np.cumsum(np.where(counter == 0, digits, 0), axis=-1)


def generate(output, mode="archive", seed=42):
    if mode != "archive":
        raise ValueError("Synthetic countdowns start at 1 or 2")
    rng = np.random.RandomState(seed)
    x = np.empty((8000, 10, 2), dtype=np.int64)
    for sequence in x:
        position = 0
        while position < len(sequence):
            start = rng.randint(1, 3)
            countdown = np.arange(start, -1, -1)
            digits = rng.randint(0, 3, size=start + 1)
            count = min(len(sequence) - position, len(countdown))
            sequence[position : position + count, 0] = digits[:count]
            sequence[position : position + count, 1] = countdown[:count]
            position += count
    labels = running_labels(x[:, :, 0], x[:, :, 1])
    # One scalar mean and standard deviation across both training features.
    scaled = (x - x[:5600].mean()) / x[:5600].std()
    output.mkdir(parents=True, exist_ok=True)
    (output / "generator.json").write_text(
        json.dumps(
            dict(
                mode=mode,
                seed=seed,
                classes=10 if seed == 42 else 11,
            )
        )
        + "\n"
    )
    for name, rows in (
        ("train", slice(0, 5600)),
        ("val", slice(5600, 6800)),
        ("test", slice(6800, 8000)),
    ):
        arrays = dict(x=scaled[rows], y=labels[rows])
        arrays["x_raw"] = x[rows].astype(np.uint8)
        np.savez_compressed(output / f"{name}.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("archive",), default="archive", help=argparse.SUPPRESS
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    generate(args.output or Path("data/synthetic"), args.mode, args.seed)
