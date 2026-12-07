"""Recreate local CAPE split files from authorized harmonized study inputs."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def torch_cpu_permutation(size, rng):
    """Match the historical torch.randperm CPU shuffle using MT19937 uint32 draws."""
    order = np.arange(size)
    for i in range(size - 1):
        j = i + int(rng.randint(0, 2**32, dtype=np.uint32)) % (size - i)
        order[i], order[j] = order[j], order[i]
    return order


def prepare_adni(source):
    with np.load(source, allow_pickle=False) as study:
        if study["x"].shape != (1002, 12, 41):
            raise ValueError(
                "Expected the harmonized 1,002-sequence ADNI archive in its original row order"
            )
        arrays = {key: study[key].astype(np.float32) for key in ("x", "t", "mask")}
        arrays["y"] = study["y"]
        features = study["feat_list"]
    # The original random_split calls share one CPU generator, seeded once.
    rng = np.random.RandomState(0)
    ids = torch_cpu_permutation(len(arrays["x"]), rng)
    trainval, test = ids[:802], ids[802:]
    trainval = trainval[torch_cpu_permutation(len(trainval), rng)]
    for split, indices in (
        ("train", trainval[:642]),
        ("val", trainval[642:]),
        ("test", test),
    ):
        yield (
            split,
            {
                **{key: values[indices] for key, values in arrays.items()},
                "feat_list": features,
            },
        )


def prepare_oai(source):
    with np.load(source, allow_pickle=False) as study:
        if study["x"].shape != (6245, 7, 27):
            raise ValueError(
                "Expected the combined 6,245-knee OAI archive in its original row order"
            )
        arrays = {key: study[key] for key in ("x", "KLG", "WOMAC")}
    # The archived combined file concatenates the existing cohorts in this order.
    for split, rows in (
        ("train", slice(0, 3141)),
        ("test", slice(3141, 5508)),
        ("val", slice(5508, 6245)),
    ):
        yield split, {key: values[rows] for key, values in arrays.items()}


def prepare_iliadd(source):
    for split in ("train", "val", "test"):
        with np.load(source / f"{split}_data.npz", allow_pickle=False) as study:
            dynamic, static, labels = study["x"], study["x_static"], study["y"]
        if (
            dynamic.shape[1:] != (10, 8)
            or static.shape != (len(dynamic), 1, 26)
            or labels.shape != dynamic.shape[:2]
        ):
            raise ValueError(
                f"Expected aligned ten-visit ILIADD v3 inputs in the {split} split"
            )
        baseline = np.repeat(static, dynamic.shape[1], axis=1)
        yield split, {"x": np.concatenate((baseline, dynamic), axis=2), "y": labels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("adni", "oai", "iliadd"))
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Authorized archive or ILIADD v3 split directory",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Private destination directory"
    )
    args = parser.parse_args()
    prepare = {"adni": prepare_adni, "oai": prepare_oai, "iliadd": prepare_iliadd}[
        args.study
    ]
    if args.study == "iliadd" and args.source.resolve() == args.output.resolve():
        parser.error("Choose an output directory separate from the source splits")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as directory:
        temp = Path(directory)
        for split, arrays in prepare(args.source):
            np.savez_compressed(temp / f"{split}_data.npz", **arrays)
        for path in temp.iterdir():
            path.replace(args.output / path.name)


if __name__ == "__main__":
    main()
