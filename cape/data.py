"""Read the prepared experiment splits. Arrays are sequence, visit, feature."""

from pathlib import Path

import numpy as np


def read_split(dataset, root, split):
    name = f"{split}.npz" if dataset == "synthetic" else f"{split}_data.npz"
    with np.load(Path(root) / name) as data:
        x = data["x"].astype(np.float32)
        if dataset == "adni":
            selected = np.isin(
                data["feat_list"].astype(str),
                ["FDG", "AV45", "Hippocampus", "Entorhinal"],
            )
            expected = ["FDG", "AV45", "Hippocampus", "Entorhinal"]
            if list(data["feat_list"].astype(str)[selected]) != expected:
                raise ValueError(f"ADNI requires biomarkers in this order: {expected}")
            x = x[:, :, selected]
            y = np.where(data["mask"] == 1, data["y"][:, :, 0], -1)
        elif dataset in ("klg", "womac"):
            y = data[dataset.upper()]
            if dataset == "klg":
                y = np.where(y >= 1, y - 1, y)
            else:
                y = np.where(y >= 0, y >= 5, y)
        else:
            y = data["y"]
    if dataset == "iliadd":
        x[:, 1:, :26] = x[:, :1, :26]
    valid = np.isfinite(y) & (y >= 0)
    available = ~np.isnan(x)
    x = np.where(available, x, 0)
    if dataset in ("klg", "womac", "iliadd") and split == "test":
        has_future_label = np.logical_or.accumulate(valid[:, ::-1], axis=1)[:, ::-1]
        x *= has_future_label[:, :, None]
        available &= has_future_label[:, :, None]
    if dataset != "iliadd":
        available = x != 0
    return x, np.where(valid, y, -1).astype(int), available


def one_hot(labels, classes):
    valid = labels >= 0
    encoded = np.zeros((*labels.shape, classes), dtype=np.float32)
    encoded[valid] = np.eye(classes, dtype=np.float32)[labels[valid]]
    return encoded


def flatten(x):
    return x.transpose(0, 2, 1).reshape(len(x), -1)
