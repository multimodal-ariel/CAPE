from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np


def load_keras_compat_model(model_path: Path):
    import h5py
    import tensorflow as tf

    model_path = Path(model_path)
    try:
        return tf.keras.models.load_model(str(model_path), compile=False)
    except Exception:
        if not zipfile.is_zipfile(model_path):
            if model_path.suffix.lower() in {".h5", ".hdf5"}:
                return _load_legacy_h5_sequential_model(model_path)
            raise

    with zipfile.ZipFile(model_path) as archive:
        config = json.loads(archive.read("config.json"))
        weights_blob = archive.read("model.weights.h5")

    model_config = config["config"]
    layers = model_config["layers"]
    input_shape = tuple(layers[0]["config"]["batch_shape"][1:])
    model = tf.keras.Sequential(name=model_config.get("name"))
    model.add(
        tf.keras.layers.InputLayer(
            input_shape=input_shape, name=layers[0]["config"].get("name")
        )
    )

    for layer in layers[1:]:
        _add_classifier_layer_from_config(model, layer)

    temp_dir = tempfile.mkdtemp(prefix="keras_compat_")
    try:
        weights_path = Path(temp_dir) / "model.weights.h5"
        weights_path.write_bytes(weights_blob)
        with h5py.File(str(weights_path), "r") as weights_file:
            for layer in model.layers:
                if layer.name not in weights_file["layers"]:
                    continue
                vars_group = weights_file["layers"][layer.name]["vars"]
                weights = [
                    vars_group[key][()] for key in sorted(vars_group.keys(), key=int)
                ]
                if weights:
                    layer.set_weights(weights)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return model


def _add_classifier_layer_from_config(model, layer: dict[str, Any]) -> None:
    import tensorflow as tf

    layer_config = layer["config"]
    if layer["class_name"] == "Dense":
        model.add(
            tf.keras.layers.Dense(
                units=int(layer_config["units"]),
                activation=layer_config["activation"],
                use_bias=bool(layer_config["use_bias"]),
                name=layer_config["name"],
            )
        )
    elif layer["class_name"] == "Dropout":
        model.add(
            tf.keras.layers.Dropout(
                rate=float(layer_config["rate"]), name=layer_config["name"]
            )
        )
    else:
        raise ValueError(f"Unsupported classifier layer type: {layer['class_name']}")


def _load_legacy_h5_sequential_model(model_path: Path):
    import h5py
    import tensorflow as tf

    with h5py.File(str(model_path), "r") as handle:
        raw_config = handle.attrs.get("model_config")
        if raw_config is None:
            raise ValueError(f"No model_config found in {model_path}")
        model_config = json.loads(
            raw_config if isinstance(raw_config, str) else raw_config.decode("utf-8")
        )
        layers = model_config["config"]["layers"]
        first_layer_config = layers[0]["config"]
        batch_shape = first_layer_config.get(
            "batch_shape", first_layer_config.get("batch_input_shape")
        )
        input_shape = tuple(batch_shape[1:])
        layer_start = 1 if layers[0]["class_name"] == "InputLayer" else 0

        model = tf.keras.Sequential(
            name=model_config["config"].get("name", "legacy_h5_sequential")
        )
        input_name = first_layer_config.get("name") if layer_start == 1 else "input"
        model.add(tf.keras.layers.InputLayer(input_shape=input_shape, name=input_name))
        for layer in layers[layer_start:]:
            _add_classifier_layer_from_config(model, layer)

        model(tf.zeros((1,) + input_shape))
        weights_root = handle.get("model_weights")
        if weights_root is None:
            raise ValueError(f"No model_weights found in {model_path}")

        for layer in model.layers:
            if layer.name not in weights_root:
                if layer.weights:
                    raise ValueError(f"Missing weights for {layer.name}")
                continue
            nested = weights_root[layer.name]
            if "sequential" in nested and layer.name in nested["sequential"]:
                nested = nested["sequential"][layer.name]
            if layer.name in nested:
                nested = nested[layer.name]
            layer_weights = _dense_weights_from_group(nested)
            if layer.weights:
                layer.set_weights(layer_weights)

    return model


def _dense_weights_from_group(group) -> list[np.ndarray]:
    weights = []
    if "kernel" in group:
        weights.append(group["kernel"][()])
    elif "kernel:0" in group:
        weights.append(group["kernel:0"][()])
    if "bias" in group:
        weights.append(group["bias"][()])
    elif "bias:0" in group:
        weights.append(group["bias:0"][()])
    if not weights and "vars" in group:
        vars_group = group["vars"]
        weights = [vars_group[key][()] for key in sorted(vars_group.keys(), key=int)]
    return weights


def _build_embedding_tower_from_config(base_model: dict[str, Any]):
    import tensorflow as tf

    base_layers = base_model["config"]["layers"]
    input_shape = tuple(base_layers[0]["config"]["batch_shape"][1:])

    tower = tf.keras.Sequential(name=base_model["config"].get("name"))
    tower.add(
        tf.keras.layers.InputLayer(input_shape=input_shape, name=base_layers[0]["name"])
    )

    for layer in base_layers[1:]:
        layer_config = layer["config"]
        if layer["class_name"] == "Dense":
            tower.add(
                tf.keras.layers.Dense(
                    units=int(layer_config["units"]),
                    activation=layer_config["activation"],
                    use_bias=bool(layer_config["use_bias"]),
                    name=layer_config["name"],
                )
            )
        elif layer["class_name"] == "LeakyReLU":
            alpha = layer_config.get("negative_slope", layer_config.get("alpha", 0.1))
            tower.add(tf.keras.layers.LeakyReLU(alpha=alpha, name=layer_config["name"]))
        else:
            raise ValueError(
                f"Unsupported embedding tower layer type: {layer['class_name']}"
            )
    return tower


def _load_embedding_weights_from_h5(weights_path: Path, tower) -> None:
    import h5py

    with h5py.File(str(weights_path), "r") as handle:
        if "model_weights" in handle:
            weights_group = handle["model_weights"]["BaseEmbeddingModel"]
            for layer in tower.layers:
                if layer.name not in weights_group:
                    if layer.weights:
                        raise ValueError(f"Missing weights for {layer.name}")
                    continue
                layer_weights = _dense_weights_from_group(weights_group[layer.name])
                if layer.weights:
                    layer.set_weights(layer_weights)
            return

        layer_root = handle["layers"]["BaseEmbeddingModel"]["layers"]
        for layer in tower.layers:
            if layer.name not in layer_root:
                if layer.weights:
                    raise ValueError(f"Missing weights for {layer.name}")
                continue
            vars_group = layer_root[layer.name]["vars"]
            weights = [
                vars_group[key][()] for key in sorted(vars_group.keys(), key=int)
            ]
            if weights:
                layer.set_weights(weights)


def load_siamese_embedding_tower(model_path: Path):
    import h5py
    import tensorflow as tf

    model_path = Path(model_path)
    try:
        model = tf.keras.models.load_model(str(model_path))
        return tf.keras.Model(model.inputs[0], model.outputs[0])
    except Exception:
        pass

    if zipfile.is_zipfile(model_path):
        with zipfile.ZipFile(model_path) as archive:
            config = json.loads(archive.read("config.json"))
            weights_blob = archive.read("model.weights.h5")
        base_model = next(
            layer
            for layer in config["config"]["layers"]
            if layer["class_name"] == "Functional"
            and layer["name"] == "BaseEmbeddingModel"
        )
        tower = _build_embedding_tower_from_config(base_model)
        temp_dir = tempfile.mkdtemp(prefix="siamese_compat_")
        try:
            weights_path = Path(temp_dir) / "model.weights.h5"
            weights_path.write_bytes(weights_blob)
            _load_embedding_weights_from_h5(weights_path, tower)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
        return tower

    with h5py.File(str(model_path), "r") as handle:
        config = handle.attrs.get("model_config")
        config = json.loads(
            config if isinstance(config, str) else config.decode("utf-8")
        )
        base_model = next(
            (
                layer
                for layer in config["config"]["layers"]
                if layer["class_name"] == "Functional"
                and layer["name"] == "BaseEmbeddingModel"
            ),
            None,
        )
        if base_model is None:
            model = tf.keras.models.model_from_json(json.dumps(config))
            model(tf.zeros((1,) + tuple(model.inputs[0].shape.as_list()[1:])))
            weights_root = handle.get("model_weights")
            if weights_root is not None:
                for layer in model.layers:
                    if layer.name not in weights_root:
                        continue
                    nested = weights_root[layer.name]
                    if layer.name in nested:
                        nested = nested[layer.name]
                    layer_weights = _dense_weights_from_group(nested)
                    if layer_weights:
                        layer.set_weights(layer_weights)
            return tf.keras.Model(model.inputs[0], model.outputs[0])

    tower = _build_embedding_tower_from_config(base_model)
    _load_embedding_weights_from_h5(model_path, tower)
    return tower
