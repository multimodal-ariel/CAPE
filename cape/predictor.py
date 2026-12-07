import numpy as np
from tensorflow.keras import layers, models


def add_time_pointer(X, y, num_ts):
    X_data = np.copy(X)
    y_data = np.copy(y)
    x_ts = []
    y_ts = []
    for ts in range(num_ts):
        x_at_ts = np.zeros_like(X_data)
        x_at_ts[:, : ts + 1] = X_data[:, : ts + 1, :]

        # remove x at ts where y is missing
        missing_label_mask = np.sum(y_data[:, ts, :], axis=1) != 0
        x_at_ts = np.transpose(x_at_ts[missing_label_mask, :, :], (0, 2, 1))
        x_at_ts = x_at_ts.reshape(-1, x_at_ts.shape[1] * x_at_ts.shape[2])

        # add time pointer
        x_at_ts = np.concatenate(
            [x_at_ts, np.repeat(ts, x_at_ts.shape[0])[:, None]], axis=1
        )

        x_ts.append(x_at_ts)
        y_ts.append(y_data[missing_label_mask, ts, :])

    x_ts = np.concatenate(x_ts, axis=0)
    y_ts = np.concatenate(y_ts, axis=0)

    return x_ts, y_ts


def create_mlp(input_dim, hidden_dim, num_classes, dropout_rate=0.0):
    network = [layers.Input(shape=(input_dim,))]
    for _ in range(2):
        network.append(layers.Dense(hidden_dim, activation="relu"))
        if dropout_rate:
            network.append(layers.Dropout(dropout_rate))
    network.append(layers.Dense(num_classes, activation="softmax"))
    return models.Sequential(network)
