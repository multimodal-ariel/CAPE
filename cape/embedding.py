import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def create_base_embedding_model(
    input_shape=(None,),
    hidden_dim=64,
    embedding_dim=64,
    hidden_layers=3,
    activation="leaky_relu",
):
    inputs = keras.Input(shape=input_shape)

    x = inputs
    for _ in range(hidden_layers):
        if activation == "leaky_relu":
            x = layers.Dense(hidden_dim)(x)
            x = layers.LeakyReLU(alpha=0.1)(x)
        else:
            x = layers.Dense(hidden_dim, activation=activation)(x)

    embedding = layers.Dense(embedding_dim, activation=None)(x)

    base_model = keras.Model(
        inputs=inputs, outputs=embedding, name="BaseEmbeddingModel"
    )
    return base_model


def create_siamese_model(
    num_features,
    hidden_dim=64,
    embedding_dim=64,
    *,
    hidden_layers=3,
    activation="leaky_relu",
):
    base_model = create_base_embedding_model(
        input_shape=(num_features,),
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        hidden_layers=hidden_layers,
        activation=activation,
    )

    input_a = keras.Input(shape=(num_features,), name="input_a")
    input_b = keras.Input(shape=(num_features,), name="input_b")

    emb_a = base_model(input_a)
    emb_b = base_model(input_b)

    siamese_model = keras.Model(
        inputs=[input_a, input_b],
        outputs=[emb_a, emb_b],
        name="SiameseModel",
    )
    return siamese_model


def soft_contrastive_loss(embeddings_i, embeddings_j, similarity, margin=1.0):
    distances = tf.reduce_sum(tf.square(embeddings_i - embeddings_j), axis=1)
    positive_loss = similarity * tf.square(distances)
    negative_loss = (1.0 - similarity) * tf.square(tf.nn.relu(margin - distances))
    loss = tf.reduce_mean(0.5 * (positive_loss + negative_loss))
    return loss


def compute_similarity(distribution_i, distribution_j, alpha=1.0):
    epsilon = 1e-8
    distribution_i = tf.clip_by_value(distribution_i, epsilon, 1.0)
    distribution_j = tf.clip_by_value(distribution_j, epsilon, 1.0)

    mean_distribution = 0.5 * (distribution_i + distribution_j)

    kl_i = tf.reduce_sum(
        distribution_i * tf.math.log(distribution_i / mean_distribution), axis=1
    )
    kl_j = tf.reduce_sum(
        distribution_j * tf.math.log(distribution_j / mean_distribution), axis=1
    )
    js_divergence = 0.5 * (kl_i + kl_j)

    similarity = tf.exp(-alpha * js_divergence)
    return similarity


def pair_generator(x, y, distributions, val=False):
    """
    Pair each observation with another observation from the same batch.
    """
    if isinstance(x, tf.Tensor):
        x_np = x.numpy()
    else:
        x_np = np.asarray(x)

    if isinstance(y, tf.Tensor):
        y_np = y.numpy()
    else:
        y_np = np.asarray(y)

    if isinstance(distributions, tf.Tensor):
        dist_np = distributions.numpy()
    else:
        dist_np = np.asarray(distributions)

    n_samples = x_np.shape[0]
    # A singleton batch has only one possible pairing.
    if n_samples == 1:
        return x_np.copy(), y_np.copy(), dist_np.copy()
    indices = np.random.permutation(n_samples)
    while np.any(indices == np.arange(n_samples)):
        indices = np.random.permutation(n_samples)

    pairs = x_np[indices].copy()
    labels = y_np[indices].copy()
    dist = dist_np[indices].copy()

    return pairs, labels, dist
