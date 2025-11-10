from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import initializers


class FuzzyMembership(keras.layers.Layer):
    """Differentiable Gaussian membership layer that augments input features."""

    def __init__(
        self,
        num_memberships: int = 3,
        trainable_sigma: bool = True,
        epsilon: float = 1e-3,
        activation: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if num_memberships < 1:
            raise ValueError("num_memberships must be >= 1")
        self.num_memberships = num_memberships
        self.trainable_sigma = trainable_sigma
        self.epsilon = float(epsilon)
        self.activation = activation
        self._feature_dim: Optional[int] = None

    def build(self, input_shape: tf.TensorShape) -> None:
        if len(input_shape) != 3:
            raise ValueError(
                "FuzzyMembership expects 3D inputs (batch, time, channels). "
                f"Received shape {input_shape}"
            )
        self._feature_dim = input_shape[-1]
        shape = (self._feature_dim, self.num_memberships)

        mu_init = initializers.RandomUniform(minval=-1.0, maxval=1.0)
        sigma_init = initializers.Constant(0.5)

        self.mu = self.add_weight(
            name="mu",
            shape=shape,
            initializer=mu_init,
            trainable=True,
        )
        self.raw_sigma = self.add_weight(
            name="raw_sigma",
            shape=shape,
            initializer=sigma_init,
            trainable=self.trainable_sigma,
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        sigma = tf.nn.softplus(self.raw_sigma) + self.epsilon
        mu = self.mu

        expanded = tf.expand_dims(inputs, axis=-1)  # (B, T, C, 1)
        mu = tf.reshape(mu, (1, 1, self._feature_dim, self.num_memberships))
        sigma = tf.reshape(sigma, (1, 1, self._feature_dim, self.num_memberships))

        memberships = tf.exp(-tf.square(expanded - mu) / (2.0 * tf.square(sigma)))
        if self.activation:
            memberships = keras.activations.get(self.activation)(memberships)

        memberships = tf.reshape(
            memberships,
            (
                tf.shape(inputs)[0],
                tf.shape(inputs)[1],
                self._feature_dim * self.num_memberships,
            ),
        )
        return tf.concat([inputs, memberships], axis=-1)

    def compute_output_shape(self, input_shape: tf.TensorShape) -> tf.TensorShape:
        batch, time_steps, channels = input_shape
        return tf.TensorShape(
            [batch, time_steps, channels + channels * self.num_memberships]
        )

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {
                "num_memberships": self.num_memberships,
                "trainable_sigma": self.trainable_sigma,
                "epsilon": self.epsilon,
                "activation": self.activation,
            }
        )
        return config

    def visualize(
        self,
        channel: int = 0,
        value_range: Sequence[float] = (-3.0, 3.0),
        num_points: int = 500,
        save_path: Optional[Path | str] = None,
    ) -> None:
        if self._feature_dim is None:
            raise RuntimeError("Layer must be built before visualizing memberships.")
        if channel < 0 or channel >= self._feature_dim:
            raise ValueError(f"channel must be in [0, {self._feature_dim}), got {channel}")

        sigma = tf.nn.softplus(self.raw_sigma[channel]).numpy() + self.epsilon
        mu = self.mu[channel].numpy()

        xs = np.linspace(value_range[0], value_range[1], num_points)
        memberships = [
            np.exp(-np.square(xs - mu_i) / (2.0 * sigma_i ** 2))
            for mu_i, sigma_i in zip(mu, sigma)
        ]

        plt.figure(figsize=(6, 4))
        for idx, curve in enumerate(memberships):
            plt.plot(xs, curve, label=f"MF {idx}")
        plt.title(f"Funkcije pripadnosti (kanal {channel})")
        plt.xlabel("Ulazna vrednost")
        plt.ylabel("Stepen pripadnosti")
        plt.ylim(0.0, 1.05)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        if save_path:
            path = Path(save_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(path, dpi=150)
        else:
            plt.show()
        plt.close()

