from __future__ import annotations

import itertools
from typing import List, Sequence

import tensorflow as tf
from tensorflow import keras


class AnfisLayer(keras.layers.Layer):
    """Sugeno-type ANFIS layer with Gaussian MFs and linear consequents."""

    def __init__(
        self,
        num_inputs: int,
        num_classes: int,
        num_memberships: int = 2,
        epsilon: float = 1e-6,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.num_inputs = num_inputs
        self.num_classes = num_classes
        self.num_memberships = num_memberships
        self.epsilon = epsilon

        combos = list(itertools.product(range(num_memberships), repeat=num_inputs))
        self._rule_combinations = tf.constant(combos, dtype=tf.int32)
        self.num_rules = len(combos)

    def build(self, input_shape: tf.TensorShape) -> None:
        self.mu = self.add_weight(
            name="mu",
            shape=(self.num_inputs, self.num_memberships),
            initializer="random_normal",
            trainable=True,
        )
        self.raw_sigma = self.add_weight(
            name="raw_sigma",
            shape=(self.num_inputs, self.num_memberships),
            initializer="zeros",
            trainable=True,
        )
        self.consequents = self.add_weight(
            name="consequents",
            shape=(self.num_rules, self.num_classes, self.num_inputs),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.bias = self.add_weight(
            name="bias",
            shape=(self.num_rules, self.num_classes),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def _gaussian_membership(self, inputs: tf.Tensor) -> tf.Tensor:
        sigma = tf.nn.softplus(self.raw_sigma) + self.epsilon
        x = tf.expand_dims(inputs, axis=-1)  # (B, F, 1)
        mu = tf.reshape(self.mu, (1, self.num_inputs, self.num_memberships))
        sigma = tf.reshape(sigma, (1, self.num_inputs, self.num_memberships))
        memberships = tf.exp(-tf.square(x - mu) / (2.0 * tf.square(sigma)))
        return memberships

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        memberships = self._gaussian_membership(inputs)
        batch_size = tf.shape(inputs)[0]

        rule_strengths: List[tf.Tensor] = []
        for rule in tf.unstack(self._rule_combinations, axis=0):
            rule_memberships = []
            for feature_idx, mf_idx in enumerate(tf.unstack(rule)):
                rule_memberships.append(memberships[:, feature_idx, mf_idx])
            stacked = tf.stack(rule_memberships, axis=-1)
            rule_strengths.append(tf.reduce_prod(stacked, axis=-1))

        firing = tf.stack(rule_strengths, axis=1)  # (B, R)
        firing_sum = tf.reduce_sum(firing, axis=1, keepdims=True) + self.epsilon
        firing_norm = firing / firing_sum

        linear_outputs = tf.tensordot(
            inputs, self.consequents, axes=[[1], [2]]
        )  # (B, R, C)
        linear_outputs = linear_outputs + self.bias  # (B, R, C)

        weighted = tf.expand_dims(firing_norm, axis=-1) * linear_outputs
        outputs = tf.reduce_sum(weighted, axis=1)  # (B, C)
        return outputs

    def get_membership_params(self) -> tf.Tensor:
        sigma = tf.nn.softplus(self.raw_sigma) + self.epsilon
        return tf.stack([self.mu, sigma], axis=-1)  # (F, M, 2)

    def get_rule_consequents(self) -> tf.Tensor:
        return self.consequents, self.bias


def build_anfis_classifier(
    num_inputs: int,
    num_classes: int,
    num_memberships: int = 2,
) -> keras.Model:
    inputs = keras.Input(shape=(num_inputs,), name="stat_features")
    anfis_layer = AnfisLayer(
        num_inputs=num_inputs,
        num_classes=num_classes,
        num_memberships=num_memberships,
        name="anfis_layer",
    )
    logits = anfis_layer(inputs)
    outputs = keras.layers.Activation("softmax")(logits)
    model = keras.Model(inputs=inputs, outputs=outputs, name="anfis_classifier")
    return model


