"""Activation functions for hidden layers, with their derivatives.

Each activation stores a forward function, a derivative, and the weight
initialization scheme that suits it. The derivative receives both the
pre-activation values ``z`` and the activation output ``a`` so that functions
such as tanh and sigmoid can reuse the output they already computed.
"""

from collections import namedtuple

import numpy as np

Activation = namedtuple("Activation", ["forward", "derivative", "init"])

LEAKY_RELU_SLOPE = 0.01


def sigmoid(z):
    """Numerically stable logistic sigmoid."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def _relu(z):
    return np.maximum(z, 0.0)


def _relu_derivative(z, a):
    return (z > 0).astype(float)


def _leaky_relu(z):
    return np.where(z > 0, z, LEAKY_RELU_SLOPE * z)


def _leaky_relu_derivative(z, a):
    return np.where(z > 0, 1.0, LEAKY_RELU_SLOPE)


def _tanh(z):
    return np.tanh(z)


def _tanh_derivative(z, a):
    return 1.0 - a**2


def _sigmoid_derivative(z, a):
    return a * (1.0 - a)


# "he" initialization keeps ReLU-family signals from shrinking layer to layer;
# "glorot" balances fan-in and fan-out for saturating activations.
ACTIVATIONS = {
    "relu": Activation(_relu, _relu_derivative, "he"),
    "leaky_relu": Activation(_leaky_relu, _leaky_relu_derivative, "he"),
    "tanh": Activation(_tanh, _tanh_derivative, "glorot"),
    "sigmoid": Activation(sigmoid, _sigmoid_derivative, "glorot"),
}


def get_activation(name):
    """Return the :class:`Activation` registered under ``name``."""
    if not isinstance(name, str) or name not in ACTIVATIONS:
        choices = ", ".join(repr(key) for key in ACTIVATIONS)
        raise ValueError(f"hidden_activation must be one of {choices}")
    return ACTIVATIONS[name]
