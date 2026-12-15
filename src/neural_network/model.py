"""A compact multilayer perceptron classifier with NumPy backpropagation."""

from numbers import Integral

import numpy as np


class MLP:
    """A fully connected classifier trained with mini-batch gradient descent.

    The final layer produces sigmoid probabilities for binary classification
    and softmax probabilities for multiclass classification. Hidden layers use
    the selected activation function.
    """

    def __init__(self, layer_sizes, hidden_activation="relu", seed=None):
        sizes = tuple(layer_sizes)
        if len(sizes) < 2 or any(
            not isinstance(size, Integral) or isinstance(size, bool) or size <= 0
            for size in sizes
        ):
            raise ValueError("layer_sizes must contain at least two positive integers")
        if hidden_activation not in {"relu", "tanh"}:
            raise ValueError("hidden_activation must be 'relu' or 'tanh'")

        self.layer_sizes = tuple(int(size) for size in sizes)
        self.hidden_activation = hidden_activation
        self._rng = np.random.default_rng(seed)
        self._weights = []
        self._biases = []

        for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            if hidden_activation == "relu":
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self._weights.append(
                self._rng.normal(0.0, scale, size=(fan_in, fan_out))
            )
            self._biases.append(np.zeros((1, fan_out), dtype=float))

    @property
    def is_binary(self):
        """Whether the network has a single binary-classification output."""
        return self.layer_sizes[-1] == 1

    def _features(self, X):
        features = np.asarray(X, dtype=float)
        if features.ndim != 2 or features.shape[1] != self.layer_sizes[0]:
            raise ValueError(
                f"X must have shape (n_samples, {self.layer_sizes[0]})"
            )
        if features.shape[0] == 0 or not np.isfinite(features).all():
            raise ValueError("X must contain at least one sample and finite values")
        return features

    def _targets(self, y, n_samples):
        targets = np.asarray(y)
        n_outputs = self.layer_sizes[-1]

        if self.is_binary:
            targets = np.asarray(targets, dtype=float)
            if targets.ndim == 2 and targets.shape[1] == 1:
                targets = targets[:, 0]
            if targets.ndim != 1 or targets.shape[0] != n_samples:
                raise ValueError(
                    "Binary targets must have shape (n_samples,) or (n_samples, 1)"
                )
            if not np.isfinite(targets).all() or np.any((targets < 0) | (targets > 1)):
                raise ValueError("Binary targets must be finite values between 0 and 1")
            return targets.reshape(-1, 1)

        if targets.ndim == 1:
            if targets.shape[0] != n_samples or not np.issubdtype(
                targets.dtype, np.integer
            ):
                raise ValueError("Class-index targets must be integers with shape (n_samples,)")
            if np.any((targets < 0) | (targets >= n_outputs)):
                raise ValueError(f"Class indices must be between 0 and {n_outputs - 1}")
            encoded = np.zeros((n_samples, n_outputs), dtype=float)
            encoded[np.arange(n_samples), targets.astype(int)] = 1.0
            return encoded

        targets = np.asarray(targets, dtype=float)
        if targets.shape != (n_samples, n_outputs):
            raise ValueError(
                f"Multiclass targets must have shape (n_samples, {n_outputs})"
            )
        if (
            not np.isfinite(targets).all()
            or np.any(targets < 0)
            or not np.allclose(targets.sum(axis=1), 1.0)
        ):
            raise ValueError("One-hot targets must be finite, non-negative, and sum to 1")
        return targets

    def _forward(self, X):
        activations = [X]
        pre_activations = []
        current = X

        for index, (weights, bias) in enumerate(zip(self._weights, self._biases)):
            z = current @ weights + bias
            pre_activations.append(z)
            if index < len(self._weights) - 1:
                current = self._activate(z)
            else:
                current = z
            activations.append(current)
        return activations[-1], activations, pre_activations

    def _activate(self, values):
        if self.hidden_activation == "relu":
            return np.maximum(values, 0.0)
        return np.tanh(values)

    def _probabilities(self, logits):
        if self.is_binary:
            logits = np.clip(logits, -500.0, 500.0)
            return 1.0 / (1.0 + np.exp(-logits))
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        return exponentials / exponentials.sum(axis=1, keepdims=True)

    def _loss(self, logits, targets):
        if self.is_binary:
            return np.mean(np.logaddexp(0.0, logits) - targets * logits)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_normalizer = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        log_probabilities = shifted - log_normalizer
        return -np.mean(np.sum(targets * log_probabilities, axis=1))

    def _gradients(self, logits, targets, activations, pre_activations):
        delta = (self._probabilities(logits) - targets) / targets.shape[0]
        weight_gradients = [None] * len(self._weights)
        bias_gradients = [None] * len(self._biases)

        for index in range(len(self._weights) - 1, -1, -1):
            weight_gradients[index] = activations[index].T @ delta
            bias_gradients[index] = delta.sum(axis=0, keepdims=True)
            if index > 0:
                delta = delta @ self._weights[index].T
                if self.hidden_activation == "relu":
                    delta *= pre_activations[index - 1] > 0
                else:
                    hidden = activations[index]
                    delta *= 1.0 - hidden**2

        return weight_gradients, bias_gradients

    def fit(
        self,
        X,
        y,
        epochs=100,
        learning_rate=0.01,
        batch_size=32,
        shuffle=True,
    ):
        """Train on feature rows and return loss and accuracy for each epoch."""
        features = self._features(X)
        targets = self._targets(y, features.shape[0])
        if (
            not isinstance(epochs, Integral)
            or isinstance(epochs, bool)
            or epochs <= 0
        ):
            raise ValueError("epochs must be a positive integer")
        if (
            not isinstance(batch_size, Integral)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite number")

        history = {"loss": [], "accuracy": []}
        for _ in range(epochs):
            if shuffle:
                indices = self._rng.permutation(features.shape[0])
            else:
                indices = np.arange(features.shape[0])

            for start in range(0, features.shape[0], batch_size):
                batch_indices = indices[start : start + batch_size]
                logits, activations, pre_activations = self._forward(
                    features[batch_indices]
                )
                weight_gradients, bias_gradients = self._gradients(
                    logits, targets[batch_indices], activations, pre_activations
                )
                for index in range(len(self._weights)):
                    self._weights[index] -= learning_rate * weight_gradients[index]
                    self._biases[index] -= learning_rate * bias_gradients[index]

            epoch_logits, _, _ = self._forward(features)
            history["loss"].append(self._loss(epoch_logits, targets))
            history["accuracy"].append(self._accuracy(self.predict(features), targets))

        return history

    def predict_proba(self, X):
        """Return class probabilities for each feature row."""
        features = self._features(X)
        logits, _, _ = self._forward(features)
        return self._probabilities(logits)

    def predict(self, X):
        """Return binary labels or multiclass class indices."""
        probabilities = self.predict_proba(X)
        if self.is_binary:
            return (probabilities[:, 0] >= 0.5).astype(int)
        return np.argmax(probabilities, axis=1)

    def evaluate(self, X, y):
        """Return cross-entropy loss and classification accuracy."""
        features = self._features(X)
        targets = self._targets(y, features.shape[0])
        logits, _, _ = self._forward(features)
        return {
            "loss": float(self._loss(logits, targets)),
            "accuracy": self._accuracy(self.predict(features), targets),
        }

    def _accuracy(self, predictions, targets):
        if self.is_binary:
            expected = (targets[:, 0] >= 0.5).astype(int)
        else:
            expected = np.argmax(targets, axis=1)
        return float(np.mean(predictions == expected))
