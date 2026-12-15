"""A compact multilayer perceptron classifier with NumPy backpropagation."""

from numbers import Integral, Real

import numpy as np

from .activations import get_activation, sigmoid
from .optimizers import make_optimizer

_FORMAT_VERSION = 1


def _check_positive_int(name, value, allow_zero=False):
    if (
        not isinstance(value, Integral)
        or isinstance(value, bool)
        or value < 0
        or (value == 0 and not allow_zero)
    ):
        kind = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {kind} integer")
    return int(value)


def _check_non_negative_float(name, value):
    if (
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a non-negative finite number")
    return float(value)


class MLP:
    """A fully connected classifier trained with mini-batch gradient descent.

    The final layer produces sigmoid probabilities for binary classification
    (one output unit) and softmax probabilities for multiclass classification
    (two or more output units). Hidden layers use ``hidden_activation``:
    ``"relu"``, ``"leaky_relu"``, ``"tanh"`` or ``"sigmoid"``.
    """

    def __init__(self, layer_sizes, hidden_activation="relu", seed=None):
        sizes = tuple(layer_sizes)
        if len(sizes) < 2 or any(
            not isinstance(size, Integral) or isinstance(size, bool) or size <= 0
            for size in sizes
        ):
            raise ValueError("layer_sizes must contain at least two positive integers")
        self._activation = get_activation(hidden_activation)

        self.layer_sizes = tuple(int(size) for size in sizes)
        self.hidden_activation = hidden_activation
        self._rng = np.random.default_rng(seed)
        self._weights = []
        self._biases = []

        for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            if self._activation.init == "he":
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self._weights.append(self._rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self._biases.append(np.zeros((1, fan_out), dtype=float))

    def __repr__(self):
        return (
            f"MLP(layer_sizes={list(self.layer_sizes)!r}, "
            f"hidden_activation={self.hidden_activation!r})"
        )

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    @property
    def is_binary(self):
        """Whether the network has a single binary-classification output."""
        return self.layer_sizes[-1] == 1

    @property
    def n_features(self):
        """Number of input features the network expects."""
        return self.layer_sizes[0]

    @property
    def n_classes(self):
        """Number of classes the network predicts (2 for binary models)."""
        return 2 if self.is_binary else self.layer_sizes[-1]

    @property
    def n_parameters(self):
        """Total number of trainable weights and biases."""
        return sum(w.size + b.size for w, b in zip(self._weights, self._biases))

    @property
    def weights(self):
        """Copies of the weight matrices, one ``(fan_in, fan_out)`` per layer."""
        return [w.copy() for w in self._weights]

    @property
    def biases(self):
        """Copies of the bias rows, one ``(1, fan_out)`` per layer."""
        return [b.copy() for b in self._biases]

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------
    def _features(self, X):
        try:
            features = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("X must contain numeric values") from error
        if features.ndim != 2 or features.shape[1] != self.n_features:
            raise ValueError(f"X must have shape (n_samples, {self.n_features})")
        if features.shape[0] == 0 or not np.isfinite(features).all():
            raise ValueError("X must contain at least one sample and finite values")
        return features

    def _targets(self, y, n_samples):
        targets = np.asarray(y)
        n_outputs = self.layer_sizes[-1]
        if targets.dtype == object or not (
            np.issubdtype(targets.dtype, np.number) or targets.dtype == bool
        ):
            raise ValueError("y must contain numeric values")

        if self.is_binary:
            targets = targets.astype(float)
            if targets.ndim == 2 and targets.shape[1] == 1:
                targets = targets[:, 0]
            if targets.ndim != 1 or targets.shape[0] != n_samples:
                raise ValueError(
                    "Binary targets must have shape (n_samples,) or (n_samples, 1)"
                )
            if not np.isfinite(targets).all() or np.any((targets < 0) | (targets > 1)):
                raise ValueError("Binary targets must be finite values between 0 and 1")
            return targets.reshape(-1, 1)

        # A single column of class indices is accepted as well as a 1D array.
        if targets.ndim == 2 and targets.shape[1] == 1:
            targets = targets[:, 0]

        if targets.ndim == 1:
            if targets.shape[0] != n_samples:
                raise ValueError("Class-index targets must have shape (n_samples,)")
            if targets.dtype == bool or (
                not np.issubdtype(targets.dtype, np.integer)
                and not (
                    np.isfinite(targets).all()
                    and np.array_equal(targets, np.round(targets))
                )
            ):
                raise ValueError("Class-index targets must be whole numbers")
            if np.any((targets < 0) | (targets >= n_outputs)):
                raise ValueError(f"Class indices must be between 0 and {n_outputs - 1}")
            encoded = np.zeros((n_samples, n_outputs), dtype=float)
            encoded[np.arange(n_samples), targets.astype(int)] = 1.0
            return encoded

        targets = targets.astype(float)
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

    # ------------------------------------------------------------------
    # Forward pass, loss and backpropagation
    # ------------------------------------------------------------------
    def _forward(self, X):
        """Return output logits plus every layer's activations and inputs."""
        activations = [X]
        pre_activations = []
        current = X
        last = len(self._weights) - 1

        for index, (weights, bias) in enumerate(zip(self._weights, self._biases)):
            z = current @ weights + bias
            pre_activations.append(z)
            current = z if index == last else self._activation.forward(z)
            activations.append(current)
        return activations[-1], activations, pre_activations

    def _probabilities(self, logits):
        if self.is_binary:
            return sigmoid(logits)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        return exponentials / exponentials.sum(axis=1, keepdims=True)

    def _labels(self, probabilities):
        if self.is_binary:
            return (probabilities[:, 0] >= 0.5).astype(int)
        return np.argmax(probabilities, axis=1)

    def _loss(self, logits, targets):
        """Mean cross-entropy, computed from logits for numerical stability."""
        if self.is_binary:
            # log(1 + e^z) - t*z is binary cross-entropy written in logits.
            return float(np.mean(np.logaddexp(0.0, logits) - targets * logits))
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_normalizer = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        log_probabilities = shifted - log_normalizer
        return float(-np.mean(np.sum(targets * log_probabilities, axis=1)))

    def _penalty(self, l2):
        if not l2:
            return 0.0
        return 0.5 * l2 * float(sum(np.sum(w**2) for w in self._weights))

    def _gradients(self, logits, targets, activations, pre_activations, l2=0.0):
        # For sigmoid + binary cross-entropy and for softmax + categorical
        # cross-entropy, the gradient with respect to the logits is p - t.
        delta = (self._probabilities(logits) - targets) / targets.shape[0]
        weight_gradients = [None] * len(self._weights)
        bias_gradients = [None] * len(self._biases)

        for index in range(len(self._weights) - 1, -1, -1):
            weight_gradients[index] = activations[index].T @ delta
            if l2:
                weight_gradients[index] += l2 * self._weights[index]
            bias_gradients[index] = delta.sum(axis=0, keepdims=True)
            if index > 0:
                delta = delta @ self._weights[index].T
                delta *= self._activation.derivative(
                    pre_activations[index - 1], activations[index]
                )

        return weight_gradients, bias_gradients

    def loss_and_gradients(self, X, y, l2=0.0):
        """Return ``(loss, weight_gradients, bias_gradients)`` for a batch.

        The loss includes the L2 penalty ``0.5 * l2 * sum(W**2)``. This is the
        computation used by :meth:`fit`, exposed for inspection and gradient
        checking.
        """
        features = self._features(X)
        targets = self._targets(y, features.shape[0])
        l2 = _check_non_negative_float("l2", l2)
        logits, activations, pre_activations = self._forward(features)
        loss = self._loss(logits, targets) + self._penalty(l2)
        weight_gradients, bias_gradients = self._gradients(
            logits, targets, activations, pre_activations, l2
        )
        return loss, weight_gradients, bias_gradients

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(
        self,
        X,
        y,
        epochs=100,
        learning_rate=0.01,
        batch_size=32,
        shuffle=True,
        optimizer="sgd",
        momentum=0.0,
        l2=0.0,
        validation_data=None,
        patience=None,
        min_delta=0.0,
        verbose=0,
    ):
        """Train on feature rows and return per-epoch metrics.

        Parameters
        ----------
        optimizer : {"sgd", "rmsprop", "adam"} or Optimizer
            Update rule. A name is built with ``learning_rate`` (and
            ``momentum`` for SGD); an :class:`~neural_network.optimizers.Optimizer`
            instance is used as given, with its own settings.
        l2 : float
            L2 weight-decay strength. Biases are not regularized.
        validation_data : tuple, optional
            ``(X_val, y_val)`` evaluated after every epoch.
        patience : int, optional
            Stop early once the monitored loss (``val_loss`` when validation
            data is given, otherwise ``loss``) has not improved by more than
            ``min_delta`` for this many epochs. The weights from the best
            epoch are restored.
        verbose : int
            Print metrics every ``verbose`` epochs; 0 is silent.

        Returns
        -------
        dict
            Lists of ``loss`` and ``accuracy`` per epoch, plus ``val_loss``
            and ``val_accuracy`` when validation data is given. Losses are
            cross-entropy without the L2 penalty, so they are comparable
            between training and validation data.
        """
        features = self._features(X)
        targets = self._targets(y, features.shape[0])
        epochs = _check_positive_int("epochs", epochs)
        batch_size = _check_positive_int("batch_size", batch_size)
        l2 = _check_non_negative_float("l2", l2)
        min_delta = _check_non_negative_float("min_delta", min_delta)
        verbose = _check_positive_int("verbose", verbose, allow_zero=True)
        if patience is not None:
            patience = _check_positive_int("patience", patience)
        optimizer = make_optimizer(optimizer, learning_rate, momentum)

        validation = None
        if validation_data is not None:
            if not isinstance(validation_data, (tuple, list)) or len(validation_data) != 2:
                raise ValueError("validation_data must be a (X_val, y_val) pair")
            val_features = self._features(validation_data[0])
            validation = (
                val_features,
                self._targets(validation_data[1], val_features.shape[0]),
            )

        history = {"loss": [], "accuracy": []}
        if validation is not None:
            history["val_loss"] = []
            history["val_accuracy"] = []
        monitor = "val_loss" if validation is not None else "loss"
        best_loss = np.inf
        best_state = None
        epochs_without_improvement = 0

        parameters = self._weights + self._biases
        n_samples = features.shape[0]
        for epoch in range(1, epochs + 1):
            if shuffle:
                indices = self._rng.permutation(n_samples)
            else:
                indices = np.arange(n_samples)

            for start in range(0, n_samples, batch_size):
                batch_indices = indices[start : start + batch_size]
                logits, activations, pre_activations = self._forward(
                    features[batch_indices]
                )
                weight_gradients, bias_gradients = self._gradients(
                    logits, targets[batch_indices], activations, pre_activations, l2
                )
                optimizer.step(parameters, weight_gradients + bias_gradients)

            loss, accuracy = self._metrics(features, targets)
            history["loss"].append(loss)
            history["accuracy"].append(accuracy)
            if validation is not None:
                val_loss, val_accuracy = self._metrics(*validation)
                history["val_loss"].append(val_loss)
                history["val_accuracy"].append(val_accuracy)

            if verbose and (epoch % verbose == 0 or epoch == epochs):
                summary = " - ".join(
                    f"{key}: {values[-1]:.4f}" for key, values in history.items()
                )
                print(f"Epoch {epoch}/{epochs} - {summary}")

            if patience is not None:
                current = history[monitor][-1]
                if current < best_loss - min_delta:
                    best_loss = current
                    best_state = ([w.copy() for w in self._weights],
                                  [b.copy() for b in self._biases])
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= patience:
                        if verbose:
                            print(f"Early stopping at epoch {epoch}")
                        break

        if best_state is not None:
            # Copy into the existing arrays so references stay valid.
            for target, source in zip(self._weights + self._biases,
                                      best_state[0] + best_state[1]):
                target[...] = source

        return history

    def _metrics(self, features, targets):
        logits, _, _ = self._forward(features)
        predictions = self._labels(self._probabilities(logits))
        return self._loss(logits, targets), self._accuracy(predictions, targets)

    def _accuracy(self, predictions, targets):
        if self.is_binary:
            expected = (targets[:, 0] >= 0.5).astype(int)
        else:
            expected = np.argmax(targets, axis=1)
        return float(np.mean(predictions == expected))

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict_proba(self, X):
        """Return class probabilities for each feature row.

        Binary models return the positive-class probability with shape
        ``(n, 1)``; multiclass models return shape ``(n, n_classes)``.
        """
        logits, _, _ = self._forward(self._features(X))
        return self._probabilities(logits)

    def predict(self, X):
        """Return binary labels or multiclass class indices."""
        return self._labels(self.predict_proba(X))

    def evaluate(self, X, y):
        """Return cross-entropy loss and classification accuracy."""
        features = self._features(X)
        targets = self._targets(y, features.shape[0])
        loss, accuracy = self._metrics(features, targets)
        return {"loss": loss, "accuracy": accuracy}

    def score(self, X, y):
        """Return classification accuracy."""
        return self.evaluate(X, y)["accuracy"]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path):
        """Save the architecture and parameters to a ``.npz`` file.

        As with :func:`numpy.savez`, ``.npz`` is appended to ``path`` when it
        has no such extension.
        """
        arrays = {
            "format_version": np.array(_FORMAT_VERSION),
            "layer_sizes": np.array(self.layer_sizes),
            "hidden_activation": np.array(self.hidden_activation),
        }
        for index, (weights, bias) in enumerate(zip(self._weights, self._biases)):
            arrays[f"weight_{index}"] = weights
            arrays[f"bias_{index}"] = bias
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path, seed=None):
        """Load a model written by :meth:`save`.

        ``seed`` sets the random generator used for shuffling in later calls
        to :meth:`fit`.
        """
        with np.load(path, allow_pickle=False) as data:
            version = int(data["format_version"])
            if version != _FORMAT_VERSION:
                raise ValueError(f"Unsupported model file version: {version}")
            model = cls(
                data["layer_sizes"].tolist(),
                hidden_activation=str(data["hidden_activation"]),
                seed=seed,
            )
            for index in range(len(model._weights)):
                weights = np.asarray(data[f"weight_{index}"], dtype=float)
                bias = np.asarray(data[f"bias_{index}"], dtype=float)
                if (
                    weights.shape != model._weights[index].shape
                    or bias.shape != model._biases[index].shape
                ):
                    raise ValueError(f"Layer {index} has parameters of the wrong shape")
                model._weights[index] = weights
                model._biases[index] = bias
        return model
