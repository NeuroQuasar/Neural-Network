"""Small data utilities: splitting, scaling, encoding, and toy datasets."""

from numbers import Integral, Real

import numpy as np


def train_test_split(X, y, test_size=0.25, shuffle=True, stratify=False, seed=None):
    """Split features and targets into training and test sets.

    ``test_size`` is either a fraction in ``(0, 1)`` or a number of samples.
    With ``stratify=True`` each class keeps (approximately) its proportion in
    both splits; ``y`` must then hold class labels.

    Returns ``X_train, X_test, y_train, y_test``.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    n_samples = X.shape[0] if X.ndim else 0
    if n_samples < 2 or y.shape[:1] != (n_samples,):
        raise ValueError("X and y need the same number of samples (at least 2)")

    if isinstance(test_size, Real) and not isinstance(test_size, (bool, Integral)):
        if not 0.0 < test_size < 1.0:
            raise ValueError("A fractional test_size must be between 0 and 1")
        n_test = int(np.ceil(test_size * n_samples))
    elif isinstance(test_size, Integral) and not isinstance(test_size, bool):
        n_test = int(test_size)
    else:
        raise ValueError("test_size must be a fraction or a number of samples")
    if not 0 < n_test < n_samples:
        raise ValueError("test_size must leave at least one sample in each split")

    rng = np.random.default_rng(seed)
    if stratify:
        if not shuffle:
            raise ValueError("stratify requires shuffle=True")
        labels = y if y.ndim == 1 else np.argmax(y, axis=1)
        test_indices = []
        classes, counts = np.unique(labels, return_counts=True)
        # Allocate test samples to classes in proportion to class size,
        # handing leftover slots to the classes with the largest remainders.
        exact = counts * n_test / n_samples
        allocation = np.floor(exact).astype(int)
        for index in np.argsort(-(exact - allocation))[: n_test - allocation.sum()]:
            allocation[index] += 1
        for label, take in zip(classes, allocation):
            members = rng.permutation(np.flatnonzero(labels == label))
            test_indices.extend(members[:take])
        test_mask = np.zeros(n_samples, dtype=bool)
        test_mask[test_indices] = True
        train_indices = rng.permutation(np.flatnonzero(~test_mask))
        test_indices = rng.permutation(np.flatnonzero(test_mask))
    else:
        order = rng.permutation(n_samples) if shuffle else np.arange(n_samples)
        test_indices = order[:n_test]
        train_indices = order[n_test:]

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


class StandardScaler:
    """Scale each feature to zero mean and unit variance.

    Fit the scaler on training data only, then apply the same transform to
    validation and test data. Constant features are centred but not scaled.
    """

    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = self._check(X, fitted=False)
        self.mean_ = X.mean(axis=0)
        scale = X.std(axis=0)
        scale[scale == 0.0] = 1.0
        self.scale_ = scale
        return self

    def transform(self, X):
        return (self._check(X) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        return self._check(X) * self.scale_ + self.mean_

    def _check(self, X, fitted=True):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] == 0 or not np.isfinite(X).all():
            raise ValueError("X must be a non-empty 2D array of finite values")
        if fitted:
            if self.mean_ is None:
                raise ValueError("StandardScaler must be fitted before use")
            if X.shape[1] != self.mean_.shape[0]:
                raise ValueError(f"X must have {self.mean_.shape[0]} features")
        return X


def one_hot(labels, n_classes=None):
    """Encode integer class labels as one-hot rows."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be a 1D array of integers")
    if labels.size and labels.min() < 0:
        raise ValueError("labels must be non-negative")
    if n_classes is None:
        n_classes = int(labels.max()) + 1 if labels.size else 0
    if labels.size and labels.max() >= n_classes:
        raise ValueError("n_classes must be greater than every label")
    encoded = np.zeros((labels.size, n_classes), dtype=float)
    encoded[np.arange(labels.size), labels] = 1.0
    return encoded


def make_spirals(n_per_class=100, n_classes=3, noise=0.2, seed=None):
    """Interleaved 2D spirals: a classic non-linearly-separable problem.

    Returns features with shape ``(n_per_class * n_classes, 2)`` and integer
    labels with shape ``(n_per_class * n_classes,)``.
    """
    if not isinstance(n_per_class, Integral) or n_per_class < 1:
        raise ValueError("n_per_class must be a positive integer")
    if not isinstance(n_classes, Integral) or n_classes < 2:
        raise ValueError("n_classes must be an integer of at least 2")
    if not isinstance(noise, Real) or noise < 0:
        raise ValueError("noise must be a non-negative number")

    rng = np.random.default_rng(seed)
    features = np.empty((n_per_class * n_classes, 2))
    labels = np.empty(n_per_class * n_classes, dtype=int)
    radius = np.linspace(0.0, 1.0, n_per_class)
    for label in range(n_classes):
        rows = slice(label * n_per_class, (label + 1) * n_per_class)
        angle = (
            np.linspace(label * 4.0, (label + 1) * 4.0, n_per_class)
            + rng.normal(0.0, noise, n_per_class)
        )
        features[rows] = np.column_stack([radius * np.sin(angle), radius * np.cos(angle)])
        labels[rows] = label
    return features, labels


def make_xor(n_samples=200, noise=0.1, seed=None):
    """Noisy points around the four XOR corners, with binary labels."""
    if not isinstance(n_samples, Integral) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer")
    if not isinstance(noise, Real) or noise < 0:
        raise ValueError("noise must be a non-negative number")
    rng = np.random.default_rng(seed)
    corners = rng.integers(0, 2, size=(n_samples, 2))
    labels = np.logical_xor(corners[:, 0], corners[:, 1]).astype(int)
    features = corners + rng.normal(0.0, noise, size=(n_samples, 2))
    return features, labels
