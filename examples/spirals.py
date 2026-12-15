"""Classify three interleaved spirals with Adam, validation and early stopping.

The spirals cannot be separated by straight lines, so the hidden layers have
to learn curved decision boundaries.
"""

import os
import tempfile

import numpy as np

from neural_network import MLP, StandardScaler, make_spirals, train_test_split

X, y = make_spirals(n_per_class=150, n_classes=3, noise=0.15, seed=0)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=True, seed=0
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, stratify=True, seed=1
)

# Fit the scaler on training data only, then reuse it for every other split.
scaler = StandardScaler().fit(X_train)
X_train, X_val, X_test = (scaler.transform(part) for part in (X_train, X_val, X_test))

model = MLP([2, 64, 64, 3], hidden_activation="relu", seed=0)
print(model, f"with {model.n_parameters} parameters")
history = model.fit(
    X_train,
    y_train,
    epochs=1_000,
    learning_rate=0.01,
    batch_size=32,
    optimizer="adam",
    l2=1e-4,
    validation_data=(X_val, y_val),
    patience=50,
    verbose=100,
)

print(f"Trained for {len(history['loss'])} epochs")
print("Test metrics:", model.evaluate(X_test, y_test))

# Round-trip the trained model through a file.
with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(directory, "spirals.npz")
    model.save(path)
    restored = MLP.load(path)
    assert np.array_equal(restored.predict(X_test), model.predict(X_test))
    print("Saved and reloaded the model: predictions match")
