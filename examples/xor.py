"""Train a small MLP to learn the XOR function."""

import numpy as np

from neural_network import MLP


X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([0, 1, 1, 0])

model = MLP([2, 8, 1], hidden_activation="tanh", seed=7)
history = model.fit(X, y, epochs=2_000, learning_rate=0.1)

print("Predictions:", model.predict(X))
print("Probabilities:", model.predict_proba(X).ravel())
print("Final training loss:", history["loss"][-1])
