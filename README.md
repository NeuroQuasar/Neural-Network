# Neural Network

A small, educational multilayer perceptron (MLP) classifier implemented with
NumPy. It includes mini-batch gradient descent, ReLU or tanh hidden layers,
sigmoid binary classification, and softmax multiclass classification. The
forward pass and backpropagation are implemented in the project so you can
follow how training works.

## Install

Python 3.10 or later is required.

```bash
python -m pip install .
```

## Quick start

```python
import numpy as np
from neural_network import MLP

# XOR: each row is one example; binary targets are 0 or 1.
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([0, 1, 1, 0])

model = MLP([2, 8, 1], hidden_activation="tanh", seed=7)
history = model.fit(X, y, epochs=2_000, learning_rate=0.1)

print("Predictions:", model.predict(X))
print("Probabilities:", model.predict_proba(X).ravel())
print("Final training loss:", history["loss"][-1])
print("Evaluation:", model.evaluate(X, y))
```

Run the complete example with `python examples/xor.py`.

## API

- `MLP(layer_sizes, hidden_activation="relu", seed=None)` creates a network.
  `layer_sizes` lists the input width, hidden layer widths, and output width.
  A single output neuron selects binary classification; two or more select
  multiclass classification.
- `fit(X, y, epochs=100, learning_rate=0.01, batch_size=32, shuffle=True)`
  trains the model and returns per-epoch `loss` and `accuracy` lists.
- `predict_proba(X)` returns positive-class probabilities with shape `(n, 1)`
  for binary models, or class probabilities with shape `(n, classes)` for
  multiclass models.
- `predict(X)` returns binary labels or multiclass class indices.
- `evaluate(X, y)` returns a dictionary containing `loss` and `accuracy`.

Inputs must be finite 2D feature arrays. Binary targets can be a 1D array (or a
single-column array) of 0/1 values. Multiclass targets can be class indices or
one-hot encoded rows.

## Development

Install the project, then run its tests with the Python standard library:

```bash
python -m pip install .
python -m unittest discover -s tests -v
```
