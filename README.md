# Neural Network

A small, educational multilayer perceptron (MLP) classifier implemented with
NumPy. The forward pass, backpropagation and optimizers are all written out in
the project, so you can read exactly how training works.

Features:

- Binary classification (sigmoid output) and multiclass classification
  (softmax output), trained with cross-entropy loss.
- Hidden activations: `relu`, `leaky_relu`, `tanh` and `sigmoid`, each with a
  matching weight initialization (He or Glorot).
- Optimizers: SGD (with optional momentum or Nesterov momentum), RMSProp and
  Adam.
- L2 weight decay, validation tracking, early stopping with best-weight
  restoration, and progress printing.
- Saving and loading trained models.
- Data helpers: `train_test_split` (optionally stratified), `StandardScaler`,
  `one_hot`, and the toy datasets `make_xor` and `make_spirals`.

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

A fuller multiclass workflow, with a train/validation/test split, feature
scaling, Adam, L2 regularization and early stopping:

```python
from neural_network import MLP, StandardScaler, make_spirals, train_test_split

X, y = make_spirals(n_per_class=150, n_classes=3, noise=0.15, seed=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=True, seed=0)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=True, seed=1)

scaler = StandardScaler().fit(X_train)  # fit on training data only
X_train, X_val, X_test = (scaler.transform(part) for part in (X_train, X_val, X_test))

model = MLP([2, 64, 64, 3], seed=0)
history = model.fit(
    X_train, y_train,
    epochs=1_000, learning_rate=0.01, optimizer="adam", l2=1e-4,
    validation_data=(X_val, y_val), patience=50, verbose=100,
)
print(model.evaluate(X_test, y_test))

model.save("spirals.npz")
restored = MLP.load("spirals.npz")
```

Run the complete examples with:

```bash
python examples/xor.py
```

```bash
python examples/spirals.py
```

## API

### `MLP(layer_sizes, hidden_activation="relu", seed=None)`

`layer_sizes` lists the input width, the hidden layer widths and the output
width. A single output neuron selects binary classification; two or more
select multiclass classification. `seed` makes weight initialization and
shuffling reproducible.

- `fit(X, y, epochs=100, learning_rate=0.01, batch_size=32, shuffle=True,
  optimizer="sgd", momentum=0.0, l2=0.0, validation_data=None, patience=None,
  min_delta=0.0, verbose=0)` trains the model and returns a history dictionary
  with per-epoch `loss` and `accuracy` lists, plus `val_loss` and
  `val_accuracy` when `validation_data=(X_val, y_val)` is given.
  - `optimizer` is `"sgd"`, `"rmsprop"`, `"adam"`, or an optimizer instance
    such as `Adam(learning_rate=0.001, beta1=0.9)`. Named optimizers use
    `learning_rate`; `momentum` applies to `"sgd"` only.
  - `l2` adds the penalty `0.5 * l2 * sum(W**2)` over the weights (not the
    biases). Reported losses are plain cross-entropy, without this penalty.
  - `patience` stops training once the monitored loss (`val_loss` if there is
    validation data, otherwise `loss`) has not improved by more than
    `min_delta` for that many epochs, then restores the best weights.
  - `verbose=N` prints metrics every `N` epochs.
- `predict_proba(X)` returns positive-class probabilities with shape `(n, 1)`
  for binary models, or class probabilities with shape `(n, classes)` for
  multiclass models.
- `predict(X)` returns binary labels or multiclass class indices.
- `evaluate(X, y)` returns a dictionary containing `loss` and `accuracy`;
  `score(X, y)` returns the accuracy alone.
- `loss_and_gradients(X, y, l2=0.0)` returns the loss and the backpropagated
  gradients for every weight matrix and bias, which is useful for studying
  backpropagation or checking it against finite differences.
- `save(path)` writes a `.npz` file; `MLP.load(path)` reads it back.
- Properties: `layer_sizes`, `hidden_activation`, `is_binary`, `n_features`,
  `n_classes`, `n_parameters`, and `weights` / `biases` (copies of the
  parameter arrays).

Inputs must be finite 2D numeric feature arrays. Binary targets can be a 1D
array (or a single-column array) of values between 0 and 1. Multiclass targets
can be class indices (integers, or whole-number floats) or one-hot encoded
rows.

### Optimizers

`SGD(learning_rate=0.01, momentum=0.0, nesterov=False)`,
`RMSProp(learning_rate=0.001, rho=0.9, epsilon=1e-8)` and
`Adam(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8)` update
parameter arrays in place through `step(params, grads)`. They keep
per-parameter state, so use one optimizer instance per model, or call
`reset()` before reusing it.

### Data utilities

- `train_test_split(X, y, test_size=0.25, shuffle=True, stratify=False,
  seed=None)` returns `X_train, X_test, y_train, y_test`. `test_size` is a
  fraction or a sample count.
- `StandardScaler()` with `fit`, `transform`, `fit_transform` and
  `inverse_transform`.
- `one_hot(labels, n_classes=None)` encodes integer labels.
- `make_xor(n_samples=200, noise=0.1, seed=None)` and
  `make_spirals(n_per_class=100, n_classes=3, noise=0.2, seed=None)` generate
  toy datasets.

## How it works

1. **Forward pass.** Each layer computes `z = a_prev @ W + b`. Hidden layers
   apply the activation; the final layer's `z` values are the logits.
2. **Loss.** Logits become probabilities with a sigmoid (binary) or softmax
   (multiclass). The cross-entropy loss is computed directly from the logits
   for numerical stability.
3. **Backward pass.** For both output types the gradient of the loss with
   respect to the logits simplifies to `probabilities - targets`. That error is
   sent back through each layer with the chain rule, multiplying by the
   activation's derivative at every hidden layer.
4. **Update.** The optimizer turns the gradients into parameter updates, one
   mini-batch at a time.

The tests check step 3 against numerical finite-difference gradients for every
activation and output type.

## Development

Install the project, then run its tests with the Python standard library:

```bash
python -m pip install .
```

```bash
python -m unittest discover -s tests -v
```
