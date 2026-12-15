"""Gradient-based optimizers that update parameter arrays in place.

Every optimizer exposes ``step(params, grads)``, where ``params`` and
``grads`` are equal-length lists of NumPy arrays. Per-parameter state (such as
momentum buffers) is created on the first step, so an optimizer instance
should be used with one model at a time.
"""

from numbers import Real

import numpy as np


def _check_number(name, value, low=0.0, high=None, allow_low=False):
    if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < low or (value == low and not allow_low):
        raise ValueError(f"{name} must be {'at least' if allow_low else 'greater than'} {low}")
    if high is not None and value >= high:
        raise ValueError(f"{name} must be less than {high}")
    return float(value)


class Optimizer:
    """Base class: subclasses implement :meth:`_update` for one parameter."""

    def __init__(self, learning_rate):
        self.learning_rate = _check_number("learning_rate", learning_rate)
        self._state = None
        self.iterations = 0

    def step(self, params, grads):
        """Apply one update to every array in ``params``."""
        if len(params) != len(grads):
            raise ValueError("params and grads must have the same length")
        if self._state is None:
            self._state = [self._init_state(param) for param in params]
        self.iterations += 1
        for param, grad, state in zip(params, grads, self._state):
            self._update(param, grad, state)

    def reset(self):
        """Forget accumulated state, for example before training a new model."""
        self._state = None
        self.iterations = 0

    def _init_state(self, param):
        return {}

    def _update(self, param, grad, state):
        raise NotImplementedError

    def __repr__(self):
        settings = ", ".join(
            f"{key}={value!r}"
            for key, value in vars(self).items()
            if not key.startswith("_") and key != "iterations"
        )
        return f"{type(self).__name__}({settings})"


class SGD(Optimizer):
    """Stochastic gradient descent with optional (Nesterov) momentum."""

    def __init__(self, learning_rate=0.01, momentum=0.0, nesterov=False):
        super().__init__(learning_rate)
        self.momentum = _check_number("momentum", momentum, high=1.0, allow_low=True)
        if nesterov and self.momentum == 0.0:
            raise ValueError("nesterov requires a positive momentum")
        self.nesterov = bool(nesterov)

    def _init_state(self, param):
        return {"velocity": np.zeros_like(param)}

    def _update(self, param, grad, state):
        if self.momentum == 0.0:
            param -= self.learning_rate * grad
            return
        velocity = state["velocity"]
        velocity *= self.momentum
        velocity -= self.learning_rate * grad
        if self.nesterov:
            param += self.momentum * velocity - self.learning_rate * grad
        else:
            param += velocity


class RMSProp(Optimizer):
    """Divide each step by a running average of recent gradient magnitudes."""

    def __init__(self, learning_rate=0.001, rho=0.9, epsilon=1e-8):
        super().__init__(learning_rate)
        self.rho = _check_number("rho", rho, high=1.0)
        self.epsilon = _check_number("epsilon", epsilon)

    def _init_state(self, param):
        return {"square_avg": np.zeros_like(param)}

    def _update(self, param, grad, state):
        square_avg = state["square_avg"]
        square_avg *= self.rho
        square_avg += (1.0 - self.rho) * grad**2
        param -= self.learning_rate * grad / (np.sqrt(square_avg) + self.epsilon)


class Adam(Optimizer):
    """Adam: momentum plus per-parameter step sizes, with bias correction."""

    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        super().__init__(learning_rate)
        self.beta1 = _check_number("beta1", beta1, high=1.0, allow_low=True)
        self.beta2 = _check_number("beta2", beta2, high=1.0, allow_low=True)
        self.epsilon = _check_number("epsilon", epsilon)

    def _init_state(self, param):
        return {"m": np.zeros_like(param), "v": np.zeros_like(param)}

    def _update(self, param, grad, state):
        m, v = state["m"], state["v"]
        m *= self.beta1
        m += (1.0 - self.beta1) * grad
        v *= self.beta2
        v += (1.0 - self.beta2) * grad**2
        m_hat = m / (1.0 - self.beta1**self.iterations)
        v_hat = v / (1.0 - self.beta2**self.iterations)
        param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)


OPTIMIZERS = {"sgd": SGD, "rmsprop": RMSProp, "adam": Adam}


def make_optimizer(optimizer, learning_rate=0.01, momentum=0.0):
    """Build an optimizer from a name, or return a given optimizer instance."""
    if isinstance(optimizer, Optimizer):
        return optimizer
    if not isinstance(optimizer, str) or optimizer.lower() not in OPTIMIZERS:
        choices = ", ".join(repr(key) for key in OPTIMIZERS)
        raise ValueError(f"optimizer must be an Optimizer or one of {choices}")
    name = optimizer.lower()
    if name == "sgd":
        return SGD(learning_rate=learning_rate, momentum=momentum)
    if momentum:
        raise ValueError("momentum only applies to the 'sgd' optimizer")
    return OPTIMIZERS[name](learning_rate=learning_rate)
