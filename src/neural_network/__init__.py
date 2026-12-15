"""Educational neural network tools implemented with NumPy."""

from .data import StandardScaler, make_spirals, make_xor, one_hot, train_test_split
from .model import MLP
from .optimizers import SGD, Adam, Optimizer, RMSProp

__version__ = "0.2.0"

__all__ = [
    "MLP",
    "SGD",
    "Adam",
    "Optimizer",
    "RMSProp",
    "StandardScaler",
    "make_spirals",
    "make_xor",
    "one_hot",
    "train_test_split",
]
