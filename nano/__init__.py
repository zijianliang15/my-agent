"""
Nano: A minimal deep learning framework built from scratch using only NumPy.

This framework provides automatic differentiation, neural network layers,
optimizers, loss functions, and data loading utilities - all implemented
with pure NumPy for educational purposes.

Usage:
    import nano
    from nano import Tensor
    from nano.nn import Linear, Sequential, ReLU

    model = Sequential(
        Linear(784, 256),
        ReLU(),
        Linear(256, 10),
    )
"""

from nano.tensor import Tensor
from nano import nn
from nano import optim
from nano import data
from nano import utils

__version__ = "0.1.0"
__all__ = ["Tensor", "nn", "optim", "data", "utils"]
