"""
Activation functions for neural networks in the Nano framework.

All activation functions are implemented as Module subclasses so they
can be used in Sequential containers. Each applies a non-linear
transformation element-wise to the input tensor.

Available activations:
    - ReLU
    - LeakyReLU
    - PReLU (parametric ReLU)
    - Sigmoid
    - Tanh
    - Softmax
    - LogSoftmax
    - GELU
    - Swish / SiLU
    - ELU
    - SELU
    - Softplus
    - Softsign
    - Hardtanh
    - Hardswish
    - Mish
"""

from __future__ import annotations

import numpy as np
from typing import Optional

from nano.nn.layers import Module
from nano.tensor import Tensor


class ReLU(Module):
    """
    Rectified Linear Unit: f(x) = max(0, x)

    Shape:
        - Input: (*)
        - Output: (*), same shape as input
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class LeakyReLU(Module):
    """
    Leaky ReLU: f(x) = x if x > 0 else negative_slope * x

    Parameters
    ----------
    negative_slope : float
        Slope for negative values. Default 0.01.
    """

    def __init__(self, negative_slope: float = 0.01):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x: Tensor) -> Tensor:
        return x.leaky_relu(self.negative_slope)


class PReLU(Module):
    """
    Parametric ReLU: f(x) = x if x > 0 else alpha * x

    alpha is a learnable parameter.

    Parameters
    ----------
    num_parameters : int
        Number of alpha parameters. Default 1 (shared across all channels).
    init : float
        Initial value for alpha. Default 0.25.
    """

    def __init__(self, num_parameters: int = 1, init: float = 0.25):
        super().__init__()
        from nano.nn.layers import Parameter
        self.weight = Parameter(
            np.full(num_parameters, init, dtype=np.float32)
        )

    def forward(self, x: Tensor) -> Tensor:
        alpha = self.weight.data
        return Tensor(
            np.where(x.data > 0, x.data, x.data * alpha.data),
            requires_grad=x.requires_grad,
        )


class Sigmoid(Module):
    """
    Sigmoid: f(x) = 1 / (1 + exp(-x))

    Shape:
        - Input: (*)
        - Output: (*), same shape, with values in (0, 1)
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()


class Tanh(Module):
    """
    Hyperbolic tangent: f(x) = tanh(x)

    Shape:
        - Input: (*)
        - Output: (*), same shape, with values in (-1, 1)
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()


class Softmax(Module):
    """
    Softmax: f(x_i) = exp(x_i) / sum(exp(x_j))

    Applied along the specified dimension.

    Parameters
    ----------
    dim : int
        Dimension along which to apply softmax. Default -1.
    """

    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        return x.softmax(self.dim)


class LogSoftmax(Module):
    """
    Log-Softmax: log(softmax(x))

    Numerically more stable than log(softmax(x)) for NLL loss.

    Parameters
    ----------
    dim : int
        Dimension along which to apply. Default -1.
    """

    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        return x.log_softmax(self.dim)


class GELU(Module):
    """
    Gaussian Error Linear Unit.

    f(x) = x * Phi(x) where Phi is the CDF of standard normal.
    Approximation: f(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        return x.gelu()


class SiLU(Module):
    """
    Sigmoid Linear Unit (also known as Swish).

    f(x) = x * sigmoid(x)
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        return x.swish()


class Swish(SiLU):
    """Alias for SiLU."""
    pass


class ELU(Module):
    """
    Exponential Linear Unit.

    f(x) = x if x > 0 else alpha * (exp(x) - 1)

    Parameters
    ----------
    alpha : float
        Scale for negative values. Default 1.0.
    """

    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: Tensor) -> Tensor:
        return x.elu(self.alpha)


class SELU(Module):
    """
    Scaled Exponential Linear Unit.

    f(x) = scale * (x if x > 0 else alpha * (exp(x) - 1))
    With alpha = 1.67326, scale = 1.0507 (self-normalizing property).
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        return x.selu()


class Softplus(Module):
    """
    Softplus: f(x) = log(1 + exp(x))

    Smooth approximation of ReLU.

    Parameters
    ----------
    beta : float
        Controls smoothness. Default 1.0.
    threshold : float
        Above this value, uses linear approximation. Default 20.0.
    """

    def __init__(self, beta: float = 1.0, threshold: float = 20.0):
        super().__init__()
        self.beta = beta
        self.threshold = threshold

    def forward(self, x: Tensor) -> Tensor:
        data = x.data
        # Stable computation
        result = np.where(
            data * self.beta > self.threshold,
            data,
            np.log(1.0 + np.exp(data * self.beta)) / self.beta,
        )
        return Tensor(result, requires_grad=x.requires_grad)


class Softsign(Module):
    """
    Softsign: f(x) = x / (1 + |x|)

    Similar to tanh but converges polynomially instead of exponentially.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        result = x.data / (1.0 + np.abs(x.data))
        return Tensor(result, requires_grad=x.requires_grad)


class Hardtanh(Module):
    """
    HardTanh: clips values to [min_val, max_val].

    Parameters
    ----------
    min_val : float
        Minimum value. Default -1.0.
    max_val : float
        Maximum value. Default 1.0.
    """

    def __init__(self, min_val: float = -1.0, max_val: float = 1.0):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: Tensor) -> Tensor:
        return x.clip(self.min_val, self.max_val)


class Hardswish(Module):
    """
    Hardswish: f(x) = x * relu6(x + 3) / 6

    Efficient approximation of swish for mobile/embedded.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        data = x.data
        relu6 = np.clip(data + 3.0, 0.0, 6.0)
        result = data * relu6 / 6.0
        return Tensor(result, requires_grad=x.requires_grad)


class Mish(Module):
    """
    Mish: f(x) = x * tanh(softplus(x))

    A smooth, non-monotonic activation that often outperforms ReLU and Swish.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        data = x.data
        softplus = np.log(1.0 + np.exp(data))
        result = data * np.tanh(softplus)
        return Tensor(result, requires_grad=x.requires_grad)


class Tanhshrink(Module):
    """Tanhshrink: f(x) = x - tanh(x)"""

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        result = x.data - np.tanh(x.data)
        return Tensor(result, requires_grad=x.requires_grad)


class Softshrink(Module):
    """
    Softshrink: f(x) = x - lambda if x > lambda,
                          x + lambda if x < -lambda,
                          0 otherwise

    Parameters
    ----------
    lambd : float
        Threshold value. Default 0.5.
    """

    def __init__(self, lambd: float = 0.5):
        super().__init__()
        self.lambd = lambd

    def forward(self, x: Tensor) -> Tensor:
        data = x.data
        result = np.where(
            data > self.lambd,
            data - self.lambd,
            np.where(data < -self.lambd, data + self.lambd, 0.0),
        )
        return Tensor(result, requires_grad=x.requires_grad)


class Hardshrink(Module):
    """
    Hardshrink: f(x) = x if |x| > lambda, 0 otherwise

    Parameters
    ----------
    lambd : float
        Threshold value. Default 0.5.
    """

    def __init__(self, lambd: float = 0.5):
        super().__init__()
        self.lambd = lambd

    def forward(self, x: Tensor) -> Tensor:
        data = x.data
        result = np.where(np.abs(data) > self.lambd, data, 0.0)
        return Tensor(result, requires_grad=x.requires_grad)


__all__ = [
    "ReLU", "LeakyReLU", "PReLU", "Sigmoid", "Tanh",
    "Softmax", "LogSoftmax", "GELU", "SiLU", "Swish",
    "ELU", "SELU", "Softplus", "Softsign", "Hardtanh",
    "Hardswish", "Mish", "Tanhshrink", "Softshrink", "Hardshrink",
]
