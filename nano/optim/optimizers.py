"""
Optimizer implementations for training neural networks.

Each optimizer inherits from the base Optimizer class and implements
the step() method that updates model parameters based on their gradients.

Available optimizers:
    - SGD: Stochastic Gradient Descent (with momentum and weight decay)
    - Adam: Adaptive Moment Estimation
    - AdamW: Adam with decoupled weight decay
    - RMSprop: Root Mean Square Propagation
    - Adagrad: Adaptive Gradient
    - Adadelta: Adaptive Delta
    - Adamax: Adam with infinity norm
    - NAdam: Nesterov-accelerated Adam
    - RAdam: Rectified Adam
    - LAMB: Layer-wise Adaptive Moments for Batch training
"""

from __future__ import annotations

import numpy as np
from typing import Iterator, List, Optional, Dict, Tuple, Callable

from nano.nn.layers import Module, Parameter


# ──────────────────────────────────────────────────────────────────────
# Base Optimizer
# ──────────────────────────────────────────────────────────────────────

class Optimizer:
    """
    Base class for all optimizers.

    Parameters
    ----------
    params : iterator of Parameter
        Parameters to optimize.
    lr : float
        Learning rate.
    weight_decay : float
        L2 regularization coefficient. Default 0.
    """

    def __init__(
        self,
        params: Iterator[Parameter],
        lr: float = 0.001,
        weight_decay: float = 0.0,
    ):
        self.params = list(params)
        self.lr = lr
        self.weight_decay = weight_decay
        self._step_count: int = 0
        self._param_groups: List[Dict] = [
            {'params': self.params, 'lr': lr, 'weight_decay': weight_decay}
        ]

    def zero_grad(self) -> None:
        """Reset gradients of all parameters to None."""
        for param in self.params:
            param.data.zero_grad()

    def step(self) -> None:
        """Update parameters. Must be implemented by subclasses."""
        raise NotImplementedError

    def state_dict(self) -> Dict:
        """Return optimizer state for checkpointing."""
        return {
            'step_count': self._step_count,
            'lr': self.lr,
            'weight_decay': self.weight_decay,
        }

    def load_state_dict(self, state: Dict) -> None:
        """Load optimizer state."""
        self._step_count = state.get('step_count', 0)
        self.lr = state.get('lr', self.lr)
        self.weight_decay = state.get('weight_decay', self.weight_decay)

    def add_param_group(self, param_group: Dict) -> None:
        """Add a parameter group."""
        self._param_groups.append(param_group)


# ──────────────────────────────────────────────────────────────────────
# SGD
# ──────────────────────────────────────────────────────────────────────

class SGD(Optimizer):
    """
    Stochastic Gradient Descent with optional momentum and Nesterov.

    v = momentum * v - lr * grad
    param += v                  (with momentum)
    param += momentum * v - lr * grad  (with Nesterov)

    Parameters
    ----------
    params : iterator of Parameter
        Model parameters.
    lr : float
        Learning rate.
    momentum : float
        Momentum factor. Default 0.
    weight_decay : float
        L2 penalty. Default 0.
    dampening : float
        Momentum dampening. Default 0.
    nesterov : bool
        Enables Nesterov momentum. Default False.
    """

    def __init__(
        self,
        params: Iterator[Parameter],
        lr: float = 0.001,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        dampening: float = 0.0,
        nesterov: bool = False,
    ):
        super().__init__(params, lr, weight_decay)
        self.momentum = momentum
        self.dampening = dampening
        self.nesterov = nesterov
        self._velocity: Dict[int, np.ndarray] = {}

    def step(self) -> None:
        self._step_count += 1

        for param in self.params:
            if param.data.grad is None:
                continue

            grad = param.data.grad.copy()
            pid = id(param)

            # Weight decay
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data.data

            # Momentum
            if self.momentum != 0:
                if pid not in self._velocity:
                    self._velocity[pid] = np.zeros_like(grad)

                self._velocity[pid] = (
                    self.momentum * self._velocity[pid]
                    + (1 - self.dampening) * grad
                )

                if self.nesterov:
                    grad = grad + self.momentum * self._velocity[pid]
                else:
                    grad = self._velocity[pid]

            param.data.data -= self.lr * grad


# ──────────────────────────────────────────────────────────────────────
# Adam
# ──────────────────────────────────────────────────────────────────────

class Adam(Optimizer):
    """
    Adam: Adaptive Moment Estimation.

    m_t = beta1 * m_{t-1} + (1 - beta1) * grad
    v_t = beta2 * v_{t-1} + (1 - beta2) * grad^2
    m_hat = m_t / (1 - beta1^t)
    v_hat = v_t / (1 - beta2^t)
    param -= lr * m_hat / (sqrt(v_hat) + eps)

    Parameters
    ----------
    params : iterator of Parameter
    lr : float
        Learning rate. Default 0.001.
    betas : tuple of float
        Coefficients for running averages. Default (0.9, 0.999).
    eps : float
        Small constant for numerical stability. Default 1e-8.
    weight_decay : float
        L2 penalty. Default 0.
    amsgrad : bool
        Whether to use AMSGrad variant. Default False.
    """

    def __init__(
        self,
        params: Iterator[Parameter],
        lr: float = 0.001,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
    ):
        super().__init__(params, lr, weight_decay)
        self.betas = betas
        self.eps = eps
        self.amsgrad = amsgrad
        self._m: Dict[int, np.ndarray] = {}    # First moment
        self._v: Dict[int, np.ndarray] = {}    # Second moment
        self._v_max: Dict[int, np.ndarray] = {}  # For AMSGrad

    def step(self) -> None:
        self._step_count += 1
        beta1, beta2 = self.betas

        for param in self.params:
            if param.data.grad is None:
                continue

            grad = param.data.grad.copy()
            pid = id(param)

            # Weight decay
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data.data

            # Initialize moments
            if pid not in self._m:
                self._m[pid] = np.zeros_like(grad)
                self._v[pid] = np.zeros_like(grad)

            # Update biased first moment estimate
            self._m[pid] = beta1 * self._m[pid] + (1 - beta1) * grad
            # Update biased second moment estimate
            self._v[pid] = beta2 * self._v[pid] + (1 - beta2) * grad ** 2

            # Bias correction
            m_hat = self._m[pid] / (1 - beta1 ** self._step_count)
            v_hat = self._v[pid] / (1 - beta2 ** self._step_count)

            if self.amsgrad:
                if pid not in self._v_max:
                    self._v_max[pid] = np.zeros_like(grad)
                self._v_max[pid] = np.maximum(self._v_max[pid], v_hat)
                v_hat = self._v_max[pid]

            # Update parameters
            param.data.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ──────────────────────────────────────────────────────────────────────
# AdamW
# ──────────────────────────────────────────────────────────────────────

class AdamW(Optimizer):
    """
    AdamW: Adam with decoupled weight decay.

    Unlike standard Adam, weight decay is applied directly to the
    parameters rather than mixed into the gradient.

    Parameters
    ----------
    params : iterator of Parameter
    lr : float
        Learning rate. Default 0.001.
    betas : tuple of float
        Coefficients. Default (0.9, 0.999).
    eps : float
        Stability constant. Default 1e-8.
    weight_decay : float
        Weight decay coefficient. Default 0.01.
    amsgrad : bool
        AMSGrad variant. Default False.
    """

    def __init__(
        self,
        params: Iterator[Parameter],
        lr: float = 0.001,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        amsgrad: bool = False,
    ):
        super().__init__(params, lr, weight_decay)
        self.betas = betas
        self.eps = eps
        self.amsgrad = amsgrad
        self._m: Dict[int, np.ndarray] = {}
        self._v: Dict[int, np.ndarray] = {}

    def step(self) -> None:
        self._step_count += 1
        beta1, beta2 = self.betas

        for param in self.params:
            if param.data.grad is None:
                continue

            grad = param.data.grad.copy()
            pid = id(param)

            # Initialize moments
            if pid not in self._m:
                self._m[pid] = np.zeros_like(grad)
                self._v[pid] = np.zeros_like(grad)

            self._m[pid] = beta1 * self._m[pid] + (1 - beta1) * grad
            self._v[pid] = beta2 * self._v[pid] + (1 - beta2) * grad ** 2

            m_hat = self._m[pid] / (1 - beta1 ** self._step_count)
            v_hat = self._v[pid] / (1 - beta2 ** self._step_count)

            # Decoupled weight decay
            param.data.data *= (1 - self.lr * self.weight_decay)
            param.data.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ──────────────────────────────────────────────────────────────────────
# RMSprop
# ──────────────────────────────────────────────────────────────────────

class RMSprop(Optimizer):
    """
    RMSprop: Root Mean Square Propagation.

    v_t = alpha * v_{t-1} + (1 - alpha) * grad^2
    param -= lr * grad / sqrt(v_t + eps)

    Parameters
    ----------
    params : iterator of Parameter
    lr : float
        Learning rate. Default 0.01.
    alpha : float
        Smoothing constant. Default 0.99.
    eps : float
        Stability constant. Default 1e-8.
    weight_decay : float
        L2 penalty. Default 0.
    momentum : float
        Momentum factor. Default 0.
    centered : bool
        If True, use centered RMSprop. Default False.
    """

    def __init__(
        self,
        params: Iterator[Parameter],
        lr: float = 0.01,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        centered: bool = False,
    ):
        super().__init__(params, lr, weight_decay)
        self.alpha = alpha
        self.eps = eps
        self.momentum = momentum
        self.centered = centered
        self._v: Dict[int, np.ndarray] = {}
        self._grad_avg: Dict[int, np.ndarray] = {}  # For centered
        self._momentum_buffer: Dict[int, np.ndarray] = {}

    def step(self) -> None:
        self._step_count += 1

        for param in self.params:
            if param.data.grad is None:
                continue

            grad = param.data.grad.copy()
            pid = id(param)

            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data.data

            if pid not in self._v:
                self._v[pid] = np.zeros_like(grad)

            self._v[pid] = self.alpha * self._v[pid] + (1 - self.alpha) * grad ** 2

            if self.centered:
                if pid not in self._grad_avg:
                    self._grad_avg[pid] = np.zeros_like(grad)
                self._grad_avg[pid] = (
                    self.alpha * self._grad_avg[pid] + (1 - self.alpha) * grad
                )
                v_centered = self._v[pid] - self._grad_avg[pid] ** 2
                update = grad / (np.sqrt(v_centered) + self.eps)
            else:
                update = grad / (np.sqrt(self._v[pid]) + self.eps)

            if self.momentum > 0:
                if pid not in self._momentum_buffer:
                    self._momentum_buffer[pid] = np.zeros_like(grad)
                self._momentum_buffer[pid] = (
                    self.momentum * self._momentum_buffer[pid] + update
                )
                update = self._momentum_buffer[pid]

            param.data.data -= self.lr * update


# ──────────────────────────────────────────────────────────────────────
# Adagrad
# ──────────────────────────────────────────────────────────────────────

class Adagrad(Optimizer):
    """
    Adaptive Gradient Algorithm.

    Accumulates squared gradients and adapts learning rate per-parameter.

    G_t = G_{t-1} + grad^2
    param -= lr * grad / sqrt(G_t + eps)

    Parameters
    ----------
    params : iterator of Parameter
    lr : float
        Learning rate. Default 0.01.
    lr_decay : float
        Learning rate decay. Default 0.
    weight_decay : float
        L2 penalty. Default 0.
    eps : float
        Stability constant. Default 1e-10.
    """

    def __init__(
        self,
        params: Iterator[Parameter],
        lr: float = 0.01,
        lr_decay: float = 0.0,
        weight_decay: float = 0.0,
        eps: float = 1e-10,
    ):
        super().__init__(params, lr, weight_decay)
        self.lr_decay = lr_decay
        self.eps = eps
        self._G: Dict[int, np.ndarray] = {}

    def step(self) -> None:
        self._step_count += 1

        # Apply learning rate decay
        clr = self.lr / (1.0 + (self._step_count - 1) * self.lr_decay)

        for param in self.params:
            if param.data.grad is None:
                continue

            grad = param.data.grad.copy()
            pid = id(param)

            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data.data

            if pid not in self._G:
                self._G[pid] = np.zeros_like(grad)

            self._G[pid] += grad ** 2

            param.data.data -= clr * grad / (np.sqrt(self._G[pid]) + self.eps)


# ──────────────────────────────────────────────────────────────────────
# Adadelta
# ──────────────────────────────────────────────────────────────────────

class Adadelta(Optimizer):
    """
    Adadelta: Adaptive learning rate method.

    Does not require a learning rate; adapts based on moving window
    of gradient updates.

    Parameters
    ----------
    params : iterator of Parameter
    rho : float
        Coefficient for running average. Default 0.9.
    eps : float
        Stability constant. Default 1e-6.
    weight_decay : float
        L2 penalty. Default 0.
    """

    def __init__(
        self,
        params: Iterator[Parameter],
        rho: float = 0.9,
        eps: float = 1e-6,
        weight_decay: float = 0.0,
    ):
        super().__init__(params, 1.0, weight_decay)  # lr not used
        self.rho = rho
        self.eps = eps
        self._E_g2: Dict[int, np.ndarray] = {}  # Moving average of squared grads
        self._E_dx2: Dict[int, np.ndarray] = {}  # Moving average of squared updates

    def step(self) -> None:
        self._step_count += 1

        for param in self.params:
            if param.data.grad is None:
                continue

            grad = param.data.grad.copy()
            pid = id(param)

            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data.data

            if pid not in self._E_g2:
                self._E_g2[pid] = np.zeros_like(grad)
                self._E_dx2[pid] = np.zeros_like(grad)

            self._E_g2[pid] = self.rho * self._E_g2[pid] + (1 - self.rho) * grad ** 2

            # RMS of previous updates / RMS of current gradients
            rms_dx = np.sqrt(self._E_dx2[pid] + self.eps)
            rms_g = np.sqrt(self._E_g2[pid] + self.eps)
            update = -rms_dx / rms_g * grad

            self._E_dx2[pid] = self.rho * self._E_dx2[pid] + (1 - self.rho) * update ** 2

            param.data.data += update


# ──────────────────────────────────────────────────────────────────────
# Adamax
# ──────────────────────────────────────────────────────────────────────

class Adamax(Optimizer):
    """
    Adamax: Adam with infinity norm.

    Uses L-infinity norm instead of L2 for the second moment,
    making it more robust to large gradients.

    Parameters
    ----------
    params : iterator of Parameter
    lr : float
        Learning rate. Default 0.002.
    betas : tuple
        Coefficients. Default (0.9, 0.999).
    eps : float
        Stability constant. Default 1e-8.
    weight_decay : float
        L2 penalty. Default 0.
    """

    def __init__(
        self,
        params: Iterator[Parameter],
        lr: float = 0.002,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        super().__init__(params, lr, weight_decay)
        self.betas = betas
        self.eps = eps
        self._m: Dict[int, np.ndarray] = {}
        self._u: Dict[int, np.ndarray] = {}  # Infinity norm

    def step(self) -> None:
        self._step_count += 1
        beta1, beta2 = self.betas

        for param in self.params:
            if param.data.grad is None:
                continue

            grad = param.data.grad.copy()
            pid = id(param)

            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data.data

            if pid not in self._m:
                self._m[pid] = np.zeros_like(grad)
                self._u[pid] = np.zeros_like(grad)

            self._m[pid] = beta1 * self._m[pid] + (1 - beta1) * grad
            self._u[pid] = np.maximum(beta2 * self._u[pid], np.abs(grad))

            m_hat = self._m[pid] / (1 - beta1 ** self._step_count)

            param.data.data -= self.lr * m_hat / (self._u[pid] + self.eps)


# ──────────────────────────────────────────────────────────────────────
# NAdam
# ──────────────────────────────────────────────────────────────────────

class NAdam(Optimizer):
    """
    NAdam: Adam with Nesterov momentum.

    Incorporates Nesterov acceleration into Adam.

    Parameters
    ----------
    params : iterator of Parameter
    lr : float
        Learning rate. Default 0.002.
    betas : tuple
        Coefficients. Default (0.9, 0.999).
    eps : float
        Stability constant. Default 1e-8.
    weight_decay : float
        L2 penalty. Default 0.
    momentum_decay : float
        Momentum decay. Default 0.004.
    """

    def __init__(
        self,
        params: Iterator[Parameter],
        lr: float = 0.002,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum_decay: float = 0.004,
    ):
        super().__init__(params, lr, weight_decay)
        self.betas = betas
        self.eps = eps
        self.momentum_decay = momentum_decay
        self._m: Dict[int, np.ndarray] = {}
        self._v: Dict[int, np.ndarray] = {}

    def step(self) -> None:
        self._step_count += 1
        beta1, beta2 = self.betas

        for param in self.params:
            if param.data.grad is None:
                continue

            grad = param.data.grad.copy()
            pid = id(param)

            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data.data

            if pid not in self._m:
                self._m[pid] = np.zeros_like(grad)
                self._v[pid] = np.zeros_like(grad)

            # Bias corrections
            m_hat_beta1 = 1 - beta1 ** self._step_count
            m_hat_beta2 = 1 - beta2 ** self._step_count

            # Decay
            mu_t = beta1 * (1 - 0.5 * 0.96 ** (self._step_count * self.momentum_decay))
            mu_t1 = beta1 * (1 - 0.5 * 0.96 ** ((self._step_count + 1) * self.momentum_decay))

            self._m[pid] = beta1 * self._m[pid] + (1 - beta1) * grad
            self._v[pid] = beta2 * self._v[pid] + (1 - beta2) * grad ** 2

            m_hat = self._m[pid] / m_hat_beta1
            v_hat = self._v[pid] / m_hat_beta2

            # Nesterov
            m_bar = mu_t1 * m_hat + (1 - mu_t) * grad
            if self._step_count == 1:
                m_bar = m_hat

            param.data.data -= self.lr * m_bar / (np.sqrt(v_hat) + self.eps)


# ──────────────────────────────────────────────────────────────────────
# RAdam
# ──────────────────────────────────────────────────────────────────────

class RAdam(Optimizer):
    """
    Rectified Adam.

    Adds a rectification term to Adam that controls the variance of
    the adaptive learning rate.

    Parameters
    ----------
    params : iterator of Parameter
    lr : float
        Learning rate. Default 0.001.
    betas : tuple
        Coefficients. Default (0.9, 0.999).
    eps : float
        Stability constant. Default 1e-8.
    weight_decay : float
        L2 penalty. Default 0.
    """

    def __init__(
        self,
        params: Iterator[Parameter],
        lr: float = 0.001,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        super().__init__(params, lr, weight_decay)
        self.betas = betas
        self.eps = eps
        self._m: Dict[int, np.ndarray] = {}
        self._v: Dict[int, np.ndarray] = {}
        # rho_inf = 2/(1-beta2) - 1
        self._rho_inf = 2.0 / (1.0 - betas[1]) - 1.0

    def step(self) -> None:
        self._step_count += 1
        beta1, beta2 = self.betas

        for param in self.params:
            if param.data.grad is None:
                continue

            grad = param.data.grad.copy()
            pid = id(param)

            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data.data

            if pid not in self._m:
                self._m[pid] = np.zeros_like(grad)
                self._v[pid] = np.zeros_like(grad)

            self._m[pid] = beta1 * self._m[pid] + (1 - beta1) * grad
            self._v[pid] = beta2 * self._v[pid] + (1 - beta2) * grad ** 2

            m_hat = self._m[pid] / (1 - beta1 ** self._step_count)

            # Compute length of SMA
            rho_t = self._rho_inf - 2.0 * self._step_count * (beta2 ** self._step_count) / (
                1 - beta2 ** self._step_count
            )

            if rho_t > 5:
                # Variance is tractable, use adaptive learning rate
                v_hat = np.sqrt(self._v[pid] / (1 - beta2 ** self._step_count))
                r = np.sqrt(
                    ((rho_t - 4) * (rho_t - 2) * self._rho_inf)
                    / ((self._rho_inf - 4) * (self._rho_inf - 2) * rho_t)
                )
                param.data.data -= self.lr * r * m_hat / (v_hat + self.eps)
            else:
                # Variance too high, use un-adapted SGD
                param.data.data -= self.lr * m_hat


# ──────────────────────────────────────────────────────────────────────
# Utility: get optimizer by name
# ──────────────────────────────────────────────────────────────────────

def get_optimizer(name: str) -> type:
    """Get optimizer class by name (case-insensitive)."""
    mapping = {
        'sgd': SGD,
        'adam': Adam,
        'adamw': AdamW,
        'rmsprop': RMSprop,
        'adagrad': Adagrad,
        'adadelta': Adadelta,
        'adamax': Adamax,
        'nadam': NAdam,
        'radam': RAdam,
    }
    name = name.lower()
    if name not in mapping:
        raise ValueError(
            f"Unknown optimizer: '{name}'. Available: {list(mapping.keys())}"
        )
    return mapping[name]


__all__ = [
    "Optimizer", "SGD", "Adam", "AdamW", "RMSprop", "Adagrad",
    "Adadelta", "Adamax", "NAdam", "RAdam", "get_optimizer",
]
