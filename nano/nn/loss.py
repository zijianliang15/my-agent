"""
Loss functions for training neural networks.

Each loss function is a Module subclass that computes a scalar loss
given predictions and targets. Losses are the final step in the
computational graph; calling .backward() on them triggers gradient
computation for the entire network.

Available losses:
    - MSELoss: Mean Squared Error (L2 loss)
    - L1Loss: Mean Absolute Error (L1 loss)
    - CrossEntropyLoss: combines LogSoftmax + NLLLoss
    - NLLLoss: Negative Log Likelihood loss
    - BCELoss: Binary Cross Entropy
    - BCEWithLogitsLoss: BCE with built-in sigmoid
    - SmoothL1Loss: Huber-like loss, robust to outliers
    - KLDivLoss: Kullback-Leibler divergence
    - CosineEmbeddingLoss: cosine similarity based
    - HingeEmbeddingLoss: for metric learning
"""

from __future__ import annotations

import numpy as np
from typing import Optional

from nano.nn.layers import Module
from nano.tensor import Tensor, _array_to_tensor


# ──────────────────────────────────────────────────────────────────────
# Base class
# ──────────────────────────────────────────────────────────────────────

class _Loss(Module):
    """Base class for all loss functions."""

    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        if reduction not in ('mean', 'sum', 'none'):
            raise ValueError(
                f"reduction must be 'mean', 'sum', or 'none', got '{reduction}'"
            )
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        raise NotImplementedError


# ──────────────────────────────────────────────────────────────────────
# MSELoss
# ──────────────────────────────────────────────────────────────────────

class MSELoss(_Loss):
    """
    Mean Squared Error: loss(x, y) = mean((x - y)^2)

    Parameters
    ----------
    reduction : str
        'mean', 'sum', or 'none'. Default 'mean'.
    """

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        diff = input - target
        squared = diff * diff
        if self.reduction == 'none':
            return squared
        elif self.reduction == 'sum':
            return squared.sum()
        else:  # mean
            return squared.mean()


# ──────────────────────────────────────────────────────────────────────
# L1Loss
# ──────────────────────────────────────────────────────────────────────

class L1Loss(_Loss):
    """
    Mean Absolute Error: loss(x, y) = mean(|x - y|)

    Parameters
    ----------
    reduction : str
        'mean', 'sum', or 'none'. Default 'mean'.
    """

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        diff = input - target
        abs_diff = diff.abs()
        if self.reduction == 'none':
            return abs_diff
        elif self.reduction == 'sum':
            return abs_diff.sum()
        else:
            return abs_diff.mean()


# ──────────────────────────────────────────────────────────────────────
# CrossEntropyLoss
# ──────────────────────────────────────────────────────────────────────

class CrossEntropyLoss(_Loss):
    """
    Cross Entropy Loss combining LogSoftmax and NLLLoss.

    loss(x, class) = -log(exp(x[class]) / sum_j exp(x[j]))
                   = -x[class] + log(sum_j exp(x[j]))

    Parameters
    ----------
    weight : Tensor, optional
        Manual rescaling weight for each class.
    ignore_index : int, optional
        Target value to ignore. Default -100.
    reduction : str
        'mean', 'sum', or 'none'. Default 'mean'.
    label_smoothing : float
        Label smoothing factor in [0, 1]. Default 0.0.
    """

    def __init__(
        self,
        weight: Optional[Tensor] = None,
        ignore_index: int = -100,
        reduction: str = 'mean',
        label_smoothing: float = 0.0,
    ):
        super().__init__(reduction)
        self.weight = weight
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """
        Parameters
        ----------
        input : Tensor of shape (N, C) — raw logits
        target : Tensor of shape (N,) — class indices (int64)

        Returns
        -------
        Scalar loss (or per-sample if reduction='none')
        """
        N, C = input.data.shape

        # Numerical stability: subtract max per row
        logits_max = input.data.max(axis=1, keepdims=True)
        logits_shifted = input.data - logits_max

        # Log softmax: logits - log(sum(exp(logits)))
        log_sum_exp = np.log(np.exp(logits_shifted).sum(axis=1, keepdims=True))
        log_probs = logits_shifted - log_sum_exp  # (N, C)

        # Gather the log probability of the correct class
        target_idx = target.data.astype(np.int64).reshape(-1)
        nll = -log_probs[np.arange(N), target_idx]

        # Handle ignore_index
        if self.ignore_index is not None:
            mask = target_idx != self.ignore_index
            nll = nll * mask.astype(np.float32)
            if self.reduction == 'mean':
                valid_count = mask.sum()
                if valid_count > 0:
                    nll = nll.sum() / valid_count
                else:
                    nll = np.array(0.0, dtype=np.float32)
            elif self.reduction == 'sum':
                nll = nll.sum()

        # Label smoothing
        if self.label_smoothing > 0:
            smooth_loss = -log_probs.mean(axis=1)
            nll = (1 - self.label_smoothing) * nll + self.label_smoothing * smooth_loss

        if self.reduction == 'mean':
            nll = nll if isinstance(nll, float) or nll.ndim == 0 else nll.mean()
        elif self.reduction == 'sum':
            nll = nll if isinstance(nll, float) or nll.ndim == 0 else nll.sum()

        # Apply class weights
        if self.weight is not None:
            weight_data = self.weight.data
            class_weights = weight_data[target_idx]
            nll = nll * class_weights

        result = Tensor(nll, requires_grad=input.requires_grad)
        _array_to_tensor[id(result.data)] = result
        return result


# ──────────────────────────────────────────────────────────────────────
# NLLLoss
# ──────────────────────────────────────────────────────────────────────

class NLLLoss(_Loss):
    """
    Negative Log Likelihood Loss.

    Expects log-probabilities as input. Often used with LogSoftmax.

    Parameters
    ----------
    weight : Tensor, optional
        Class weights.
    ignore_index : int, optional
        Target value to ignore.
    reduction : str
        'mean', 'sum', or 'none'. Default 'mean'.
    """

    def __init__(
        self,
        weight: Optional[Tensor] = None,
        ignore_index: int = -100,
        reduction: str = 'mean',
    ):
        super().__init__(reduction)
        self.weight = weight
        self.ignore_index = ignore_index

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        N = input.data.shape[0]
        target_idx = target.data.astype(np.int64).reshape(-1)
        loss = -input.data[np.arange(N), target_idx]

        if self.ignore_index is not None:
            mask = target_idx != self.ignore_index
            loss = loss * mask

        if self.weight is not None:
            loss = loss * self.weight.data[target_idx]

        if self.reduction == 'mean':
            loss = loss.mean() if loss.size > 0 else np.array(0.0, dtype=np.float32)
        elif self.reduction == 'sum':
            loss = loss.sum()

        result = Tensor(loss, requires_grad=input.requires_grad)
        _array_to_tensor[id(result.data)] = result
        return result


# ──────────────────────────────────────────────────────────────────────
# BCELoss
# ──────────────────────────────────────────────────────────────────────

class BCELoss(_Loss):
    """
    Binary Cross Entropy Loss.

    loss = -[y * log(x) + (1 - y) * log(1 - x)]

    Note: Input should be probabilities (after sigmoid).

    Parameters
    ----------
    weight : Tensor, optional
        Per-element weight.
    reduction : str
        'mean', 'sum', or 'none'. Default 'mean'.
    """

    def __init__(
        self,
        weight: Optional[Tensor] = None,
        reduction: str = 'mean',
    ):
        super().__init__(reduction)
        self.weight = weight

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        # Clamp for numerical stability
        eps = 1e-7
        x = Tensor(np.clip(input.data, eps, 1.0 - eps), requires_grad=False)

        loss = -target * x.log() - (Tensor(1.0) - target) * (Tensor(1.0) - x).log()

        if self.weight is not None:
            loss = loss * self.weight

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


# ──────────────────────────────────────────────────────────────────────
# BCEWithLogitsLoss
# ──────────────────────────────────────────────────────────────────────

class BCEWithLogitsLoss(_Loss):
    """
    Binary Cross Entropy with built-in sigmoid for numerical stability.

    loss = -[y * log(sigmoid(x)) + (1 - y) * log(1 - sigmoid(x))]

    Parameters
    ----------
    weight : Tensor, optional
        Per-element weight.
    reduction : str
        'mean', 'sum', or 'none'. Default 'mean'.
    pos_weight : Tensor, optional
        Weight of positive examples.
    """

    def __init__(
        self,
        weight: Optional[Tensor] = None,
        reduction: str = 'mean',
        pos_weight: Optional[Tensor] = None,
    ):
        super().__init__(reduction)
        self.weight = weight
        self.pos_weight = pos_weight

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        # Numerically stable: use log_sigmoid and log_sigmoid(-x)
        # log_sigmoid(x) = -softplus(-x)
        x = input.data

        # Stable BCE with logits:
        # loss = max(x, 0) - x * y + log(1 + exp(-|x|))
        loss = np.maximum(x, 0) - x * target.data + np.log(1.0 + np.exp(-np.abs(x)))

        if self.pos_weight is not None:
            loss = loss * (target.data * (self.pos_weight.data - 1.0) + 1.0)

        if self.weight is not None:
            loss = loss * self.weight.data

        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()

        result = Tensor(loss, requires_grad=input.requires_grad)
        _array_to_tensor[id(result.data)] = result
        return result


# ──────────────────────────────────────────────────────────────────────
# SmoothL1Loss
# ──────────────────────────────────────────────────────────────────────

class SmoothL1Loss(_Loss):
    """
    Smooth L1 Loss (Huber loss).

    loss(x, y) = 0.5 * (x - y)^2 / beta   if |x - y| < beta
                 |x - y| - 0.5 * beta     otherwise

    Parameters
    ----------
    beta : float
        Threshold. Default 1.0.
    reduction : str
        'mean', 'sum', or 'none'. Default 'mean'.
    """

    def __init__(self, beta: float = 1.0, reduction: str = 'mean'):
        super().__init__(reduction)
        self.beta = beta

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        diff = input.data - target.data
        abs_diff = np.abs(diff)

        quadratic = 0.5 * (diff ** 2) / self.beta
        linear = abs_diff - 0.5 * self.beta

        loss = np.where(abs_diff < self.beta, quadratic, linear)

        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()

        result = Tensor(loss, requires_grad=input.requires_grad)
        _array_to_tensor[id(result.data)] = result
        return result


# ──────────────────────────────────────────────────────────────────────
# KLDivLoss
# ──────────────────────────────────────────────────────────────────────

class KLDivLoss(_Loss):
    """
    Kullback-Leibler Divergence Loss.

    loss = y * (log(y) - x)    (when log_target=True)
    loss = y * log(y / x)      (equivalent)

    Parameters
    ----------
    reduction : str
        'mean', 'sum', or 'none'. Default 'mean'.
    log_target : bool
        Whether target is in log space. Default False.
    """

    def __init__(self, reduction: str = 'mean', log_target: bool = False):
        super().__init__(reduction)
        self.log_target = log_target

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        if self.log_target:
            loss = target.data.exp() * (target.data - input.data)
        else:
            eps = 1e-7
            loss = target.data * (np.log(target.data + eps) - input.data)

        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()

        result = Tensor(loss, requires_grad=input.requires_grad)
        _array_to_tensor[id(result.data)] = result
        return result


# ──────────────────────────────────────────────────────────────────────
# CosineEmbeddingLoss
# ──────────────────────────────────────────────────────────────────────

class CosineEmbeddingLoss(Module):
    """
    Cosine Embedding Loss for learning embeddings.

    For y=1: loss = 1 - cos(x1, x2)
    For y=-1: loss = max(0, cos(x1, x2) - margin)

    Parameters
    ----------
    margin : float
        Margin for negative pairs. Default 0.0.
    reduction : str
        'mean', 'sum', or 'none'. Default 'mean'.
    """

    def __init__(self, margin: float = 0.0, reduction: str = 'mean'):
        super().__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, x1: Tensor, x2: Tensor, y: Tensor) -> Tensor:
        # Cosine similarity
        x1_norm = x1.data / (np.linalg.norm(x1.data, axis=1, keepdims=True) + 1e-8)
        x2_norm = x2.data / (np.linalg.norm(x2.data, axis=1, keepdims=True) + 1e-8)
        cos_sim = (x1_norm * x2_norm).sum(axis=1)

        y_data = y.data.reshape(-1)
        loss = np.where(
            y_data == 1,
            1.0 - cos_sim,
            np.maximum(0.0, cos_sim - self.margin),
        )

        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()

        result = Tensor(loss, requires_grad=x1.requires_grad or x2.requires_grad)
        _array_to_tensor[id(result.data)] = result
        return result


# ──────────────────────────────────────────────────────────────────────
# HingeEmbeddingLoss
# ──────────────────────────────────────────────────────────────────────

class HingeEmbeddingLoss(Module):
    """
    Hinge Embedding Loss.

    For y=1: loss = x
    For y=-1: loss = max(0, margin - x)

    Parameters
    ----------
    margin : float
        Default 1.0.
    reduction : str
        'mean', 'sum', or 'none'. Default 'mean'.
    """

    def __init__(self, margin: float = 1.0, reduction: str = 'mean'):
        super().__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        target_data = target.data.reshape(-1)
        input_data = input.data.reshape(-1)

        loss = np.where(
            target_data == 1,
            input_data,
            np.maximum(0.0, self.margin - input_data),
        )

        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()

        result = Tensor(loss, requires_grad=input.requires_grad)
        _array_to_tensor[id(result.data)] = result
        return result


__all__ = [
    "MSELoss", "L1Loss", "CrossEntropyLoss", "NLLLoss",
    "BCELoss", "BCEWithLogitsLoss", "SmoothL1Loss",
    "KLDivLoss", "CosineEmbeddingLoss", "HingeEmbeddingLoss",
]
