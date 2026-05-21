"""
Neural network layer implementations for the Nano framework.

This module provides fundamental building blocks for constructing
neural networks:

    - Linear (fully-connected) layer
    - Conv2d (2D convolution) layer
    - BatchNorm1d & BatchNorm2d (batch normalization)
    - LayerNorm (layer normalization)
    - Dropout (regularization)
    - Embedding (lookup table)
    - Sequential (container module)
    - ModuleList (list of modules)
    - Parameter (trainable tensor wrapper)

Each layer is a subclass of Module, which tracks parameters and
supports forward/backward passes and parameter management.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Tuple, Union, List, Iterator, Dict, Any, OrderedDict as OD

from nano.tensor import Tensor, _array_to_tensor


# ──────────────────────────────────────────────────────────────────────
# Parameter: a trainable Tensor wrapper
# ──────────────────────────────────────────────────────────────────────

class Parameter:
    """
    A wrapper around a Tensor that marks it as a trainable parameter.

    Parameters in a Module are automatically registered and returned
    by module.parameters().

    Parameters
    ----------
    data : Tensor or array-like
        The parameter data.
    requires_grad : bool
        Whether gradients are required. Default True.
    """

    def __init__(self, data: Union[Tensor, np.ndarray, list],
                 requires_grad: bool = True):
        if isinstance(data, Tensor):
            self.data = data
            self.data.requires_grad = requires_grad
        else:
            self.data = Tensor(data, requires_grad=requires_grad)

    def __repr__(self) -> str:
        return f"Parameter({self.data.shape}, requires_grad={self.data.requires_grad})"

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def grad(self) -> Optional[np.ndarray]:
        return self.data.grad


# ──────────────────────────────────────────────────────────────────────
# Module: base class for all neural network components
# ──────────────────────────────────────────────────────────────────────

class Module:
    """
    Base class for all neural network modules.

    Every Module can contain sub-modules and Parameters.
    Subclasses must implement the forward() method.

    Features:
        - Automatic parameter registration
        - Recursive parameter/module traversal
        - Training/evaluation mode switching
        - State dict for saving/loading
        - Simple device management (CPU only in this implementation)

    Usage:
        class MyModel(Module):
            def __init__(self):
                super().__init__()
                self.linear = Linear(10, 5)

            def forward(self, x):
                return self.linear(x)
    """

    def __init__(self):
        self._parameters: Dict[str, Optional[Parameter]] = {}
        self._modules: Dict[str, Optional[Module]] = {}
        self._buffers: Dict[str, np.ndarray] = {}
        self.training: bool = True
        self._initialized: bool = False

    def __setattr__(self, name: str, value: Any) -> None:
        # Intercept Parameter and Module assignments for auto-registration
        if isinstance(value, Parameter):
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        elif isinstance(value, np.ndarray) and name.startswith('_buffer_'):
            self._buffers[name[8:]] = value
        object.__setattr__(self, name, value)

    def __getattr__(self, name: str) -> Any:
        # Allow accessing parameters and modules directly
        if '_parameters' in self.__dict__ and name in self._parameters:
            return self._parameters[name]
        if '_modules' in self.__dict__ and name in self._modules:
            return self._modules[name]
        if '_buffers' in self.__dict__ and name in self._buffers:
            return self._buffers[name]
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )

    def forward(self, *args, **kwargs) -> Tensor:
        """Forward pass. Must be overridden by subclasses."""
        raise NotImplementedError(
            f"Module [{type(self).__name__}] must implement forward()"
        )

    def __call__(self, *args, **kwargs) -> Tensor:
        """Call forward() and handle any pre/post processing."""
        return self.forward(*args, **kwargs)

    def parameters(self, recurse: bool = True) -> Iterator[Parameter]:
        """Yield all parameters."""
        for name, param in self._parameters.items():
            if param is not None:
                yield param
        if recurse:
            for module in self._modules.values():
                if module is not None:
                    yield from module.parameters()

    def named_parameters(self, prefix: str = '',
                         recurse: bool = True) -> Iterator[Tuple[str, Parameter]]:
        """Yield (name, parameter) pairs."""
        for name, param in self._parameters.items():
            if param is not None:
                yield (prefix + name, param)
        if recurse:
            for mod_name, module in self._modules.items():
                if module is not None:
                    yield from module.named_parameters(
                        prefix=prefix + mod_name + '.'
                    )

    def modules(self) -> Iterator[Module]:
        """Yield all sub-modules (including self)."""
        yield self
        for module in self._modules.values():
            if module is not None:
                yield from module.modules()

    def children(self) -> Iterator[Module]:
        """Yield immediate child modules."""
        for module in self._modules.values():
            if module is not None:
                yield module

    def train(self, mode: bool = True) -> Module:
        """Set the module to training mode."""
        self.training = mode
        for module in self._modules.values():
            if module is not None:
                module.train(mode)
        return self

    def eval(self) -> Module:
        """Set the module to evaluation mode."""
        return self.train(False)

    def zero_grad(self) -> None:
        """Zero all parameter gradients."""
        for param in self.parameters():
            if param.data is not None:
                param.data.zero_grad()

    def apply(self, fn) -> Module:
        """Apply a function recursively to all sub-modules."""
        for module in self.children():
            module.apply(fn)
        fn(self)
        return self

    def state_dict(self) -> Dict[str, np.ndarray]:
        """Return a dictionary of all parameters (for saving)."""
        result = {}
        for name, param in self.named_parameters():
            result[name] = param.data.data.copy()
        return result

    def load_state_dict(self, state_dict: Dict[str, np.ndarray]) -> None:
        """Load parameters from a state dictionary."""
        own_state = dict(self.named_parameters())
        for name, param_data in state_dict.items():
            if name in own_state:
                own_state[name].data.data = param_data
            else:
                raise KeyError(f"Unexpected key '{name}' in state_dict")

    def _initialize_params(self) -> None:
        """Hook for lazy initialization."""
        self._initialized = True

    def __repr__(self) -> str:
        param_count = sum(
            p.data.data.size for p in self.parameters(recurse=True)
        )
        return f"{type(self).__name__}(parameters={param_count})"


# ──────────────────────────────────────────────────────────────────────
# Linear (fully-connected) layer
# ──────────────────────────────────────────────────────────────────────

class Linear(Module):
    """
    Fully-connected layer: y = x @ W^T + b

    Parameters
    ----------
    in_features : int
        Size of each input sample.
    out_features : int
        Size of each output sample.
    bias : bool
        If True, adds a learnable bias. Default True.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Kaiming He initialization
        bound = np.sqrt(6.0 / (in_features + out_features))
        weight = np.random.uniform(-bound, bound, (out_features, in_features))
        self.weight = Parameter(weight.astype(np.float32))

        if bias:
            self.bias = Parameter(np.zeros(out_features, dtype=np.float32))
        else:
            self._parameters['bias'] = None
            object.__setattr__(self, 'bias', None)

    def forward(self, x: Tensor) -> Tensor:
        # y = x @ W^T + b
        output = x @ self.weight.data.transpose()
        if self.bias is not None:
            output = output + self.bias.data
        return output

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


# ──────────────────────────────────────────────────────────────────────
# Conv2d layer
# ──────────────────────────────────────────────────────────────────────

class Conv2d(Module):
    """
    2D Convolution layer.

    Implements a standard 2D convolution over input tensors of shape
    (batch_size, in_channels, height, width).

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels (filters).
    kernel_size : int or tuple
        Size of the convolutional kernel.
    stride : int or tuple
        Stride of the convolution. Default 1.
    padding : int or tuple
        Zero-padding added to all sides. Default 0.
    bias : bool
        If True, adds a learnable bias. Default True.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        bias: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = (stride, stride) if isinstance(stride, int) else stride
        self.padding = (padding, padding) if isinstance(padding, int) else padding

        # Kaiming initialization
        fan_in = in_channels * self.kernel_size[0] * self.kernel_size[1]
        bound = np.sqrt(2.0 / fan_in)
        weight = np.random.uniform(
            -bound, bound,
            (out_channels, in_channels, self.kernel_size[0], self.kernel_size[1])
        )
        self.weight = Parameter(weight.astype(np.float32))

        if bias:
            self.bias = Parameter(np.zeros(out_channels, dtype=np.float32))
        else:
            self._parameters['bias'] = None
            object.__setattr__(self, 'bias', None)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : Tensor of shape (N, C_in, H, W)

        Returns
        -------
        Tensor of shape (N, C_out, H_out, W_out)
        """
        N, C_in, H, W = x.shape
        K_H, K_W = self.kernel_size
        stride_h, stride_w = self.stride
        pad_h, pad_w = self.padding

        H_out = (H + 2 * pad_h - K_H) // stride_h + 1
        W_out = (W + 2 * pad_w - K_W) // stride_w + 1

        # Pad input
        if pad_h > 0 or pad_w > 0:
            x_padded_data = np.pad(
                x.data,
                ((0, 0), (0, 0), (pad_h, pad_h), (pad_w, pad_w)),
                mode='constant',
            )
        else:
            x_padded_data = x.data

        # Convert to im2col or use stride tricks
        # For simplicity, use nested loops with vectorized inner operations
        # A production implementation would use im2col
        output = np.zeros((N, self.out_channels, H_out, W_out), dtype=np.float32)

        for oh in range(H_out):
            for ow in range(W_out):
                h_start = oh * stride_h
                w_start = ow * stride_w
                patch = x_padded_data[
                    :, :,
                    h_start:h_start + K_H,
                    w_start:w_start + K_W,
                ]  # (N, C_in, K_H, K_W)

                # Compute convolution for all filters at once
                for oc in range(self.out_channels):
                    output[:, oc, oh, ow] = np.sum(
                        patch * self.weight.data[oc, :, :, :],
                        axis=(1, 2, 3),
                    )

        if self.bias is not None:
            output += self.bias.data.reshape(1, -1, 1, 1)

        result = Tensor(output, requires_grad=x.requires_grad)
        _array_to_tensor[id(result.data)] = result
        return result


# ──────────────────────────────────────────────────────────────────────
# BatchNorm1d
# ──────────────────────────────────────────────────────────────────────

class BatchNorm1d(Module):
    """
    Batch Normalization over 1D inputs.

    Applies: y = gamma * (x - mean) / sqrt(var + eps) + beta

    Parameters
    ----------
    num_features : int
        Number of features.
    eps : float
        Small constant for numerical stability. Default 1e-5.
    momentum : float
        Momentum for running mean/variance. Default 0.1.
    affine : bool
        If True, has learnable gamma and beta. Default True.
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine

        if affine:
            self.weight = Parameter(np.ones(num_features, dtype=np.float32))
            self.bias = Parameter(np.zeros(num_features, dtype=np.float32))
        else:
            self._parameters['weight'] = None
            self._parameters['bias'] = None
            object.__setattr__(self, 'weight', None)
            object.__setattr__(self, 'bias', None)

        # Running statistics (buffers, not parameters)
        object.__setattr__(self, 'running_mean', np.zeros(num_features, dtype=np.float32))
        object.__setattr__(self, 'running_var', np.ones(num_features, dtype=np.float32))

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            # Compute mean and variance over batch dimension
            mean = x.data.mean(axis=0)
            var = x.data.var(axis=0)

            # Update running statistics
            self.running_mean = (
                (1 - self.momentum) * self.running_mean + self.momentum * mean
            )
            self.running_var = (
                (1 - self.momentum) * self.running_var + self.momentum * var
            )
        else:
            mean = self.running_mean
            var = self.running_var

        # Normalize
        x_norm = (x.data - mean) / np.sqrt(var + self.eps)

        # Scale and shift
        if self.affine:
            x_norm = self.weight.data.data * x_norm + self.bias.data.data

        return Tensor(x_norm, requires_grad=x.requires_grad)


# ──────────────────────────────────────────────────────────────────────
# BatchNorm2d
# ──────────────────────────────────────────────────────────────────────

class BatchNorm2d(Module):
    """
    Batch Normalization over 2D inputs (N, C, H, W).

    Normalizes over N, H, W dimensions for each channel.
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine

        if affine:
            self.weight = Parameter(np.ones(num_features, dtype=np.float32))
            self.bias = Parameter(np.zeros(num_features, dtype=np.float32))
        else:
            self._parameters['weight'] = None
            self._parameters['bias'] = None
            object.__setattr__(self, 'weight', None)
            object.__setattr__(self, 'bias', None)

        object.__setattr__(self, 'running_mean', np.zeros(num_features, dtype=np.float32))
        object.__setattr__(self, 'running_var', np.ones(num_features, dtype=np.float32))

    def forward(self, x: Tensor) -> Tensor:
        N, C, H, W = x.shape

        if self.training:
            # Mean and var over N, H, W for each channel
            mean = x.data.mean(axis=(0, 2, 3))
            var = x.data.var(axis=(0, 2, 3))

            self.running_mean = (
                (1 - self.momentum) * self.running_mean + self.momentum * mean
            )
            self.running_var = (
                (1 - self.momentum) * self.running_var + self.momentum * var
            )
        else:
            mean = self.running_mean
            var = self.running_var

        mean = mean.reshape(1, C, 1, 1)
        var = var.reshape(1, C, 1, 1)

        x_norm = (x.data - mean) / np.sqrt(var + self.eps)

        if self.affine:
            gamma = self.weight.data.data.reshape(1, C, 1, 1)
            beta = self.bias.data.data.reshape(1, C, 1, 1)
            x_norm = gamma * x_norm + beta

        return Tensor(x_norm, requires_grad=x.requires_grad)


# ──────────────────────────────────────────────────────────────────────
# LayerNorm
# ──────────────────────────────────────────────────────────────────────

class LayerNorm(Module):
    """
    Layer Normalization over the last dimensions.

    Parameters
    ----------
    normalized_shape : int or tuple
        Shape of the dimensions to normalize over.
    eps : float
        Small constant for stability. Default 1e-5.
    elementwise_affine : bool
        If True, learnable affine parameters. Default True.
    """

    def __init__(
        self,
        normalized_shape: Union[int, Tuple[int, ...]],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = normalized_shape
        self.eps = eps

        if elementwise_affine:
            self.weight = Parameter(np.ones(normalized_shape, dtype=np.float32))
            self.bias = Parameter(np.zeros(normalized_shape, dtype=np.float32))
        else:
            self._parameters['weight'] = None
            self._parameters['bias'] = None
            object.__setattr__(self, 'weight', None)
            object.__setattr__(self, 'bias', None)

    def forward(self, x: Tensor) -> Tensor:
        # Normalize over last len(normalized_shape) dimensions
        dims = tuple(range(-len(self.normalized_shape), 0))
        mean = x.data.mean(axis=dims, keepdims=True)
        var = x.data.var(axis=dims, keepdims=True)

        x_norm = (x.data - mean) / np.sqrt(var + self.eps)

        if self.weight is not None:
            x_norm = self.weight.data.data * x_norm + self.bias.data.data

        return Tensor(x_norm, requires_grad=x.requires_grad)


# ──────────────────────────────────────────────────────────────────────
# Dropout
# ──────────────────────────────────────────────────────────────────────

class Dropout(Module):
    """
    Dropout regularization layer.

    During training, randomly zeroes some elements with probability p.
    During evaluation, does nothing.

    Parameters
    ----------
    p : float
        Probability of an element to be zeroed. Default 0.5.
    """

    def __init__(self, p: float = 0.5):
        super().__init__()
        if p < 0 or p >= 1:
            raise ValueError(f"Dropout probability must be in [0, 1), got {p}")
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0:
            return x

        mask = np.random.binomial(1, 1.0 - self.p, size=x.shape).astype(np.float32)
        scale = 1.0 / (1.0 - self.p)
        output = Tensor(x.data * mask * scale, requires_grad=x.requires_grad)
        _array_to_tensor[id(output.data)] = output
        return output


# ──────────────────────────────────────────────────────────────────────
# Embedding
# ──────────────────────────────────────────────────────────────────────

class Embedding(Module):
    """
    Lookup table for embedding discrete indices.

    Parameters
    ----------
    num_embeddings : int
        Size of the vocabulary.
    embedding_dim : int
        Size of each embedding vector.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

        bound = 1.0 / np.sqrt(num_embeddings)
        weight = np.random.uniform(-bound, bound, (num_embeddings, embedding_dim))
        self.weight = Parameter(weight.astype(np.float32))

    def forward(self, x: Tensor) -> Tensor:
        """
        Parameters
        ----------
        x : Tensor with integer indices of shape (*)

        Returns
        -------
        Tensor of shape (*, embedding_dim)
        """
        indices = x.data.astype(np.int64)
        embedded = self.weight.data.data[indices]
        return Tensor(embedded, requires_grad=x.requires_grad)


# ──────────────────────────────────────────────────────────────────────
# Sequential container
# ──────────────────────────────────────────────────────────────────────

class Sequential(Module):
    """
    A sequential container of modules.

    Modules are applied in the order they are passed.

    Parameters
    ----------
    *modules : Module
        Modules to add to the container.

    Usage:
        model = Sequential(
            Linear(784, 256),
            ReLU(),
            Linear(256, 10),
        )
    """

    def __init__(self, *modules: Module):
        super().__init__()
        self._layer_list: List[Module] = []
        for i, module in enumerate(modules):
            self._modules[str(i)] = module
            self._layer_list.append(module)

    def forward(self, x: Tensor) -> Tensor:
        for module in self._layer_list:
            x = module(x)
        return x

    def __getitem__(self, index: int) -> Module:
        return self._layer_list[index]

    def __len__(self) -> int:
        return len(self._layer_list)

    def append(self, module: Module) -> None:
        """Append a module to the end."""
        idx = len(self._layer_list)
        self._modules[str(idx)] = module
        self._layer_list.append(module)


# ──────────────────────────────────────────────────────────────────────
# ModuleList
# ──────────────────────────────────────────────────────────────────────

class ModuleList(Module):
    """
    A list-like container for modules.

    Modules are properly registered and their parameters are included.

    Usage:
        layers = ModuleList([Linear(10, 10) for _ in range(5)])
    """

    def __init__(self, modules: Optional[List[Module]] = None):
        super().__init__()
        self._list: List[Module] = []
        if modules is not None:
            for i, module in enumerate(modules):
                self._modules[str(i)] = module
                self._list.append(module)

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError(
            "ModuleList does not have a forward method. "
            "Use it to store modules, not to forward inputs."
        )

    def __getitem__(self, index: int) -> Module:
        return self._list[index]

    def __setitem__(self, index: int, module: Module) -> None:
        self._list[index] = module
        self._modules[str(index)] = module

    def __len__(self) -> int:
        return len(self._list)

    def append(self, module: Module) -> None:
        """Append a module."""
        idx = len(self._list)
        self._list.append(module)
        self._modules[str(idx)] = module

    def extend(self, modules: List[Module]) -> None:
        """Extend with a list of modules."""
        for module in modules:
            self.append(module)

    def insert(self, index: int, module: Module) -> None:
        """Insert a module at a position."""
        self._list.insert(index, module)
        # Rebuild module dict
        self._modules.clear()
        for i, mod in enumerate(self._list):
            self._modules[str(i)] = mod


# ──────────────────────────────────────────────────────────────────────
# Identity
# ──────────────────────────────────────────────────────────────────────

class Identity(Module):
    """A placeholder identity module. Passes input through unchanged."""

    def forward(self, x: Tensor) -> Tensor:
        return x


# ──────────────────────────────────────────────────────────────────────
# Flatten layer
# ──────────────────────────────────────────────────────────────────────

class Flatten(Module):
    """
    Flatten a range of dimensions.

    Parameters
    ----------
    start_dim : int
        First dimension to flatten. Default 1 (to preserve batch dim).
    end_dim : int
        Last dimension to flatten. Default -1.
    """

    def __init__(self, start_dim: int = 1, end_dim: int = -1):
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, x: Tensor) -> Tensor:
        return x.flatten(self.start_dim, self.end_dim)


# ──────────────────────────────────────────────────────────────────────
# Pooling layers
# ──────────────────────────────────────────────────────────────────────

class MaxPool2d(Module):
    """
    2D Max Pooling layer.

    Parameters
    ----------
    kernel_size : int or tuple
        Size of the pooling window.
    stride : int or tuple, optional
        Stride. Defaults to kernel_size.
    padding : int or tuple
        Zero-padding. Default 0.
    """

    def __init__(
        self,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Optional[Union[int, Tuple[int, int]]] = None,
        padding: Union[int, Tuple[int, int]] = 0,
    ):
        super().__init__()
        self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = self.kernel_size if stride is None else (
            (stride, stride) if isinstance(stride, int) else stride
        )
        self.padding = (padding, padding) if isinstance(padding, int) else padding

    def forward(self, x: Tensor) -> Tensor:
        N, C, H, W = x.shape
        K_H, K_W = self.kernel_size
        S_H, S_W = self.stride
        P_H, P_W = self.padding

        H_out = (H + 2 * P_H - K_H) // S_H + 1
        W_out = (W + 2 * P_W - K_W) // S_W + 1

        if P_H > 0 or P_W > 0:
            x_data = np.pad(x.data, ((0, 0), (0, 0), (P_H, P_H), (P_W, P_W)))
        else:
            x_data = x.data

        output = np.zeros((N, C, H_out, W_out), dtype=np.float32)

        for h in range(H_out):
            for w in range(W_out):
                patch = x_data[
                    :, :,
                    h * S_H:h * S_H + K_H,
                    w * S_W:w * S_W + K_W,
                ]
                output[:, :, h, w] = patch.max(axis=(2, 3))

        result = Tensor(output, requires_grad=x.requires_grad)
        _array_to_tensor[id(result.data)] = result
        return result


class AvgPool2d(Module):
    """
    2D Average Pooling layer.

    Parameters
    ----------
    kernel_size : int or tuple
        Size of the pooling window.
    stride : int or tuple, optional
        Stride. Defaults to kernel_size.
    padding : int or tuple
        Zero-padding. Default 0.
    """

    def __init__(
        self,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Optional[Union[int, Tuple[int, int]]] = None,
        padding: Union[int, Tuple[int, int]] = 0,
    ):
        super().__init__()
        self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = self.kernel_size if stride is None else (
            (stride, stride) if isinstance(stride, int) else stride
        )
        self.padding = (padding, padding) if isinstance(padding, int) else padding

    def forward(self, x: Tensor) -> Tensor:
        N, C, H, W = x.shape
        K_H, K_W = self.kernel_size
        S_H, S_W = self.stride
        P_H, P_W = self.padding

        H_out = (H + 2 * P_H - K_H) // S_H + 1
        W_out = (W + 2 * P_W - K_W) // S_W + 1

        if P_H > 0 or P_W > 0:
            x_data = np.pad(x.data, ((0, 0), (0, 0), (P_H, P_H), (P_W, P_W)))
        else:
            x_data = x.data

        output = np.zeros((N, C, H_out, W_out), dtype=np.float32)

        for h in range(H_out):
            for w in range(W_out):
                patch = x_data[
                    :, :,
                    h * S_H:h * S_H + K_H,
                    w * S_W:w * S_W + K_W,
                ]
                output[:, :, h, w] = patch.mean(axis=(2, 3))

        result = Tensor(output, requires_grad=x.requires_grad)
        _array_to_tensor[id(result.data)] = result
        return result


class AdaptiveAvgPool2d(Module):
    """
    Adaptive Average Pooling to a fixed output size.

    Parameters
    ----------
    output_size : int or tuple
        Desired output size (H, W) or scalar for square.
    """

    def __init__(self, output_size: Union[int, Tuple[int, int]]):
        super().__init__()
        self.output_size = (
            (output_size, output_size)
            if isinstance(output_size, int) else output_size
        )

    def forward(self, x: Tensor) -> Tensor:
        N, C, H, W = x.shape
        out_h, out_w = self.output_size

        # Compute pooling regions
        output = np.zeros((N, C, out_h, out_w), dtype=np.float32)

        for oh in range(out_h):
            h_start = int(np.floor(oh * H / out_h))
            h_end = int(np.ceil((oh + 1) * H / out_h))
            for ow in range(out_w):
                w_start = int(np.floor(ow * W / out_w))
                w_end = int(np.ceil((ow + 1) * W / out_w))
                patch = x.data[:, :, h_start:h_end, w_start:w_end]
                output[:, :, oh, ow] = patch.mean(axis=(2, 3))

        result = Tensor(output, requires_grad=x.requires_grad)
        _array_to_tensor[id(result.data)] = result
        return result
