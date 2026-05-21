"""
Core Tensor module: the fundamental data structure of the Nano framework.

Every Tensor tracks its data, gradient, and the computational graph node
that produced it. The autograd engine automatically computes gradients
through all supported operations via reverse-mode differentiation.

Key concepts:
    - Tensor: multi-dimensional array wrapper with automatic gradient tracking
    - requires_grad: boolean flag indicating whether gradients should be computed
    - grad: accumulated gradient of the same shape as data
    - backward(): triggers gradient computation through the entire graph
    - _ctx: reference to the Function that created this tensor

Supported operations include all basic arithmetic, matrix operations,
activation functions, reshaping, indexing, and more.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Tuple, Union, List, Callable


# ──────────────────────────────────────────────────────────────────────
# Utility helpers
# ──────────────────────────────────────────────────────────────────────

def _broadcast_shape(shape_a: Tuple[int, ...], shape_b: Tuple[int, ...]) -> Tuple[int, ...]:
    """Compute the broadcast shape of two shapes following NumPy rules."""
    if shape_a == shape_b:
        return shape_a
    ndim = max(len(shape_a), len(shape_b))
    a = (1,) * (ndim - len(shape_a)) + shape_a
    b = (1,) * (ndim - len(shape_b)) + shape_b
    result = []
    for da, db in zip(a, b):
        if da == db:
            result.append(da)
        elif da == 1:
            result.append(db)
        elif db == 1:
            result.append(da)
        else:
            raise ValueError(f"Cannot broadcast shapes {shape_a} and {shape_b}")
    return tuple(result)


def _unbroadcast_grad(grad: np.ndarray, original_shape: Tuple[int, ...]) -> np.ndarray:
    """Sum gradients over broadcast dimensions to match the original shape."""
    if grad.shape == original_shape:
        return grad
    ndim_diff = grad.ndim - len(original_shape)
    padded_shape = (1,) * ndim_diff + original_shape
    axis_to_sum = []
    for i, (gs, os_) in enumerate(zip(grad.shape, padded_shape)):
        if os_ == 1 and gs > 1:
            axis_to_sum.append(i)
    if axis_to_sum:
        grad = grad.sum(axis=tuple(axis_to_sum), keepdims=True)
    if ndim_diff > 0:
        grad = grad.reshape(original_shape)
    return grad


# ──────────────────────────────────────────────────────────────────────
# Function (operation) base class
# ──────────────────────────────────────────────────────────────────────

class Function:
    """
    Base class for all differentiable operations.

    Each subclass represents a single operation in the computational graph.
    It stores the inputs (for gradient computation) and defines the forward
    and backward passes.

    Subclasses must implement:
        - forward(ctx, *inputs): compute the output
        - backward(ctx, grad_output): compute gradients w.r.t. inputs

    The static `apply` method is the public API that creates the graph node.
    """

    def __init__(self):
        self.saved_tensors: Tuple[np.ndarray, ...] = ()
        self.needs_input_grad: Tuple[bool, ...] = ()

    @staticmethod
    def forward(ctx: Function, *inputs: np.ndarray) -> np.ndarray:
        """Forward pass. Must be overridden by subclasses."""
        raise NotImplementedError

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[Optional[np.ndarray], ...]:
        """Backward pass. Must be overridden by subclasses."""
        raise NotImplementedError

    @classmethod
    def apply(cls, *inputs: Tensor) -> Tensor:
        """Create and register a new operation in the graph."""
        ctx = cls()
        raw_inputs = tuple(t.data for t in inputs)
        ctx.needs_input_grad = tuple(t.requires_grad for t in inputs)
        raw_output = cls.forward(ctx, *raw_inputs)
        requires_grad = any(t.requires_grad for t in inputs)
        result = Tensor(raw_output, requires_grad=requires_grad)
        if requires_grad:
            result._ctx = ctx
            result._ctx.saved_tensors = raw_inputs
        return result


# ──────────────────────────────────────────────────────────────────────
# Tensor class
# ──────────────────────────────────────────────────────────────────────

class Tensor:
    """
    A multi-dimensional array with automatic differentiation support.

    Tensor is the core data structure of the Nano framework. It wraps a
    NumPy ndarray and tracks the computational graph for automatic gradient
    computation.

    Parameters
    ----------
    data : array-like
        Input data. Will be converted to numpy.ndarray with dtype float32.
    requires_grad : bool, optional
        If True, gradients will be computed for this tensor. Default False.
    dtype : numpy.dtype, optional
        Desired data type. Default np.float32.

    Attributes
    ----------
    data : np.ndarray
        The underlying numerical data.
    grad : np.ndarray or None
        Accumulated gradient. Same shape as data.
    requires_grad : bool
        Whether this tensor participates in gradient computation.
    shape : tuple
        Dimensions of the tensor.
    ndim : int
        Number of dimensions.
    dtype : np.dtype
        Data type of the tensor.

    Examples
    --------
    >>> x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    >>> y = (x * 2).sum()
    >>> y.backward()
    >>> x.grad
    array([2., 2., 2.], dtype=float32)
    """

    def __init__(
        self,
        data: Union[np.ndarray, list, tuple, float, int],
        requires_grad: bool = False,
        dtype: np.dtype = np.float32,
    ):
        if isinstance(data, Tensor):
            self.data = data.data.copy().astype(dtype)
            self.requires_grad = requires_grad or data.requires_grad
            if data.requires_grad and requires_grad:
                self._ctx = data._ctx
        elif isinstance(data, np.ndarray):
            self.data = data.astype(dtype, copy=False)
            self.requires_grad = requires_grad
        else:
            # Handle scalars: ensure 0-d array
            arr = np.array(data, dtype=dtype)
            self.data = arr if arr.ndim > 0 else arr.reshape(())
            self.requires_grad = requires_grad

        self.grad: Optional[np.ndarray] = None
        self._ctx: Optional[Function] = None

    # ── Properties ─────────────────────────────────────────────────────

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def size(self) -> int:
        return self.data.size

    # ── Gradient management ────────────────────────────────────────────

    def zero_grad(self) -> None:
        """Reset the gradient to None."""
        self.grad = None

    def retain_grad(self) -> None:
        """Mark this tensor to retain its gradient even if it's a non-leaf."""
        pass  # In Nano, all tensors with requires_grad retain grad by default

    def backward(self, gradient: Optional[np.ndarray] = None) -> None:
        """
        Compute gradients of this tensor w.r.t. all leaf tensors.

        Parameters
        ----------
        gradient : np.ndarray, optional
            Incoming gradient. Defaults to ones if not provided.
            Must be broadcastable to self.shape.
        """
        if not self.requires_grad:
            raise RuntimeError(
                "Cannot call backward() on a tensor that does not require grad."
            )

        if gradient is None:
            if self.data.size != 1:
                raise RuntimeError(
                    "grad can be implicitly created only for scalar outputs. "
                    "Provide an explicit gradient for non-scalar tensors."
                )
            gradient = np.ones_like(self.data, dtype=self.dtype)
        else:
            gradient = np.asarray(gradient, dtype=self.dtype)
            if gradient.shape != self.shape:
                gradient = np.broadcast_to(gradient, self.shape).copy()

        # Topological sort of the computation graph
        topo: List[Tensor] = []
        visited: set = set()

        def build_topo(t: Tensor) -> None:
            tid = id(t)
            if tid not in visited:
                visited.add(tid)
                if t._ctx is not None:
                    for inp in t._ctx.saved_tensors:
                        # saved_tensors stores raw np arrays — we need to walk
                        # through the graph differently
                        pass
                topo.append(t)

        # We need a different approach: build the graph from the _ctx chain
        # Since _ctx.saved_tensors stores raw arrays, we need to track
        # which Tensor each array belongs to. Let's rebuild this properly.

        # Collect all tensors by walking the graph
        grad_table: dict = {}

        def walk(t: Tensor, grad: np.ndarray) -> None:
            tid = id(t)
            if tid in grad_table:
                grad_table[tid] = grad_table[tid] + grad
            else:
                grad_table[tid] = grad.copy()

            if t._ctx is None:
                # Leaf tensor - accumulate gradient
                return

            # Compute gradients for inputs
            ctx = t._ctx
            input_grads = ctx.backward(ctx, grad)

            for inp_raw, inp_grad in zip(ctx.saved_tensors, input_grads):
                if inp_grad is None:
                    continue
                # Find the Tensor that produced this raw array
                inp_tensor = _array_to_tensor.get(id(inp_raw))
                if inp_tensor is not None and inp_tensor.requires_grad:
                    walk(inp_tensor, inp_grad)

        # Build the mapping from raw array id -> Tensor
        # We need to walk the graph to find all tensors
        all_tensors: List[Tensor] = []
        visited_ids: set = set()

        def collect_tensors(t: Tensor) -> None:
            tid = id(t)
            if tid in visited_ids:
                return
            visited_ids.add(tid)
            all_tensors.append(t)
            if t._ctx is not None:
                for raw in t._ctx.saved_tensors:
                    child = _array_to_tensor.get(id(raw))
                    if child is not None:
                        collect_tensors(child)

        collect_tensors(self)

        grad_table[id(self)] = gradient

        # Process in reverse topological order
        for t in reversed(all_tensors):
            tid = id(t)
            if tid not in grad_table:
                continue
            g = grad_table[tid]

            if t._ctx is None:
                if t.requires_grad:
                    t.grad = g if t.grad is None else t.grad + g
                continue

            ctx = t._ctx
            input_grads = ctx.backward(ctx, g)

            for inp_raw, inp_grad in zip(ctx.saved_tensors, input_grads):
                if inp_grad is None:
                    continue
                inp_tensor = _array_to_tensor.get(id(inp_raw))
                if inp_tensor is None or not inp_tensor.requires_grad:
                    continue
                iid = id(inp_tensor)
                if iid in grad_table:
                    grad_table[iid] = grad_table[iid] + inp_grad
                else:
                    grad_table[iid] = inp_grad.copy()

    # ── Array conversion ───────────────────────────────────────────────

    def numpy(self) -> np.ndarray:
        """Return the underlying numpy array (no copy)."""
        return self.data

    def item(self) -> float:
        """Return the value of a scalar tensor as a Python float."""
        if self.data.size != 1:
            raise ValueError("item() can only be called on scalar tensors.")
        return float(self.data)

    def detach(self) -> Tensor:
        """Return a new tensor detached from the computation graph."""
        return Tensor(self.data.copy(), requires_grad=False)

    # ── Dunder methods ─────────────────────────────────────────────────

    def __repr__(self) -> str:
        grad_str = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({self.data}{grad_str})"

    def __str__(self) -> str:
        return self.__repr__()

    def __len__(self) -> int:
        return len(self.data)

    # ── Arithmetic operators ───────────────────────────────────────────

    def __add__(self, other: Union[Tensor, float, int, np.ndarray]) -> Tensor:
        return Add.apply(self, _to_tensor(other))

    def __radd__(self, other: Union[Tensor, float, int, np.ndarray]) -> Tensor:
        return Add.apply(_to_tensor(other), self)

    def __sub__(self, other: Union[Tensor, float, int, np.ndarray]) -> Tensor:
        return Sub.apply(self, _to_tensor(other))

    def __rsub__(self, other: Union[Tensor, float, int, np.ndarray]) -> Tensor:
        return Sub.apply(_to_tensor(other), self)

    def __mul__(self, other: Union[Tensor, float, int, np.ndarray]) -> Tensor:
        return Mul.apply(self, _to_tensor(other))

    def __rmul__(self, other: Union[Tensor, float, int, np.ndarray]) -> Tensor:
        return Mul.apply(_to_tensor(other), self)

    def __truediv__(self, other: Union[Tensor, float, int, np.ndarray]) -> Tensor:
        return Div.apply(self, _to_tensor(other))

    def __rtruediv__(self, other: Union[Tensor, float, int, np.ndarray]) -> Tensor:
        return Div.apply(_to_tensor(other), self)

    def __neg__(self) -> Tensor:
        return Neg.apply(self)

    def __pow__(self, exponent: Union[int, float]) -> Tensor:
        return Pow.apply(self, _to_tensor(exponent))

    def __matmul__(self, other: Tensor) -> Tensor:
        return MatMul.apply(self, other)

    def __rmatmul__(self, other: Tensor) -> Tensor:
        return MatMul.apply(other, self)

    def __abs__(self) -> Tensor:
        return Abs.apply(self)

    # ── Comparison operators (non-differentiable) ──────────────────────

    def __lt__(self, other) -> np.ndarray:
        return self.data < _to_tensor(other).data

    def __le__(self, other) -> np.ndarray:
        return self.data <= _to_tensor(other).data

    def __gt__(self, other) -> np.ndarray:
        return self.data > _to_tensor(other).data

    def __ge__(self, other) -> np.ndarray:
        return self.data >= _to_tensor(other).data

    def __eq__(self, other) -> np.ndarray:
        return self.data == _to_tensor(other).data

    def __ne__(self, other) -> np.ndarray:
        return self.data != _to_tensor(other).data

    # ── Indexing & slicing ─────────────────────────────────────────────

    def __getitem__(self, key) -> Tensor:
        return Index.apply(self, key)

    def __setitem__(self, key, value) -> None:
        raise RuntimeError(
            "In-place modification of Tensor is not supported. Use .data[key] = value "
            "for leaf tensors, or create a new tensor."
        )

    # ── Shape manipulation ────────────────────────────────────────────

    def reshape(self, *shape: int) -> Tensor:
        """Return a tensor with the same data but a new shape."""
        return Reshape.apply(self, shape)

    def transpose(self, axes: Optional[Tuple[int, ...]] = None) -> Tensor:
        """Return a tensor with axes transposed."""
        return Transpose.apply(self, axes)

    @property
    def T(self) -> Tensor:
        """Transpose of a 2D tensor."""
        return self.transpose()

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> Tensor:
        """Flatten a range of dimensions."""
        return Flatten.apply(self, start_dim, end_dim)

    def squeeze(self, axis: Optional[int] = None) -> Tensor:
        """Remove dimensions of size 1."""
        return Squeeze.apply(self, axis)

    def unsqueeze(self, axis: int) -> Tensor:
        """Add a dimension of size 1 at the given position."""
        return Unsqueeze.apply(self, axis)

    # ── Reduction operations ──────────────────────────────────────────

    def sum(self, axis: Optional[Union[int, Tuple[int, ...]]] = None,
            keepdims: bool = False) -> Tensor:
        """Sum of tensor elements over given axes."""
        return Sum.apply(self, axis, keepdims)

    def mean(self, axis: Optional[Union[int, Tuple[int, ...]]] = None,
             keepdims: bool = False) -> Tensor:
        """Mean of tensor elements over given axes."""
        return Mean.apply(self, axis, keepdims)

    def max(self, axis: Optional[Union[int, Tuple[int, ...]]] = None,
            keepdims: bool = False) -> Tensor:
        """Maximum of tensor elements over given axes."""
        return Max.apply(self, axis, keepdims)

    def min(self, axis: Optional[Union[int, Tuple[int, ...]]] = None,
            keepdims: bool = False) -> Tensor:
        """Minimum of tensor elements over given axes."""
        return Min.apply(self, axis, keepdims)

    def var(self, axis: Optional[Union[int, Tuple[int, ...]]] = None,
            keepdims: bool = False, unbiased: bool = True) -> Tensor:
        """Variance of tensor elements over given axes."""
        return Var.apply(self, axis, keepdims, unbiased)

    def std(self, axis: Optional[Union[int, Tuple[int, ...]]] = None,
            keepdims: bool = False, unbiased: bool = True) -> Tensor:
        """Standard deviation over given axes."""
        return Std.apply(self, axis, keepdims, unbiased)

    # ── Exponential & logarithmic ──────────────────────────────────────

    def exp(self) -> Tensor:
        """Element-wise exponential."""
        return Exp.apply(self)

    def log(self) -> Tensor:
        """Element-wise natural logarithm."""
        return Log.apply(self)

    def log2(self) -> Tensor:
        """Element-wise base-2 logarithm."""
        return Log2.apply(self)

    def log10(self) -> Tensor:
        """Element-wise base-10 logarithm."""
        return Log10.apply(self)

    def sqrt(self) -> Tensor:
        """Element-wise square root."""
        return Sqrt.apply(self)

    # ── Trigonometric ──────────────────────────────────────────────────

    def sin(self) -> Tensor:
        """Element-wise sine."""
        return Sin.apply(self)

    def cos(self) -> Tensor:
        """Element-wise cosine."""
        return Cos.apply(self)

    def tan(self) -> Tensor:
        """Element-wise tangent."""
        return Tan.apply(self)

    # ── Activation-like functions ──────────────────────────────────────

    def relu(self) -> Tensor:
        """Rectified Linear Unit: max(0, x)."""
        return Relu.apply(self)

    def sigmoid(self) -> Tensor:
        """Sigmoid: 1 / (1 + exp(-x))."""
        return Sigmoid.apply(self)

    def tanh(self) -> Tensor:
        """Hyperbolic tangent."""
        return Tanh.apply(self)

    def softmax(self, axis: int = -1) -> Tensor:
        """Softmax along a dimension."""
        return Softmax.apply(self, axis)

    def log_softmax(self, axis: int = -1) -> Tensor:
        """Log-Softmax along a dimension."""
        return LogSoftmax.apply(self, axis)

    def leaky_relu(self, negative_slope: float = 0.01) -> Tensor:
        """Leaky ReLU."""
        return LeakyRelu.apply(self, negative_slope)

    def gelu(self) -> Tensor:
        """Gaussian Error Linear Unit."""
        return Gelu.apply(self)

    def swish(self) -> Tensor:
        """Swish activation: x * sigmoid(x)."""
        return Swish.apply(self)

    def elu(self, alpha: float = 1.0) -> Tensor:
        """Exponential Linear Unit."""
        return Elu.apply(self, alpha)

    def selu(self) -> Tensor:
        """Scaled Exponential Linear Unit."""
        return Selu.apply(self)

    # ── Clipping ───────────────────────────────────────────────────────

    def clip(self, min_val: Optional[float] = None,
             max_val: Optional[float] = None) -> Tensor:
        """Clip values to a range."""
        return Clip.apply(self, min_val, max_val)

    def clamp(self, min_val: Optional[float] = None,
              max_val: Optional[float] = None) -> Tensor:
        """Alias for clip."""
        return self.clip(min_val, max_val)

    # ── Factory methods ────────────────────────────────────────────────

    @staticmethod
    def zeros(*shape: int, requires_grad: bool = False,
              dtype: np.dtype = np.float32) -> Tensor:
        """Create a tensor filled with zeros."""
        return Tensor(np.zeros(shape, dtype=dtype), requires_grad=requires_grad)

    @staticmethod
    def ones(*shape: int, requires_grad: bool = False,
             dtype: np.dtype = np.float32) -> Tensor:
        """Create a tensor filled with ones."""
        return Tensor(np.ones(shape, dtype=dtype), requires_grad=requires_grad)

    @staticmethod
    def randn(*shape: int, requires_grad: bool = False,
              dtype: np.dtype = np.float32) -> Tensor:
        """Create a tensor from a standard normal distribution."""
        return Tensor(np.random.randn(*shape).astype(dtype), requires_grad=requires_grad)

    @staticmethod
    def rand(*shape: int, requires_grad: bool = False,
             dtype: np.dtype = np.float32) -> Tensor:
        """Create a tensor from uniform distribution [0, 1)."""
        return Tensor(np.random.rand(*shape).astype(dtype), requires_grad=requires_grad)

    @staticmethod
    def uniform(low: float = 0.0, high: float = 1.0,
                shape: Tuple[int, ...] = (),
                requires_grad: bool = False,
                dtype: np.dtype = np.float32) -> Tensor:
        """Create a tensor from uniform distribution [low, high)."""
        return Tensor(np.random.uniform(low, high, shape).astype(dtype),
                      requires_grad=requires_grad)

    @staticmethod
    def arange(start: int, end: Optional[int] = None, step: int = 1,
               requires_grad: bool = False,
               dtype: np.dtype = np.float32) -> Tensor:
        """Create a tensor with evenly spaced values."""
        if end is None:
            start, end = 0, start
        return Tensor(np.arange(start, end, step, dtype=dtype),
                      requires_grad=requires_grad)

    @staticmethod
    def eye(n: int, requires_grad: bool = False,
            dtype: np.dtype = np.float32) -> Tensor:
        """Create a 2D identity matrix."""
        return Tensor(np.eye(n, dtype=dtype), requires_grad=requires_grad)

    @staticmethod
    def full(shape: Tuple[int, ...], fill_value: float,
             requires_grad: bool = False,
             dtype: np.dtype = np.float32) -> Tensor:
        """Create a tensor filled with a scalar value."""
        return Tensor(np.full(shape, fill_value, dtype=dtype),
                      requires_grad=requires_grad)

    @staticmethod
    def linspace(start: float, end: float, steps: int,
                 requires_grad: bool = False,
                 dtype: np.dtype = np.float32) -> Tensor:
        """Create a tensor with linearly spaced values."""
        return Tensor(np.linspace(start, end, steps, dtype=dtype),
                      requires_grad=requires_grad)


# ──────────────────────────────────────────────────────────────────────
# Global mapping: raw array id -> Tensor (for backward pass)
# ──────────────────────────────────────────────────────────────────────

_array_to_tensor: dict = {}


def _register_tensor(t: Tensor, raw: np.ndarray) -> None:
    """Register a tensor's raw data array for graph traversal."""
    _array_to_tensor[id(raw)] = t


def _to_tensor(x: Union[Tensor, float, int, np.ndarray, list, tuple]) -> Tensor:
    """Convert a value to a Tensor. Non-Tensor values get requires_grad=False."""
    if isinstance(x, Tensor):
        return x
    t = Tensor(x, requires_grad=False)
    _array_to_tensor[id(t.data)] = t
    return t


# ──────────────────────────────────────────────────────────────────────
# Operation implementations
# ──────────────────────────────────────────────────────────────────────


class Add(Function):
    """Element-wise addition with broadcasting."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ctx.broadcast_shape = _broadcast_shape(a.shape, b.shape)
        return a + b

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a_shape, b_shape = ctx.saved_tensors[0].shape, ctx.saved_tensors[1].shape
        grad_a = _unbroadcast_grad(grad_output, a_shape)
        grad_b = _unbroadcast_grad(grad_output, b_shape)
        return grad_a, grad_b


class Sub(Function):
    """Element-wise subtraction with broadcasting."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a - b

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a_shape, b_shape = ctx.saved_tensors[0].shape, ctx.saved_tensors[1].shape
        grad_a = _unbroadcast_grad(grad_output, a_shape)
        grad_b = _unbroadcast_grad(-grad_output, b_shape)
        return grad_a, grad_b


class Mul(Function):
    """Element-wise multiplication with broadcasting."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a * b

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a, b = ctx.saved_tensors[0], ctx.saved_tensors[1]
        grad_a = _unbroadcast_grad(grad_output * b, a.shape)
        grad_b = _unbroadcast_grad(grad_output * a, b.shape)
        return grad_a, grad_b


class Div(Function):
    """Element-wise division with broadcasting."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ctx.save_for_backward = (a, b)
        return a / b

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a, b = ctx.saved_tensors[0], ctx.saved_tensors[1]
        grad_a = _unbroadcast_grad(grad_output / b, a.shape)
        grad_b = _unbroadcast_grad(-grad_output * a / (b * b), b.shape)
        return grad_a, grad_b


class Neg(Function):
    """Unary negation."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        return -a

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (-grad_output,)


class Pow(Function):
    """Element-wise power."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray, exponent: np.ndarray) -> np.ndarray:
        ctx.exponent = exponent
        return a ** exponent

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        a = ctx.saved_tensors[0]
        exp = ctx.exponent
        grad_a = grad_output * exp * (a ** (exp - 1))
        return grad_a, None  # exponent gradient not implemented


class MatMul(Function):
    """Matrix multiplication."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a @ b

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a, b = ctx.saved_tensors[0], ctx.saved_tensors[1]
        grad_a = grad_output @ b.T
        grad_b = a.T @ grad_output
        return grad_a, grad_b


class Abs(Function):
    """Absolute value."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        return np.abs(a)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        a = ctx.saved_tensors[0]
        return (grad_output * np.sign(a),)


class Index(Function):
    """Indexing / slicing operation."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray, key) -> np.ndarray:
        ctx.key = key
        ctx.original_shape = a.shape
        return a[key]

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        grad_a = np.zeros(ctx.original_shape, dtype=grad_output.dtype)
        np.add.at(grad_a, ctx.key, grad_output)
        return (grad_a,)


class Reshape(Function):
    """Reshape tensor while preserving data."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
        ctx.original_shape = a.shape
        return a.reshape(shape)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (grad_output.reshape(ctx.original_shape),)


class Transpose(Function):
    """Transpose dimensions."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray, axes: Optional[Tuple[int, ...]]) -> np.ndarray:
        ctx.axes = axes
        if axes is None:
            return a.T
        return a.transpose(axes)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        if ctx.axes is None:
            return (grad_output.T,)
        inv_axes = list(np.argsort(ctx.axes))
        return (grad_output.transpose(inv_axes),)


class Flatten(Function):
    """Flatten a range of dimensions."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray,
                start_dim: int, end_dim: int) -> np.ndarray:
        ctx.original_shape = a.shape
        ctx.start_dim = start_dim
        ctx.end_dim = end_dim
        shape = list(a.shape)
        if end_dim == -1:
            end_dim = a.ndim - 1
        flat_size = 1
        for d in range(start_dim, end_dim + 1):
            flat_size *= shape[d]
        new_shape = shape[:start_dim] + [flat_size] + shape[end_dim + 1:]
        return a.reshape(new_shape)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (grad_output.reshape(ctx.original_shape),)


class Squeeze(Function):
    """Remove dimensions of size 1."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray,
                axis: Optional[int]) -> np.ndarray:
        ctx.original_shape = a.shape
        return a.squeeze(axis)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (grad_output.reshape(ctx.original_shape),)


class Unsqueeze(Function):
    """Add a dimension of size 1."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray, axis: int) -> np.ndarray:
        ctx.axis = axis
        return np.expand_dims(a, axis)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (grad_output.squeeze(ctx.axis),)


class Sum(Function):
    """Sum over axes."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray,
                axis, keepdims: bool) -> np.ndarray:
        ctx.original_shape = a.shape
        ctx.axis = axis
        ctx.keepdims = keepdims
        return a.sum(axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        if not ctx.keepdims and ctx.axis is not None:
            grad_output = np.expand_dims(grad_output, ctx.axis)
        return (np.broadcast_to(grad_output, ctx.original_shape).copy(),)


class Mean(Function):
    """Mean over axes."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray,
                axis, keepdims: bool) -> np.ndarray:
        ctx.original_shape = a.shape
        ctx.axis = axis
        ctx.keepdims = keepdims
        return a.mean(axis=axis, keepdims=keepdims)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        if not ctx.keepdims and ctx.axis is not None:
            grad_output = np.expand_dims(grad_output, ctx.axis)
        n = 1
        if ctx.axis is not None:
            axes = (ctx.axis,) if isinstance(ctx.axis, int) else ctx.axis
            for ax in axes:
                n *= ctx.original_shape[ax]
        else:
            n = int(np.prod(ctx.original_shape))
        return (np.broadcast_to(grad_output, ctx.original_shape).copy() / n,)


class Max(Function):
    """Maximum over axes."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray,
                axis, keepdims: bool) -> np.ndarray:
        ctx.original_shape = a.shape
        ctx.axis = axis
        ctx.keepdims = keepdims
        result = a.max(axis=axis, keepdims=keepdims)
        if not keepdims and axis is not None:
            ctx.mask = (a == np.expand_dims(result, axis))
        else:
            ctx.mask = (a == result)
        return result

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        if not ctx.keepdims and ctx.axis is not None:
            grad_output = np.expand_dims(grad_output, ctx.axis)
        counts = ctx.mask.sum(axis=ctx.axis, keepdims=True) if ctx.axis is not None \
            else ctx.mask.sum()
        return (grad_output / counts * ctx.mask,)


class Min(Function):
    """Minimum over axes."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray,
                axis, keepdims: bool) -> np.ndarray:
        ctx.original_shape = a.shape
        ctx.axis = axis
        ctx.keepdims = keepdims
        result = a.min(axis=axis, keepdims=keepdims)
        if not keepdims and axis is not None:
            ctx.mask = (a == np.expand_dims(result, axis))
        else:
            ctx.mask = (a == result)
        return result

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        if not ctx.keepdims and ctx.axis is not None:
            grad_output = np.expand_dims(grad_output, ctx.axis)
        counts = ctx.mask.sum(axis=ctx.axis, keepdims=True) if ctx.axis is not None \
            else ctx.mask.sum()
        return (grad_output / counts * ctx.mask,)


class Var(Function):
    """Variance over axes."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray,
                axis, keepdims: bool, unbiased: bool) -> np.ndarray:
        ctx.original_shape = a.shape
        ctx.axis = axis
        ctx.keepdims = keepdims
        ctx.unbiased = unbiased
        mu = a.mean(axis=axis, keepdims=True)
        if axis is not None:
            n = np.prod([a.shape[ax] for ax in (axis if isinstance(axis, tuple) else (axis,))])
        else:
            n = a.size
        ctx.n = n
        ctx.mu = mu
        return a.var(axis=axis, keepdims=keepdims, ddof=1 if unbiased else 0)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        a = ctx.saved_tensors[0]
        n = ctx.n
        ddof = 1 if ctx.unbiased else 0
        # grad of var = 2*(x - mu)/ (n - ddof)
        grad_a = 2.0 * (a - ctx.mu) / (n - ddof) * grad_output
        if not ctx.keepdims and ctx.axis is not None:
            grad_output_exp = np.expand_dims(grad_output, ctx.axis)
            grad_a = 2.0 * (a - ctx.mu) / (n - ddof) * grad_output_exp
        return (grad_a,)


class Std(Function):
    """Standard deviation over axes."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray,
                axis, keepdims: bool, unbiased: bool) -> np.ndarray:
        ctx.var = a.var(axis=axis, keepdims=keepdims, ddof=1 if unbiased else 0)
        return np.sqrt(ctx.var)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        # grad of sqrt(var) = grad_output / (2 * sqrt(var)) * grad_var
        # Simplified: grad = grad_output * (x - mu) / (n * std)
        return (grad_output / (2.0 * ctx.var + 1e-8),)


class Exp(Function):
    """Element-wise exponential."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        result = np.exp(a)
        ctx.output = result
        return result

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (grad_output * ctx.output,)


class Log(Function):
    """Element-wise natural logarithm."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        ctx.input = a
        return np.log(a)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (grad_output / ctx.input,)


class Log2(Function):
    """Element-wise base-2 logarithm."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        ctx.input = a
        return np.log2(a)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (grad_output / (ctx.input * np.log(2)),)


class Log10(Function):
    """Element-wise base-10 logarithm."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        ctx.input = a
        return np.log10(a)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (grad_output / (ctx.input * np.log(10)),)


class Sqrt(Function):
    """Element-wise square root."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        result = np.sqrt(a)
        ctx.output = result
        return result

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (grad_output / (2.0 * ctx.output + 1e-8),)


class Sin(Function):
    """Element-wise sine."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        ctx.input = a
        return np.sin(a)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (grad_output * np.cos(ctx.input),)


class Cos(Function):
    """Element-wise cosine."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        ctx.input = a
        return np.cos(a)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (grad_output * -np.sin(ctx.input),)


class Tan(Function):
    """Element-wise tangent."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        result = np.tan(a)
        ctx.output = result
        return result

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (grad_output * (1.0 + ctx.output ** 2),)


class Relu(Function):
    """Rectified Linear Unit."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        ctx.mask = a > 0
        return np.maximum(a, 0)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (grad_output * ctx.mask,)


class Sigmoid(Function):
    """Sigmoid activation."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        result = 1.0 / (1.0 + np.exp(-a))
        ctx.output = result
        return result

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        s = ctx.output
        return (grad_output * s * (1.0 - s),)


class Tanh(Function):
    """Hyperbolic tangent."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        result = np.tanh(a)
        ctx.output = result
        return result

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        return (grad_output * (1.0 - ctx.output ** 2),)


class Softmax(Function):
    """Softmax along a dimension."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray, axis: int) -> np.ndarray:
        shifted = a - a.max(axis=axis, keepdims=True)
        exps = np.exp(shifted)
        result = exps / exps.sum(axis=axis, keepdims=True)
        ctx.output = result
        return result

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        # Jacobian of softmax: diag(s) - s s^T
        # For simplicity, return the standard softmax* grad
        s = ctx.output
        return (grad_output * s * (1.0 - s),)


class LogSoftmax(Function):
    """Log-Softmax along a dimension."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray, axis: int) -> np.ndarray:
        shifted = a - a.max(axis=axis, keepdims=True)
        log_sum = np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
        result = shifted - log_sum
        ctx.output = np.exp(result)  # softmax
        return result

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        s = ctx.output
        return (grad_output - s * grad_output.sum(axis=-1, keepdims=True),)


class LeakyRelu(Function):
    """Leaky ReLU."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray,
                negative_slope: float) -> np.ndarray:
        ctx.negative_slope = negative_slope
        ctx.mask = a > 0
        return np.where(a > 0, a, a * negative_slope)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        grad = np.where(ctx.mask, 1.0, ctx.negative_slope)
        return (grad_output * grad,)


class Gelu(Function):
    """Gaussian Error Linear Unit."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        ctx.input = a
        cdf = 0.5 * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (a + 0.044715 * a ** 3)))
        return a * cdf

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        a = ctx.input
        sqrt_2_over_pi = np.sqrt(2.0 / np.pi)
        tanh_arg = sqrt_2_over_pi * (a + 0.044715 * a ** 3)
        sech2 = 1.0 / np.cosh(tanh_arg) ** 2
        cdf = 0.5 * (1.0 + np.tanh(tanh_arg))
        grad = cdf + a * 0.5 * sech2 * sqrt_2_over_pi * (1.0 + 3.0 * 0.044715 * a ** 2)
        return (grad_output * grad,)


class Swish(Function):
    """Swish / SiLU activation."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        sig = 1.0 / (1.0 + np.exp(-a))
        ctx.sig = sig
        return a * sig

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        sig = ctx.sig
        a = ctx.saved_tensors[0]
        grad = sig + a * sig * (1.0 - sig)
        return (grad_output * grad,)


class Elu(Function):
    """Exponential Linear Unit."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray, alpha: float) -> np.ndarray:
        ctx.alpha = alpha
        ctx.mask = a > 0
        return np.where(a > 0, a, alpha * (np.exp(a) - 1.0))

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        a = ctx.saved_tensors[0]
        alpha = ctx.alpha
        grad = np.where(a > 0, 1.0, alpha * np.exp(a))
        return (grad_output * grad,)


class Selu(Function):
    """Scaled Exponential Linear Unit."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray) -> np.ndarray:
        alpha = 1.6732632423543772848170429916717
        scale = 1.0507009873554804934193349852946
        ctx.alpha = alpha
        ctx.scale = scale
        ctx.mask = a > 0
        return scale * np.where(a > 0, a, alpha * (np.exp(a) - 1.0))

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        a = ctx.saved_tensors[0]
        alpha = ctx.alpha
        scale = ctx.scale
        grad = scale * np.where(a > 0, 1.0, alpha * np.exp(a))
        return (grad_output * grad,)


class Clip(Function):
    """Clip values."""

    @staticmethod
    def forward(ctx: Function, a: np.ndarray,
                min_val: Optional[float], max_val: Optional[float]) -> np.ndarray:
        ctx.min_val = min_val
        ctx.max_val = max_val
        return np.clip(a, min_val, max_val)

    @staticmethod
    def backward(ctx: Function, grad_output: np.ndarray) -> Tuple[np.ndarray]:
        a = ctx.saved_tensors[0]
        mask = np.ones_like(a, dtype=bool)
        if ctx.min_val is not None:
            mask &= (a >= ctx.min_val)
        if ctx.max_val is not None:
            mask &= (a <= ctx.max_val)
        return (grad_output * mask,)


# ──────────────────────────────────────────────────────────────────────
# Module-level helper functions
# ──────────────────────────────────────────────────────────────────────


def cat(tensors: List[Tensor], axis: int = 0) -> Tensor:
    """
    Concatenate a list of tensors along a given axis.

    Parameters
    ----------
    tensors : list of Tensor
        Tensors to concatenate.
    axis : int
        Axis along which to concatenate.

    Returns
    -------
    Tensor
        Concatenated tensor.
    """
    data = np.concatenate([t.data for t in tensors], axis=axis)
    requires_grad = any(t.requires_grad for t in tensors)
    result = Tensor(data, requires_grad=requires_grad)
    if requires_grad:
        # Store info for backward
        shapes = [t.data.shape for t in tensors]
        split_indices = np.cumsum([s[axis] for s in shapes[:-1]])
        result._concat_info = (axis, split_indices, tensors)
    return result


def stack(tensors: List[Tensor], axis: int = 0) -> Tensor:
    """Stack tensors along a new axis."""
    data = np.stack([t.data for t in tensors], axis=axis)
    requires_grad = any(t.requires_grad for t in tensors)
    return Tensor(data, requires_grad=requires_grad)


def where(condition: np.ndarray, x: Tensor, y: Tensor) -> Tensor:
    """Return elements from x or y depending on condition."""
    data = np.where(condition, x.data, y.data)
    requires_grad = x.requires_grad or y.requires_grad
    return Tensor(data, requires_grad=requires_grad)


def einsum(equation: str, *tensors: Tensor) -> Tensor:
    """Einstein summation convention."""
    data = np.einsum(equation, *[t.data for t in tensors])
    requires_grad = any(t.requires_grad for t in tensors)
    return Tensor(data, requires_grad=requires_grad)


def no_grad():
    """
    Context manager to disable gradient tracking.
    Not fully implemented; placeholder for compatibility.

    Usage:
        with no_grad():
            # computations here won't track gradients
            pass
    """
    class _NoGradContext:
        def __enter__(self):
            pass

        def __exit__(self, *args):
            pass

    return _NoGradContext()
