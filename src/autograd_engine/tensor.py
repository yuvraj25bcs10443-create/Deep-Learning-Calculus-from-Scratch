"""Reverse-mode automatic differentiation Tensor engine over NumPy arrays."""

from __future__ import annotations

from typing import Callable, Iterable, Optional

import numpy as np


def _unbroadcast(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Sum out broadcasted dimensions so gradient matches target_shape."""
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    for axis, dim in enumerate(target_shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    """N-dimensional array supporting reverse-mode automatic differentiation."""

    def __init__(
        self,
        data: np.ndarray | list | float | int,
        _children: Iterable["Tensor"] = (),
        _op: str = "",
        requires_grad: bool = True,
    ) -> None:
        arr = np.asarray(data, dtype=np.float64)
        self.data: np.ndarray = arr
        self.grad: np.ndarray = np.zeros_like(arr, dtype=np.float64)
        self.requires_grad = requires_grad
        self._backward: Callable[[], None] = lambda: None
        self._prev: set[Tensor] = set(_children)
        self._op = _op

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def zero_grad(self) -> None:
        self.grad.fill(0.0)

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, op={self._op!r})"

    @staticmethod
    def _ensure(other: "Tensor | float | int | np.ndarray") -> "Tensor":
        return other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)

    def __add__(self, other: "Tensor | float | int | np.ndarray") -> "Tensor":
        other_t = self._ensure(other)
        out = Tensor(self.data + other_t.data, (self, other_t), "+")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += _unbroadcast(out.grad, self.shape)
            if other_t.requires_grad:
                other_t.grad += _unbroadcast(out.grad, other_t.shape)

        out._backward = _backward
        return out

    def __radd__(self, other: "Tensor | float | int | np.ndarray") -> "Tensor":
        return self + other

    def __neg__(self) -> "Tensor":
        return self * -1.0

    def __sub__(self, other: "Tensor | float | int | np.ndarray") -> "Tensor":
        return self + (-self._ensure(other))

    def __rsub__(self, other: "Tensor | float | int | np.ndarray") -> "Tensor":
        return self._ensure(other) - self

    def __mul__(self, other: "Tensor | float | int | np.ndarray") -> "Tensor":
        other_t = self._ensure(other)
        out = Tensor(self.data * other_t.data, (self, other_t), "*")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += _unbroadcast(other_t.data * out.grad, self.shape)
            if other_t.requires_grad:
                other_t.grad += _unbroadcast(self.data * out.grad, other_t.shape)

        out._backward = _backward
        return out

    def __rmul__(self, other: "Tensor | float | int | np.ndarray") -> "Tensor":
        return self * other

    def __truediv__(self, other: "Tensor | float | int | np.ndarray") -> "Tensor":
        other_t = self._ensure(other)
        return self * (other_t ** -1.0)

    def __pow__(self, power: float | int) -> "Tensor":
        out = Tensor(self.data ** power, (self,), f"**{power}")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += (power * (self.data ** (power - 1.0))) * out.grad

        out._backward = _backward
        return out

    def __matmul__(self, other: "Tensor") -> "Tensor":
        other_t = self._ensure(other)
        out = Tensor(self.data @ other_t.data, (self, other_t), "@")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.grad @ other_t.data.T
            if other_t.requires_grad:
                other_t.grad += self.data.T @ out.grad

        out._backward = _backward
        return out

    def sum(self, axis: Optional[int | tuple[int, ...]] = None, keepdims: bool = False) -> "Tensor":
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward() -> None:
            if self.requires_grad:
                grad = out.grad
                if axis is not None and not keepdims:
                    axes = (axis,) if isinstance(axis, int) else axis
                    for ax in sorted(axes):
                        grad = np.expand_dims(grad, axis=ax)
                self.grad += np.broadcast_to(grad, self.shape)

        out._backward = _backward
        return out

    def mean(self, axis: Optional[int | tuple[int, ...]] = None, keepdims: bool = False) -> "Tensor":
        denom = self.data.size if axis is None else (
            self.data.shape[axis] if isinstance(axis, int) else int(np.prod([self.data.shape[a] for a in axis]))
        )
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / denom)

    def relu(self) -> "Tensor":
        out = Tensor(np.maximum(0.0, self.data), (self,), "relu")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += (self.data > 0.0) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> "Tensor":
        t = np.tanh(self.data)
        out = Tensor(t, (self,), "tanh")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += (1.0 - t ** 2) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self) -> "Tensor":
        s = 1.0 / (1.0 + np.exp(-np.clip(self.data, -50.0, 50.0)))
        out = Tensor(s, (self,), "sigmoid")

        def _backward() -> None:
            if self.requires_grad:
                self.grad += (s * (1.0 - s)) * out.grad

        out._backward = _backward
        return out

    def backward(self) -> None:
        topo: list[Tensor] = []
        visited: set[Tensor] = set()

        def _build(node: Tensor) -> None:
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                    _build(child)
                topo.append(node)

        _build(self)
        self.grad = np.ones_like(self.data, dtype=np.float64)
        for node in reversed(topo):
            node._backward()


def cross_entropy_logits(logits: Tensor, targets: np.ndarray | list[int]) -> Tensor:
    """Numerically stable mean cross-entropy loss from unnormalized logits (N, C)."""
    y = np.asarray(targets, dtype=np.int64)
    n = logits.data.shape[0]
    shifted = logits.data - np.max(logits.data, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    probs = exp_x / np.sum(exp_x, axis=1, keepdims=True)
    nll = -np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0))
    loss = Tensor(float(np.mean(nll)), (logits,), "cross_entropy")

    def _backward() -> None:
        if logits.requires_grad:
            grad = probs.copy()
            grad[np.arange(n), y] -= 1.0
            grad /= n
            logits.grad += grad * loss.grad

    loss._backward = _backward
    return loss
