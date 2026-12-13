"""Neural network modules and optimizers built on Tensor autograd."""

from __future__ import annotations

import numpy as np

from .tensor import Tensor


class Module:
    """Base neural network module."""

    def parameters(self) -> list[Tensor]:
        return []

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()


class Linear(Module):
    """Fully-connected affine layer y = x @ W + b."""

    def __init__(self, in_features: int, out_features: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / in_features)
        self.weight = Tensor(rng.normal(0.0, scale, size=(in_features, out_features)))
        self.bias = Tensor(np.zeros((1, out_features)))

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias

    def parameters(self) -> list[Tensor]:
        return [self.weight, self.bias]


class LayerNorm(Module):
    """Per-sample feature normalization with learnable affine scale and shift."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        self.eps = eps
        self.gamma = Tensor(np.ones((1, dim)))
        self.beta = Tensor(np.zeros((1, dim)))

    def __call__(self, x: Tensor) -> Tensor:
        mean = x.mean(axis=-1, keepdims=True)
        diff = x - mean
        var = (diff ** 2).mean(axis=-1, keepdims=True)
        norm = diff * ((var + self.eps) ** -0.5)
        return norm * self.gamma + self.beta

    def parameters(self) -> list[Tensor]:
        return [self.gamma, self.beta]


class MLP(Module):
    """Multi-layer perceptron with LayerNorm and configurable hidden activations."""

    def __init__(self, dims: list[int], activation: str = "tanh", seed: int = 42) -> None:
        self.layers: list[Linear] = []
        self.norms: list[LayerNorm] = []
        self.activation = activation
        for i in range(len(dims) - 1):
            self.layers.append(Linear(dims[i], dims[i + 1], seed=seed + i))
            if i < len(dims) - 2:
                self.norms.append(LayerNorm(dims[i + 1]))

    def __call__(self, x: Tensor) -> Tensor:
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:
                h = self.norms[i](h)
                h = h.relu() if self.activation == "relu" else h.tanh()
        return h

    def parameters(self) -> list[Tensor]:
        params: list[Tensor] = []
        for layer in self.layers:
            params.extend(layer.parameters())
        for norm in self.norms:
            params.extend(norm.parameters())
        return params


class SGD:
    """Stochastic gradient descent with momentum."""

    def __init__(self, params: list[Tensor], lr: float = 0.05, momentum: float = 0.9) -> None:
        self.params = params
        self.lr = lr
        self.momentum = momentum
        self.vel = [np.zeros_like(p.data) for p in params]

    def step(self) -> None:
        for idx, p in enumerate(self.params):
            self.vel[idx] = self.momentum * self.vel[idx] + p.grad
            p.data -= self.lr * self.vel[idx]


class AdamW:
    """AdamW optimizer with decoupled weight decay."""

    def __init__(
        self,
        params: list[Tensor],
        lr: float = 0.02,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
    ) -> None:
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]

    def step(self) -> None:
        self.t += 1
        for idx, p in enumerate(self.params):
            p.data *= 1.0 - self.lr * self.weight_decay
            self.m[idx] = self.b1 * self.m[idx] + (1.0 - self.b1) * p.grad
            self.v[idx] = self.b2 * self.v[idx] + (1.0 - self.b2) * (p.grad ** 2)
            m_hat = self.m[idx] / (1.0 - self.b1 ** self.t)
            v_hat = self.v[idx] / (1.0 - self.b2 ** self.t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
