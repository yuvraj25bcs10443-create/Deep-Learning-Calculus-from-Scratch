"""Unit and convergence tests for reverse-mode autograd and neural network modules."""

import numpy as np

from autograd_engine.nn import MLP, SGD
from autograd_engine.tensor import Tensor, cross_entropy_logits
from autograd_engine.train_benchmark import finite_difference_grad_check, run_benchmark


def test_broadcast_and_matmul_gradients():
    x = Tensor([[1.0, 2.0], [3.0, -1.0]])
    w = Tensor([[0.5, -1.0], [2.0, 1.5]])
    b = Tensor([[0.25, -0.5]])
    out = ((x @ w + b).relu()).sum()
    out.backward()
    assert x.grad.shape == x.shape
    assert w.grad.shape == w.shape
    assert b.grad.shape == b.shape


def test_finite_difference_gradient_check_passes():
    err = finite_difference_grad_check(eps=1e-6)
    assert err < 1e-6


def test_sgd_reduces_loss():
    model = MLP([2, 8, 2], activation="relu", seed=1)
    opt = SGD(model.parameters(), lr=0.05)
    x = Tensor(np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]]), requires_grad=False)
    y = np.array([0, 0, 1, 1])
    l0 = float(cross_entropy_logits(model(x), y).data)
    for _ in range(40):
        model.zero_grad()
        loss = cross_entropy_logits(model(x), y)
        loss.backward()
        opt.step()
    l1 = float(cross_entropy_logits(model(x), y).data)
    assert l1 < l0


def test_two_moons_convergence_benchmark():
    metrics = run_benchmark()
    assert metrics["max_relative_grad_check_error"] < 1e-6
    assert metrics["test_accuracy"] >= 0.95
