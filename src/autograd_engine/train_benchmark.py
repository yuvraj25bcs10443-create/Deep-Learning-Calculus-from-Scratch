"""Gradient verification and two-moons classification benchmark for the autograd engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from .nn import MLP, AdamW
from .tensor import Tensor, cross_entropy_logits


def finite_difference_grad_check(eps: float = 1e-6) -> float:
    """Compare analytical autograd gradients vs. central finite differences on MLP + LayerNorm."""
    rng = np.random.default_rng(7)
    x = Tensor(rng.normal(size=(5, 3)), requires_grad=False)
    y = np.array([0, 1, 0, 1, 1])
    model = MLP([3, 4, 2], activation="tanh", seed=11)

    loss = cross_entropy_logits(model(x), y)
    loss.backward()

    max_rel_err = 0.0
    for param in model.parameters():
        analytical = param.grad.copy()
        it = np.nditer(param.data, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = float(param.data[idx])

            param.data[idx] = orig + eps
            loss_plus = float(cross_entropy_logits(model(x), y).data)
            param.data[idx] = orig - eps
            loss_minus = float(cross_entropy_logits(model(x), y).data)
            param.data[idx] = orig

            numerical = (loss_plus - loss_minus) / (2.0 * eps)
            denom = max(1e-8, abs(analytical[idx]) + abs(numerical))
            rel_err = abs(analytical[idx] - numerical) / denom
            max_rel_err = max(max_rel_err, float(rel_err))
            it.iternext()
    return max_rel_err


def run_benchmark() -> dict[str, Any]:
    """Run numerical gradient check and train an MLP with AdamW on non-linear make_moons data."""
    max_grad_err = finite_difference_grad_check()

    x_all, y_all = make_moons(n_samples=320, noise=0.14, random_state=42)
    x_train, x_test, y_train, y_test = train_test_split(
        x_all, y_all, test_size=0.25, stratify=y_all, random_state=42
    )

    model = MLP([2, 24, 24, 2], activation="tanh", seed=42)
    opt = AdamW(model.parameters(), lr=0.03, weight_decay=1e-4)

    x_tr_t = Tensor(x_train, requires_grad=False)
    x_te_t = Tensor(x_test, requires_grad=False)

    initial_loss = None
    final_loss = None
    for epoch in range(1, 141):
        model.zero_grad()
        logits = model(x_tr_t)
        loss = cross_entropy_logits(logits, y_train)
        if epoch == 1:
            initial_loss = float(loss.data)
        loss.backward()
        opt.step()
        final_loss = float(loss.data)

    train_preds = np.argmax(model(x_tr_t).data, axis=1)
    test_preds = np.argmax(model(x_te_t).data, axis=1)
    train_acc = float(np.mean(train_preds == y_train))
    test_acc = float(np.mean(test_preds == y_test))

    return {
        "max_relative_grad_check_error": round(max_grad_err, 9),
        "param_count": int(sum(p.data.size for p in model.parameters())),
        "epochs": 140,
        "initial_loss": round(initial_loss or 0.0, 4),
        "final_loss": round(final_loss or 0.0, 4),
        "train_accuracy": round(train_acc, 4),
        "test_accuracy": round(test_acc, 4),
    }


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
    out_path = Path(__file__).resolve().parents[2] / "benchmark_results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
