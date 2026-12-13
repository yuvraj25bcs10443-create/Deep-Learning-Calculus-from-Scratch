# Vectorized Autograd & Neural Network Engine (`micrograd-autograd-engine`)

Reverse-mode automatic differentiation `Tensor` engine, neural network layers (`Linear`, `LayerNorm`, `MLP`), `AdamW` / `SGD` optimizers, and numerically stable `cross_entropy_logits` built from scratch in `NumPy`.

## Highlights
- **Broadcasting-Aware Backpropagation:** Handles arbitrary NumPy broadcasting via `_unbroadcast` gradient reduction.
- **Finite-Difference Verification:** Central-difference gradient check across `Linear`, `LayerNorm`, `tanh`, and cross-entropy achieves `< 1e-6` max relative error.
- **Non-Linear Convergence:** Trains a 3-layer MLP with `AdamW` on `make_moons` classification.

## Quickstart

```bash
pytest -v
PYTHONPATH=src python -m autograd_engine.train_benchmark
```
