# Deep Learning & Calculus from Scratch (`autograd_engine`)

[![CI](https://github.com/yuvraj25bcs10443-create/Deep-Learning-Calculus-from-Scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/yuvraj25bcs10443-create/Deep-Learning-Calculus-from-Scratch/actions/workflows/ci.yml)

Vectorized `NumPy` reverse-mode automatic differentiation `Tensor` engine, neural network layers (`Linear`, `LayerNorm`, `MLP`), `AdamW` / `SGD` optimizers, and numerically stable `cross_entropy_logits` built from first principles.

## Verified Benchmark
| Metric | Result |
| :--- | :--- |
| Central Finite-Difference Grad-Check Error | `6.35e-07` (max relative error) |
| Two-Moons MLP (`818` params, `140` epochs, `AdamW`) | Loss `1.7239` $\rightarrow$ `0.0262` |
| Train / Test Accuracy | `98.33%` / `100.0%` |

## Quickstart
```bash
pip install -r requirements.txt
pytest -v
PYTHONPATH=src python -m autograd_engine.train_benchmark
```
