# EML-Autograd 0.2

**Protocol-first reverse-mode automatic differentiation for ordinary NumPy
programs**, with a fused implementation of

\[
\operatorname{eml}(x,y)=\exp(x)-\log(y).
\]

Author of the accompanying paper: **Subhransu S. Bhattacharjee**.

The project is intentionally small: Python, NumPy, one dynamic reverse tape, and
no GPU or external autodiff dependency. Neural-network helpers remain for
compatibility, but the core is designed as a general scientific-computing
component.

## The one-line path from NumPy to derivatives

Write a normal NumPy function:

```python
import numpy as np
from eml_autograd import grad


def objective(x):
    return np.mean(np.sin(x) * np.exp(-x*x) + np.log(x*x + 2.0))


d_objective = grad(objective)        # the only AD-specific line
print(d_objective(np.linspace(-1, 1, 8)))
```

The function itself is unchanged. `Tensor` implements NumPy's
`__array_ufunc__` and `__array_function__` protocols, so supported NumPy calls
dispatch into the tape automatically. The current differentiable surface covers
**24 ufuncs** and **14 high-level functions**, including arithmetic, exp/log,
trigonometric functions, reductions, reshaping, concatenation, broadcasting,
branch selection, clipping, matrix products, and Euclidean norms.

The same core exposes function transforms:

```python
from eml_autograd import value_and_grad, vjp, jacrev

value, dx = value_and_grad(objective)(x)
y, pullback = vjp(lambda z: np.sin(z) * z, x)
J = jacrev(lambda z: np.sin(z))(x)
```

## What is optimized internally

1. **Activity-pruned tape.** Constants and inactive arguments do not become
   reverse-graph parents.
2. **Fused EML VJP.** EML is one node with the direct pullback
   \(\bar x\mathrel{+}=\bar z e^x\),
   \(\bar y\mathrel{+}=-\bar z/y\), rather than a graph of exp, log, negation,
   and addition.
3. **Reusable pullbacks.** `vjp` traces once and can apply many cotangents to
   the retained linearization.
4. **Iterative reverse traversal.** Deep tapes are not limited by Python's
   recursion depth.
5. **Stable kernels.** `tanh`, sigmoid, softplus, `logaddexp`, `expm1`, and
   `log1p` use stable primal and VJP formulas.
6. **Extensible primitives.** A NumPy-style external ufunc can join the tape in
   one registration statement:

```python
my_op = register_primitive(my_ufunc, my_vjp)
```

## EML: computational primitive and symbolic normal form

The implementation distinguishes two concerns that should not be conflated:

- `eml(x, y)` is a **fused numerical primitive** for efficient execution.
- `pure_exp`, `pure_ln`, and `pure_identity` are literal EML-and-1 expression
  trees used to verify the mathematical construction.
- Stable direct kernels are used when they are a better numerical
  implementation. The project does **not** claim that every fast kernel is
  evaluated as a literal pure-EML tree.

For example,

```python
from eml_autograd import Tensor
from eml_autograd import eml as E

x = Tensor(1.3)
y = E.pure_ln(x)       # eml(1, eml(eml(1, x), 1))
y.backward()
print(y.data, x.grad)  # log(1.3), 1/1.3
```

## Reproducible results

A representative run of the AD-focused harness passes **641/641** cases. It
checks unchanged NumPy functions, broadcasting and shape transformations,
reusable VJPs, fused/decomposed EML equivalence, external primitive
registration, and a 10,000-step tape. On the audit machine:

- largest protocol directional-derivative error: below \(2.5\times10^{-10}\);
- fused EML: 3 active nodes instead of 6 for one call;
- 64-level EML chain: 131 nodes instead of 323, a 59.4% reduction;
- paired forward-plus-reverse benchmark: approximately 1.8-1.9x faster;
- one retained pullback applied to 64 cotangents: approximately 3.5x faster
  than retracing each time;
- 10,000 affine steps / 20,001 active nodes differentiate without recursion
  failure.

The earlier end-to-end problem bank is retained as a compatibility suite and
still passes 360/360 on seed 0.

## Run

```bash
cd eml_revised_repo
PYTHONPATH=. python -m tests.test_engine
PYTHONPATH=. python -m tests.test_interop
PYTHONPATH=. python -m tests.robustness_benchmark
PYTHONPATH=. python -m tests.fundamental_benchmark
PYTHONPATH=. python -m problems.problem_bank
```

Optional editable installation:

```bash
python -m pip install -e .
```

## Repository map

| Path | Role |
|---|---|
| `eml_autograd/engine.py` | Dynamic reverse tape, NumPy dispatch, fused EML, primitive extension API |
| `eml_autograd/transforms.py` | `grad`, `value_and_grad`, `vjp`, `jacrev` |
| `eml_autograd/eml.py` | Fused EML, decomposed reference, literal pure-EML identities |
| `tests/fundamental_benchmark.py` | AD-focused correctness and optimization metrics |
| `tests/robustness_benchmark.py` | Edge cases absent from the original benchmark |
| `paper/paper.tex` | Short paper by Subhransu S. Bhattacharjee |

## Scope

This is a compact research implementation, not a complete replacement for
NumPy, JAX, PyTorch, or compiler-level AD. Unsupported NumPy functions return
`NotImplemented`; coercive calls such as `np.asarray` can intentionally leave
the differentiable type. The engine is first-order, real-valued, CPU-only, and
uses dense gradients.

## Reference

A. Odrzywołek, *All elementary functions from a single binary operator*,
arXiv:2603.21852, 2026.
