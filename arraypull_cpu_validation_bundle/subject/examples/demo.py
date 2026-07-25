"""A focused tour of protocol-first reverse-mode AD."""

import numpy as np

from eml_autograd import Tensor, grad, jacrev, value_and_grad, vjp
from eml_autograd import eml as E


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


section("1. A fused EML primitive and its direct VJP")
x = Tensor(0.7)
y = Tensor(2.7)
z = E.eml(x, y)
z.backward()
print(f"value = {z.item():+.8f}")
print(f"dx    = {x.grad.item():+.8f}  (exp(0.7))")
print(f"dy    = {y.grad.item():+.8f}  (-1/2.7)")
print(f"active graph nodes: fused={z.graph_size()}, "
      f"decomposed={E.eml_decomposed(Tensor(0.7), Tensor(2.7)).graph_size()}")


section("2. Existing NumPy code; one AD-specific line")


def objective(q):
    return np.mean(np.sin(q) * np.exp(-q*q) + np.log(q*q + 2.0))


q = np.linspace(-1.0, 1.0, 8)
d_objective = grad(objective)  # one line introduces differentiation
value, dq = value_and_grad(objective)(q)
print(f"objective(q) = {float(value):.8f}")
print("gradient     =", np.array2string(dq, precision=6))
print("same via grad:", np.allclose(dq, d_objective(q)))


section("3. Reverse mode as a reusable linear pullback")
out, pullback = vjp(lambda t: np.sin(t) * t, q)
seed_a = np.ones_like(out)
seed_b = np.linspace(-1.0, 1.0, out.size)
print("VJP with all-ones seed =", np.array2string(pullback(seed_a), precision=6))
print("VJP with ramp seed     =", np.array2string(pullback(seed_b), precision=6))
print("dense Jacobian shape   =", jacrev(lambda t: np.sin(t))(q).shape)


section("4. Literal EML-and-1 identity")
p = Tensor(1.3)
log_p = E.pure_ln(p)
log_p.backward()
print(f"pure EML log value = {log_p.item():.12f}")
print(f"pure EML log grad  = {p.grad.item():.12f}")

print("\nDone. NumPy only; no GPU and no external autodiff package.")
