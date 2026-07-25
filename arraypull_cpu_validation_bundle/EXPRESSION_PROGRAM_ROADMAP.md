# ArrayPull Expression Program Roadmap

Status: MVP direction, not a GPU establishment claim.

## Product Boundary

ArrayPull should be developed as a compiler for differentiable expression
programs, not as an invisible backend for arbitrary PyTorch graphs.

The fast path is:

```text
static expression topology
    -> fused value / VJP / JVP / parameter-gradient kernels
    -> repeated direct runtime calls
```

The current GPU redesign result supports this boundary. Direct whole-tree
Triton kernels beat Inductor on synthetic balanced EML trees, while the
post-hoc `torch.compile(..., backend="arraypull")` integration loses after
custom-op/AOT overhead. The backend should therefore be treated as an analyzer
and compatibility path until measured integration overhead is fixed.

## New MVP API

The initial executable API is deliberately narrow:

```python
import arraypull as ap

program = ap.compile_expression(
    "balanced_eml:5",
    inputs=("x",),
    device="cuda",
    memory_policy="save_all",
)

value = program.evaluate(leaves)
value, grad = program.value_and_grad(leaves)
value, pullback = program.vjp(leaves)
grad, _ = pullback(cotangent)
```

For same-signature expression populations:

```python
forest = ap.ExpressionForest.from_eml(
    depth=5,
    leaf_types=leaf_types,
    leaf_indices=leaf_indices,
    parameters=initial_parameters,
)

losses, parameter_gradients = ap.score_and_grad(forest, X, target)
result = forest.fit(X, target, steps=100)

refiner = ap.ConstantRefiner(method="auto", max_steps=16)
refined = refiner.fit(expressions=forest, X=X, y=target)
```

The MVP supports balanced EML trees. The compact forest path now has
per-expression trainable parameter slots and a direct CUDA MSE/gradient scorer
for tested depth<=5 cases. It also has a first constant-refinement primitive:
depth-1 compact EML normal equations use a direct Triton fused partial/reduce
path, and batched Levenberg-Marquardt fits up to eight parameter slots through
`ConstantRefiner`. Native mixed-operator IR, native lowering, full structural
search, large-scale symbolic-regression protocols, KeOps comparisons, and
SymPy/SciPy frontends are next-stage work.

## Why Expression Forests

A single small expression often provides too little parallel work for a GPU
product. A useful accelerator workload is a forest of expressions evaluated
over many samples, where ArrayPull can fuse:

- expression evaluation;
- residual/loss computation;
- pullback execution;
- gradient reduction;
- population-level batching.

This targets symbolic regression, inverse problems, nonlinear least squares,
parameter calibration, differentiable residual formulas, and scientific
likelihoods.

EvoGP is a relevant baseline because it highlights GPU challenges in tree-based
genetic programming, including tree encoding, structural heterogeneity, and
limited fitness-evaluation parallelism. Its stated design uses tensorized tree
encoding and population/data parallelism. ArrayPull should not duplicate that
work; the differentiator should be generated forward and pullback kernels for
expression populations with trainable constants and reusable derivatives.

Reference: <https://arxiv.org/html/2501.17168v3>

## Three Execution Layers

Layer A: direct runtime.

- `ExpressionProgram.evaluate`
- `ExpressionProgram.value_and_grad`
- `ExpressionProgram.vjp`
- `ExpressionProgram.jvp`
- `ExpressionForest.mse_and_grad`
- `ExpressionForest.normal_equations`
- `arraypull.score_and_grad`
- `arraypull.ConstantRefiner`
- `arraypull.refine_constants`
- `ExpressionForest.fit`

This is the performance product. It should call direct whole-tree or chunked
Triton kernels without requiring `torch.compile` or PyTorch autograd to
orchestrate the hot pullback path.

Layer B: explicit PyTorch operator.

- `arraypull.integrations.pytorch.tree_fold(leaves, spec)`
- registered custom ops with fake/meta, autograd, vmap, and opcheck coverage.

The PyTorch user-defined Triton-kernel tutorial documents the relevant
mechanisms: `torch.library.triton_op`, `torch.library.wrap_triton`,
`register_autograd`, and compatibility with `torch.compile` and AOTInductor.
It also recommends registered autograd formulas over `torch.autograd.Function`
for composability.

Reference:
<https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html>

Layer C: optional graph discovery.

- `arraypull.inspect(fn, example_inputs)` should report matched expression
  regions, predicted direct-kernel speedups, profitability decisions, and an
  explicit replacement suggestion.
- Automatic rewriting should remain disabled unless the integrated path is
  proven profitable.

PyTorch's `foreach_map` tutorial is a useful example of exposing semantic
horizontal-fusion structure explicitly rather than hoping a compiler recovers
all structure after expansion.

Reference: <https://docs.pytorch.org/tutorials/recipes/foreach_map.html>

PyTorch's pattern-fusion tutorial documents registered pattern replacement in
Inductor; a future upstream path should be a generic semantic tree/expression
operator or lowering, not an EML-specific backend.

Reference:
<https://docs.pytorch.org/tutorials/intermediate/torch_compile_conv_bn_fuser.html>

## IR Direction

The target IR should preserve topology before it becomes an expanded FX graph:

```python
@dataclass(frozen=True)
class ExpressionIR:
    opcodes: Tensor
    lhs: Tensor
    rhs: Tensor
    leaf_sources: Tensor
    parameter_slots: Tensor
    root: int
    topology_hash: str
    domain_contracts: tuple
```

Forest kernels should group expressions by:

```text
(topology_hash, operator_sequence, number_of_leaves, parameter_layout, dtype, device_architecture)
```

## Useful Next Gate

The next version should not be judged by another isolated depth-5 row. The
immediate gate is whether the constant refiner improves time to a correct
equation or fitted formula. It should pass:

- direct API runtime no worse than 1.10x raw direct kernel runtime;
- at least two nontrivial expression-forest workloads with either 1.5x speedup
  over the best compiled baseline or 30% lower peak memory;
- time-to-target-error or time-to-fitted-parameters improvement;
- compilation amortization below the repeated-evaluation count used by the
  target workload;
- native-vs-EML lowering ablations for EML, add, multiply, logaddexp,
  affine-plus-sigmoid, and mixed expression trees.

## Current MVP Measurement

Artifact:

`gpu/results/raw/expression_program_overhead_20260724T185047Z-expression_program_overhead.json`

Depth 5, batch 256:

- raw direct value-and-grad median: 0.0541 ms;
- `ExpressionProgram.value_and_grad` median: 0.0590 ms;
- raw/program ratio: 0.917x, meaning wrapper overhead is about 9.1%.

This passes the direct API preservation target for the narrow balanced-EML MVP.
It does not establish expression-forest usefulness or final GPU establishment.

## ConstantRefiner Measurement

Report:

`CONSTANT_REFINEMENT_REPORT.md`

Principal artifact:

`gpu/results/raw/constant_refinement_20260724T200741Z-constant_refinement.json`

The controlled full grid used 2,048 expressions, sample counts 128/512/2,048,
1/2/4/8 constants, noiseless/1%/5% targets, 10 seeds, and 12 refinement steps.
Across the 36 rows, ArrayPull LM and `auto` reached median success rate 1.0;
ArrayPull Adam and PyTorch Adam reached median success rate 0.132 under the
same step budget. For the representative noiseless 512-sample/4-constant row,
ArrayPull LM refined about 208,128 successful expressions per second and
reached median final loss 2.84e-14.

This is a controlled constant-refinement result. It does not yet show that
ArrayPull improves symbolic-regression exact recovery, held-out
generalization, or time to a scientifically correct equation.

## Product Language

Product descriptor:

```text
ArrayPull: a compiler for differentiable expression programs.
```

Tagline:

```text
Compile formulas and their pullbacks into fused kernels.
```

Paper thesis:

```text
Static expression topology permits joint compilation of forward evaluation,
reverse-mode pullbacks, and reduction structure. Whole-tree GPU kernels
demonstrate that this structure can outperform levelwise tensor compilation,
while transparent post-hoc backend rewriting introduces enough integration
overhead to erase the gain. An explicit expression-program abstraction
preserves the optimization and enables batched equation discovery and
numerical optimization workloads.
```
