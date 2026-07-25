> **Historical synthesis note.** This memo predates the controlled live-search
> run and is retained to document how the research identity was consolidated.
> Its “not yet established” and “remaining question” statements describe that
> earlier checkpoint. Use `PAPER_STORY.md`, `LIVE_SEARCH_REPORT.md`, and
> `RESUMPTION_POINT.md` for the current claim boundary.
>
> The project later adopted the name **CurvSift**. This historical memo retains
> **ArrayPull** as the name used at the time; current documents reserve it for
> the fused implementation/backend.

You are right. **We let the engineering history become the research story.** The CPU library, PyTorch backend, Triton kernels, expression API, constant refiner, and ranking experiments should not appear as six separate contributions.

They are one **falsification chain** that progressively revealed the actual idea.

# The consolidated story

> **EML provides a maximally regular expression language. ArrayPull exploits that regularity to compile formula evaluation, differentiation, and least-squares reduction together. The resulting fused Gauss–Newton statistics can evaluate how well large populations of candidate formulas could fit after refinement—without materializing population Jacobians—and this substantially improves candidate ranking.**

That is the story.

Everything else is either:

* supporting evidence;
* an engineering route that failed;
* or an application of this central mechanism.

---

# 1. What is the EML idea?

The mathematical primitive is

[
\operatorname{eml}(x,y)=\exp(x)-\log(y),
]

with local derivatives

[
\frac{\partial \operatorname{eml}}{\partial x}=\exp(x),
\qquad
\frac{\partial \operatorname{eml}}{\partial y}=-\frac1y.
]

Together with the constant (1), EML is claimed to be functionally complete for the scientific-calculator family. Therefore, elementary formulas can be represented as binary trees whose internal nodes are all the **same operator**. 

The important computational consequence is **not**:

> EML arithmetic is inherently cheaper than addition, multiplication, sine, or other native operations.

It plainly is not; `exp` and `log` are expensive, and the current fast implementation itself uses native `log`, addition, multiplication, and other operations rather than literally lowering everything to EML. 

The useful consequence is:

> **EML turns expression computation into a highly regular program family.**

For a fixed EML tree signature:

* every internal node has the same forward rule;
* every internal node has the same derivative rule;
* topology can often be implicit;
* many programs can share one executable;
* whole levels or whole trees can be fused;
* forward values and parameter derivatives can be generated together.

So **EML is the structural seed**, not the final performance claim.

---

# 2. The project has followed one coherent trajectory

```text
EML functional completeness
        ↓
homogeneous expression trees
        ↓
whole-tree forward and pullback fusion
        ↓
direct expression-program runtime
        ↓
population-level loss and derivative reduction
        ↓
fused F, Jᵀr, and JᵀJ
        ↓
Gauss–Newton lookahead for candidate ranking
```

## Stage 1 — Establish that the representation is differentiable

The original NumPy autograd engine, problem bank, identities, symbolic recovery, JVP/VJP checks, and 722/722 validation campaign established mathematical and implementation correctness. They are useful artifact evidence, but **not the main scientific result**. 

## Stage 2 — Test whether homogeneous structure permits fusion

The CPU results showed that repeated EML trees could be levelized and fused. This revealed that the main gain came from structural regularity and dispatch compression, not from EML arithmetic itself.

On GPU, the decisive controlled result was:

* depth-5 direct whole-tree Triton: **1.964× over levelwise Inductor**;
* 95% interval: **[1.904, 2.080]**;
* EML-specific launch structure reduced from approximately **15 launches to 2**;
* direct chunked execution also won;
* but the forced `torch.compile(..., backend="arraypull")` path achieved only **0.810×**, meaning it was slower than Inductor. 

That experiment established:

> **Whole-tree fusion works, but a separate transparent PyTorch backend is the wrong execution boundary.**

## Stage 3 — Preserve the structure explicitly

The project therefore moved to `ExpressionProgram` rather than trying to rediscover the structure from FX graphs.

The direct public API remained within approximately **9.1% of the raw Triton kernel**, validating that a usable explicit abstraction need not destroy the performance advantage. 

## Stage 4 — Fuse the scientific reduction

The next advance was not merely returning formula values or gradients. It was directly accumulating the quantities required by nonlinear least squares.

For program (p), samples (i=1,\ldots,N), parameters (\theta_p), residual vector (r_p), and Jacobian (J_p), ArrayPull computes

[
F_p
===

\frac{1}{2N}\lVert r_p\rVert_2^2,
]

[
g_p
===

\frac{1}{N}J_p^\top r_p,
]

and

[
H_p
===

\frac{1}{N}J_p^\top J_p,
]

during expression evaluation.

It does **not** construct a tensor

[
J\in\mathbb R^{P\times N\times K}
]

for (P) programs, (N) samples, and (K) constants.

The conceptual kernel is:

```text
for each program and sample tile:
    propagate value and d(value)/d(parameters)
    residual = value - target

    F += 0.5 * residual²
    g += derivative * residual
    H += derivative ⊗ derivative
```

This is the most defensible **algorithmic contribution**.

---

# 3. The concrete result we can now bank on

The strongest result is no longer the fixed EML constant-refinement experiment.

It is the later **heterogeneous ranking-fidelity result**.

The experiment used:

* ten **non-EML** equation families;
* heterogeneous mixed-operator candidate banks;
* thousands of candidate programs;
* paired seeds and noisy/noiseless settings;
* high-budget refinement as the reference ordering;
* one Gauss–Newton lookahead step as the approximate candidate score.

Across 100 paired candidate banks, one curvature-aware lookahead step produced approximately:

* **+17.6 percentage points** median top-decile recall;
* **+0.338** median Kendall ranking correlation;
* bootstrap intervals excluding zero;
* substantial false-discard reductions on most tested families;
* a rational-expression family as an important counterexample.

This means the method solved a real search problem:

> **Raw loss at arbitrary initial constants can make a promising structure look bad. One cheap Gauss–Newton lookahead estimates the structure’s achievable post-refinement quality and ranks good structures substantially more faithfully.**

That is a considerably more important result than “LM beats twelve steps of Adam.”

---

# 4. What ArrayPull contributes to that result

The scientific improvement comes from the **lookahead scoring rule**:

[
\delta_p
========

-\left(H_p+\lambda I\right)^{-1}g_p,
]

followed by evaluation at

[
\theta_p^{\text{trial}}
=======================

\theta_p+\delta_p.
]

The candidate can then be ranked by something like

[
S_p
===

F_p(\theta_p^{\text{trial}})
+
\alpha,\operatorname{complexity}(E_p)
+
\beta,\operatorname{invalidity}(E_p).
]

ArrayPull’s systems contribution is that it constructs the required (F_p), (g_p), and (H_p) for the entire population in a fused GPU path without materializing population Jacobians.

The ArrayPull and matched XLA implementations agreed extremely closely on the one-step ranking:

* median cross-framework Kendall agreement around **0.998**;
* minimum top-decile overlap above **0.99** in the recorded full experiment.

That establishes that the ranking gain is not an accidental ArrayPull numerical artifact. 

---

# 5. The important negative result

ArrayPull is **not currently the best compile-inclusive scorer for a short search**.

The structural-amortization experiment found approximately:

* ArrayPull warm execution: around **2.13× faster** than the matched XLA path;
* ArrayPull fresh compilation: approximately **30.9 seconds**;
* XLA fresh compilation: approximately **11.2 seconds**;
* projected crossover: roughly **3,500–4,200 population evaluations**, depending on the experiment and shape;
* at a 512-evaluation horizon, XLA remained about **2.1× faster compile-inclusive**.

This is not a side issue. It defines the exact systems boundary:

[
T_{\text{ArrayPull}}
====================

C_{\text{AP}}+RK_{\text{AP}},
]

[
T_{\text{XLA}}
==============

C_{\text{XLA}}+RK_{\text{XLA}}.
]

ArrayPull currently has

[
K_{\text{AP}}<K_{\text{XLA}},
]

but

[
C_{\text{AP}}\gg C_{\text{XLA}}.
]

Therefore, ArrayPull wins only after sufficient reuse.

That yields a clean and honest conclusion:

> **ArrayPull provides a faster warm fused scoring primitive, but its present compilation cost prevents an end-to-end advantage for ordinary short-horizon searches.**

---

# 6. The exact result hierarchy

| Level                       | What is established?                                                          | Role in the paper                 |
| --------------------------- | ----------------------------------------------------------------------------- | --------------------------------- |
| EML completeness            | One operator provides a homogeneous expression grammar                        | Motivation                        |
| AD correctness              | Values, derivatives, JVPs, VJPs and transforms are correct                    | Validation/appendix               |
| Whole-tree fusion           | Direct fused EML kernels can beat levelwise Inductor on controlled trees      | Mechanism evidence                |
| Direct runtime              | Explicit expression APIs preserve raw-kernel performance                      | Systems design evidence           |
| Fused sufficient statistics | (F), (J^\top r), (J^\top J) are constructed without population Jacobians      | **Core algorithmic contribution** |
| Ranking fidelity            | GN lookahead ranks promising heterogeneous formulas much better than raw loss | **Core scientific result**        |
| Warm execution              | ArrayPull is faster than matched XLA after compilation                        | Systems result                    |
| Compile-inclusive execution | XLA wins at realistic short horizons                                          | Negative boundary                 |
| Time-to-equation            | Not yet established                                                           | Future/main-conference gate       |

---

# 7. What we should stop calling the project

It is not:

* a universal one-operator computer;
* a faster replacement for native arithmetic;
* a PyTorch backend;
* the fastest constant optimizer;
* an end-to-end symbolic-regression system;
* an established time-to-equation improvement;
* an accelerator-wide SOTA result.

The earlier EML autograd engine, MLPs, 360-problem benchmark, PyTorch backend, and homogeneous LM experiments should not all appear as independent contributions.

They belong in the artifact history and appendix.

---

# 8. What the paper is actually about

The best title is now:

# **Rank Before You Refine: Fused Gauss–Newton Scoring for Symbolic Program Populations**

A more systems-focused title is:

# **Compile Sufficient Statistics, Not Jacobians: Curvature-Aware Evaluation of Program Populations**

EML should appear in the introduction as the origin:

> The project began with the observation that EML can encode elementary formulas as homogeneous operator trees. That regularity made whole-tree derivative fusion unusually transparent. The resulting compiler principle was then generalized beyond EML to heterogeneous native expressions.

The paper should not have “EML” in its main title unless the final experiments show an EML-specific benefit. The strongest current result already uses **non-EML heterogeneous equations**, which is good: it demonstrates that the insight survived beyond the motivating primitive.

---

# 9. The canonical abstract-level story

> Symbolic-regression systems often evaluate candidate structures at poorly initialized constants, causing promising equations to be discarded before adequate refinement. We introduce ArrayPull, a fused population evaluator that directly constructs per-program loss, (J^\top r), and (J^\top J) without materializing population Jacobians. These statistics enable a one-step Gauss–Newton lookahead score that estimates a candidate’s post-refinement quality. Across heterogeneous candidate banks from ten non-EML equation families, the lookahead substantially improves top-decile recall and ranking correlation relative to raw-loss selection. Direct fused execution is faster than matched XLA after compilation, but higher compilation cost prevents an end-to-end advantage at short search horizons. These results establish curvature-aware ranking and expose structural compilation amortization as the key systems boundary.

That is one paper. One mechanism. One positive result. One honest limitation.

# Final answer

The **EML idea did not disappear**. It matured:

[
\boxed{
\text{one universal operator}
\rightarrow
\text{homogeneous program structure}
\rightarrow
\text{fused derivative statistics}
\rightarrow
\text{better candidate ranking}
}
]

The concrete result to bank on is:

> **ArrayPull constructs Gauss–Newton sufficient statistics for heterogeneous formula populations without materializing population Jacobians, and one such lookahead materially improves the survival and ranking of structures that would otherwise be discarded because of poor constant initialization.**

The direct-kernel speedup explains **how** this is computationally possible. The ranking-fidelity improvement explains **why it matters**. The compile-inclusive XLA loss explains exactly **where the current method stops winning**.

For a workshop paper, this is already a coherent contribution. For an ICLR-level paper, the remaining single question is whether the better rankings translate into lower **time-to-equation** after all compilation and search costs are included.
