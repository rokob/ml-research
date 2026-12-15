# Exercises — 3. Automatic differentiation and tensor abstractions

Use your own notes and code. Keep derivations independent; use framework results as checks rather than substitutes. Choose sensible filenames within the existing notes/ and experiments/ layout. No particular implementation language is required for the core scalar engine; Rust is encouraged if useful, but a compact Python prototype is equally valid. Do not spend effort on packaging a toy engine.

## Core 1 — JVPs, VJPs and shared graphs

Read subsections 1–4 of material.md.

Let $`x\in\mathbb{R}^3`$, $`M\in\mathbb{R}^{2\times3}`$, $`b\in\mathbb{R}^2`$, $`u=Mx+b`$, $`h=\tanh(u)`$ (applied elementwise). Treat $`M`$ and $`b`$ as fixed. Define

```math
f(x)=\begin{pmatrix}h_1h_2\\h_1+h_2^2\end{pmatrix}.
```

1. Derive the JVP of $`f`$ in an arbitrary direction $`v`$ by propagating tangents through the primitives.
2. Derive the pullback for arbitrary output cotangent $`w\in\mathbb{R}^2`$ by reverse propagation. Identify each accumulated contribution to $`h`$.
3. Check the adjoint identity algebraically and numerically. Compare with PyTorch JVP/VJP without using a full Jacobian in your implementation. Use fixed inputs in float64; choose values that produce nonzero, distinct components of the intermediate derivatives.
4. Explain when explicitly forming the Jacobian would be reasonable and when it would be wasteful. Compare the number of sweeps for a scalar loss of one million parameters and a scalar input producing one million outputs; distinguish sweeps from total runtime and memory.

## Core 2 — Scalar engine

Read subsection 5.

Implement a small scalar reverse-mode engine supporting constants and variables, addition, multiplication, negation/subtraction, and at least two smooth nonlinear primitives (e.g. exp and tanh). Specify domains for any additional operations. Your design should support arbitrary directed acyclic graphs of the supported operations.

Tests:

- A chain with a known analytical derivative.
- Repeated operand: $`x+x`$ and $`x x`$.
- Shared intermediate: $`s=xy`$, $`L=s^2+s+y`$.
- Two distinct nodes with equal numerical values.
- A graph involving multiple trainable inputs and a nonlinear primitive.
- A second backward call: verify the chosen reset/accumulation semantics.
- Comparison against PyTorch and directional finite differences.

Write down the invariant that makes reverse topological order correct. Explain which forward values are saved and what happens if a parameter is mutated before backward. Do not add tensor support to this engine unless you want the extension.

## Core 3 — Numerical derivative checks

Use the central finite difference from subsection 5.

Choose a smooth multivariate scalar objective implemented using your engine (the shared-intermediate graph with a nonlinear addition is sufficient). For a fixed nonzero direction, plot or tabulate central-difference error across several orders of magnitude of step size. Use float64 and optionally float32. Compare absolute error and relative error where the reference derivative is nonzero and explain truncation versus roundoff. Include a deliberate local backward-rule error and show that at least one check detects it; restore the correct rule.

## Core 4 — Layout and tensor semantics

Read subsection 6 and the broadcasting example in subsection 7.

For storage containing integers 0 through 23 and shape $`(2,3,4)`$ in contiguous row-major order:

1. Derive strides and compute the storage offsets for indices $`(0,2,3)`$ and $`(1,1,2)`$.
2. Permute the axes to $`(2,0,1)`$ (the new axes correspond to original axes 2, 0, 1, in that order); give the resulting shape and strides. Identify the original index corresponding to new index $`(3,1,2)`$.
3. Slice the original tensor by selecting index 1 of its first axis and every second element of its last axis starting at index 0. Give shape, strides and offset; identify all logical values.
4. For the permuted tensor, explain whether flattening in logical row-major order can be represented by a single constant stride. Verify with PyTorch; distinguish view, reshape and contiguous.
5. Describe how a bias of shape $`(1,3,1)`$ can be expanded to $`(2,3,4)`$ without copying and why in-place writes to expanded storage are problematic.

Implement a minimal tensor descriptor or index-to-offset helper, with tests against the examples and PyTorch. It should support contiguous storage, permutation and one nontrivial slice. Either explicitly reject unsupported shapes/strides or implement them correctly. A Python script is sufficient for core work.

## Core 5 — Tensor pullbacks

Read subsection 7.

For $`X\in\mathbb{R}^{N\times d}`$, $`W\in\mathbb{R}^{d\times h}`$ and $`b\in\mathbb{R}^h`$, define

```math
Z=XW+\mathbf{1}_N b^T,\qquad H=\tanh Z.
```

Let $`U\in\mathbb{R}^{N\times h}`$ be an arbitrary cotangent for $`H`$; equivalently, differentiate the scalar $`L=\operatorname{tr}(U^TH)`$ with $`U`$ fixed. The tanh is applied elementwise. Derive the VJP with respect to $`X,W,b`$ using matrix differentials and adjoints, including the broadcast reduction. Implement the rule using basic tensor operations and compare against PyTorch for several non-square shapes, including $`N=1`$. Do not use autograd to calculate your own rule.

Next, consider an embedding table $`E\in\mathbb{R}^{V\times d}`$ and an index vector $`I=(2,0,2,1)`$ with repeats (zero-based indices, $`V\geq 4`$). Derive and implement the pullback for the gather $`Y=E[I]`$. Check repeated-index accumulation and untouched rows against PyTorch.

For one of these two operations, check the adjoint identity with independently implemented JVP and VJP, and also perform a directional finite-difference test of a scalar contraction of the output.

## Core 6 — Stable primitives and framework behavior

Read subsection 8.

1. Implement stable log-sum-exp and log-softmax for finite, nonempty rows; test large positive and negative logits against PyTorch. Demonstrate failure of a naive exp/sum/log computation on at least one example. Verify shift invariance of log-softmax up to floating-point rounding error and use the existing derivative from the vector calculus appendix to check the backward rule against PyTorch rather than deriving it again.
2. Run a small PyTorch experiment showing leaf gradient accumulation across two fresh forward passes, clearing gradients, and the difference between detach and clone for storage and differentiation. Explain results. Use safe examples without silently mutating values needed by backward.
3. Relate your scalar engine's semantics to PyTorch. Identify what must change to support tensor-level operations instead of one node per scalar.

## Optional extensions

- Native tensor descriptor in Rust: shared immutable storage, shape/stride/offset metadata, checked indexing, permutation, slice, contiguous materialization, broadcast and reduction. Test against reference values. Consider empty dimensions, singleton axes, overflow and aliasing explicitly if supported. No unsafe code required.
- Native scalar engine: compare arena indices and reference-counted DAGs; consider graph lifetimes, cycles and mutation. Extend to tensor primitives only if useful. This project can continue across Sections 4–6.
- Compare forward and reverse sweeps on a synthetic graph with varying input/output dimensions. Report operation counts, memory and measured runtime separately.
- Implement a generic unbroadcast pullback for arbitrary compatible shapes, including leading dimensions, then test random shapes.
- Derive batched matrix multiplication VJPs with broadcast batch dimensions; test against PyTorch.
- Study higher-order differentiation: compare a Hessian-vector product obtained by taking a JVP of the gradient (forward-over-reverse) against multiplication by the full Hessian for a small smooth objective. Discuss which intermediate operations must themselves be differentiable.

## Completion criteria

The learner can explain the JVP/VJP distinction, reverse accumulation and the time/memory trade-off; demonstrate a working DAG engine with branching/repeated-operand tests; interpret shape/stride/offset and view/copy semantics; derive and verify broadcast, affine and gather pullbacks; and explain floating-point derivative checks and stable log-softmax. Core tasks can be combined where one piece of work demonstrates multiple criteria. Native extensions are not prerequisites for Section 4.

Publish the relevant notes and code on the section bookmark. Ask for review, specifying the branch and paths. The tutor reviews actual work and records any deferred extensions rather than assuming all optional exercises are complete.
