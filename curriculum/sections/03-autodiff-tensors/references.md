# References — 3. Automatic differentiation and tensor abstractions

## Core reading

- Baydin, Pearlmutter, Radul and Siskind, [Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/abs/1502.05767). Focus on the distinction from symbolic/numerical differentiation, forward and reverse accumulation, and the evaluation trace. Read for the cost model and terminology; detailed implementation taxonomies can wait.
- [PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html). Focus on graph construction, saved tensors, gradient modes and in-place correctness. Relate these to your engine's lifetime and mutation rules.
- [PyTorch tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html) and [broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html). Focus on storage aliasing, contiguity, and shape alignment. Verify behavior experimentally rather than memorize API lists.
- [torch.func.jvp](https://docs.pytorch.org/docs/stable/generated/torch.func.jvp.html) and [torch.func.vjp](https://docs.pytorch.org/docs/stable/generated/torch.func.vjp.html). Use as reference for numerical comparisons, noting seeds and return values.
- Your own Section 2 notes and vector calculus appendix: use the established adjoint identities and log-softmax gradient, without repeating the earlier exercises.

## Optional reading

- [micrograd](https://github.com/karpathy/micrograd). Inspect only after designing your own scalar engine, to compare graph representation and local pullbacks rather than copy a solution.
- [NumPy internals](https://numpy.org/doc/stable/dev/internals.html). Focus on shape, strides and storage metadata.
- [PyTorch gradcheck](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.html). Read about numerical checks, precision, overlapping storage and nondifferentiable points.
- [JAX automatic differentiation cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html). Optional perspective on composable function transformations; deeper compiler comparison is deferred to Section 26.

No videos are required. Read selectively alongside the exercises. The linked documentation may evolve; use the installed framework version when investigating exact API behavior.
