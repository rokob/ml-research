# Progress

## 1 — Probabilistic language modeling: complete

Established count-based and logit-parameterized bigram models, negative log-likelihood, analytical versus automatic gradients, MLE/MAP with symmetric Dirichlet priors, regularization, Hessian structure, softmax shift invariance and identifiability. Explored centered-logit local approximation to L2 and empirical minimum loss.

## 2 — Low-rank embeddings and nonconvex optimization: complete

Learner reports completion and published work. Reviewed notes/01-foundations/part2.typ, notes/01-foundations/vectorcalc.typ and experiments/01-foundations/embedding/main.py on main. The handoff records:

- Factorization W = AB^T, shared embeddings and cross-token transfer; bounds on probability ratios for nearby embeddings with fixed B.
- Joint nonconvexity, factorwise convexity, covariance Hessian, stationary zero initialization and saddle example; capacity restrictions at d=1 and sufficiency of d=V-1 for positive conditional distributions.
- Invertible factor transformations and L2 balancing, with residual orthogonal ambiguity.
- Matrix differentials, Frobenius adjoints, batched log-softmax gradient; factor gradients GB and G^T A checked against PyTorch. Both updates use gradients evaluated at the same parameters.
- Fixed corpus split and reproducible initialization. Empirical unrestricted loss floor 1.97777. Reported (training, validation) losses: unrestricted (1.98186, 3.14253), d=2 (2.57919, 2.95569), d=4 (2.22080, 4.82758), d=6 (2.03000, 3.34152), d=8 (1.97907, 3.95639). These are individual runs, not universal dimension comparisons.
- Distinction between plateau, stationarity and generalization. Float64, learning rate 0.7, plateau threshold 1e-7 and 100,000-step limit. Early stopping discussed, not implemented; revisit in Section 7.

No need to repeat established matrix calculus. The general AD engine and tensor runtime exercises have not been established as complete. Repository code was inspected, not executed by the tutor.

## 3 — Automatic differentiation and tensor abstractions: next

Start with the guide in sections/03-autodiff-tensors/. Core work: general JVP/VJP composition on DAGs, scalar reverse-mode engine, tensor storage/stride/broadcast semantics, and a tensor-level backward rule exercise. Extend into native tensor/AD implementation selectively. Review published work before marking complete.
