# 3. Automatic differentiation and tensor abstractions

## Objectives

Understand differentiation as a program transformation and the relationship between a tensor's mathematical value and its physical representation. Be able to implement reverse-mode differentiation on a DAG, reason about aliasing and broadcasting, and derive local tensor backward rules without forming full Jacobians.

Prerequisites: Sections 1–2 and the vector calculus appendix. In particular, the Fréchet derivative, Frobenius adjoint, product rule, softmax gradient and factorized bigram gradients are already familiar. We will use these rather than rederive them from scratch.

## 1. From derivatives to programs

For $f:\mathbb R^n\to\mathbb R^m$, let $J_f(x)$ have shape $m\times n$. A directional perturbation $v$ propagates as

$$
\dot y = Df(x)[v] = J_f(x)v.
$$

This is the Jacobian-vector product (JVP). Given an output cotangent $u$, the pullback is

$$
\bar x = Df(x)^*[u] = J_f(x)^T u.
$$

This is the vector-Jacobian product (VJP) in column-vector notation; the equivalent row-vector convention is $u^T J_f$. The adjoint identity is

$$
\langle u,Df(x)[v]\rangle = \langle Df(x)^*[u],v\rangle.
$$

For matrices use the Frobenius product; for higher-order real tensors use the sum of entrywise products. Neither operation requires explicitly forming $J_f$. The derivative remains a linear map even when $f$ is nonlinear.

For a chain $x\mapsto y=f(x)\mapsto z=g(y)$, forward mode applies $Df$ and then $Dg$ to a tangent. Reverse mode applies $Dg^*$ and then $Df^*$ to a cotangent. These are the chain rule and the reversal of order under adjoints. For a scalar loss, seed the reverse pass with 1 at the output. Each node then accumulates the gradient of the loss with respect to its value.

### DAGs, not just chains

Consider

$$
p=x^2,\quad q=3p,\quad r=p+q.
$$

At $x=2$, the primal values are $p=4,q=12,r=16$. The reverse pass seeds $\bar r=1$. The addition contributes 1 to both $\bar p$ and $\bar q$. The multiplication by 3 then contributes another 3 to $\bar p$. Hence $\bar p=4$, and the square contributes $2x\bar p=16$ to $\bar x$.

The key invariant is that a node's adjoint is the sum of contributions along all downstream edges. Reverse traversal must process a node only after all its consumers have contributed. If the same input occurs twice in a single operation, there are still two contributions. A topological ordering can deduplicate nodes by identity, but a local pullback cannot deduplicate operand occurrences.

More generally, a primitive with inputs $x_1,\ldots,x_k$ has derivative

$$
Df(x)[v_1,\ldots,v_k]=\sum_j D_jf(x)[v_j].
$$

Reverse propagation adds $D_jf(x)^*[\bar y]$ to $\bar x_j$ for each input occurrence.

### Cost model

Let $C$ be the cost of primal evaluation in a model where each primitive admits an efficient local derivative rule. One JVP and one VJP commonly cost a small constant multiple of $C$; obtaining the entire Jacobian by repeated sweeps requires $n$ forward or $m$ reverse seeds. This is a cost model, not a universal guarantee: a primitive may have a costly derivative, and intermediate sizes matter.

Reverse mode usually saves primal values or other residuals needed in backward. Its memory cost is therefore not just the size of the output cotangent. For example, a chain of nonlinearities may retain one activation per layer. Recomputing saved intermediates trades compute for memory; checkpointing returns in Section 19. In forward mode, one direction can usually travel with the primal state, but carrying all input basis directions increases tangent sizes. Forward mode can also retain state depending on the program. For many parameters and a scalar loss, reverse mode is especially attractive.

Automatic differentiation differs from finite differences (which approximate directional derivatives by perturbing numerical inputs) and symbolic differentiation (which manipulates expressions). AD applies local chain-rule transformations to the executed program; floating-point error and nondifferentiability still matter.

## 2. Scalar reverse-mode engine

A minimal engine can represent each scalar value with its primal value, parent occurrences, operation-specific backward information and an accumulated adjoint. The graph must distinguish identity from equality of numerical value. A constant may be represented as a node or handled specially, but the semantics must be explicit.

For $z=xy$, the local pullback contributes $\bar z y$ to $x$ and $\bar z x$ to $y$. For $z=\exp x$ it contributes $\bar z z$ to $x$. These rules need the values at the original forward pass. Do not mutate an input after forward evaluation and then silently use the new value during backward. A simple engine can prohibit mutation while a graph is live.

A general implementation first constructs a topological ordering of the reachable graph, then accumulates cotangents in reverse order. Define the semantics of repeated backward calls: either reset all reachable adjoints for each pass, or separate the fresh internal sweep from deliberate accumulation into leaf gradients. Merely accumulating into stale intermediate adjoints is generally incorrect.

At a nonsmooth point, such as ReLU at zero, specify a derivative convention rather than claiming a classical derivative exists. Numerical checks should avoid such points unless deliberately testing a convention.

### Gradient checking

For a scalar objective $L$, compare $\langle \nabla L(x),v\rangle$ with

$$
\frac{L(x+h v)-L(x-h v)}{2h}.
$$

For a smooth function, central differences have truncation error $O(h^2)$ under suitable third-derivative bounds, while roundoff can grow as $h$ becomes small. A sweep over $h$ is more informative than choosing an arbitrarily tiny step. Use double precision and record absolute as well as relative error; relative error is misleading when both values are near zero.

An independent check of a local JVP/VJP pair is the adjoint identity above. This establishes consistency between the two maps, not correctness of either in isolation, so also compare against a trusted derivative or finite differences.

## 3. Tensor representation

A dense real tensor can be modeled as a reference to storage, a shape $(n_0,\ldots,n_{k-1})$, strides $(s_0,\ldots,s_{k-1})$ measured in elements, and a storage offset $o$. For a valid index $i$,

$$
\mathrm{offset}(i)=o+\sum_{j=0}^{k-1} i_j s_j.
$$

For shape $(2,3)$ in row-major contiguous order the strides are $(3,1)$. Storage [0,1,2,3,4,5] represents the matrix with rows [0,1,2] and [3,4,5]. A transposed view with shape $(3,2)$ and strides $(1,3)$ uses the same storage; its rows are [0,3], [1,4], [2,5]. Logical iteration order is now different from physical order.

A slice selecting the second column has offset 1, shape $(2)$ and stride 3. No data need be copied. A view may be non-contiguous; a contiguous copy materializes the logical values in a new layout. Reshape is a view only when the requested shape can be represented by compatible strides; otherwise a copy or an error is needed, depending on the API. Singleton axes complicate simplistic contiguity tests; for the exercise define the supported cases explicitly.

Aliasing means two tensors may refer to the same storage. A mutation through one alias may affect another. AD additionally needs the forward values used in backward. Immutability, version counters, copying and restricted mutation are possible designs. Do not implement arbitrary unsafe aliasing in the native extension merely to imitate a framework.

## 4. Broadcasting, reductions and indexed operations

Broadcasting aligns shapes on trailing axes. Two dimensions are compatible when equal or when one is 1. Missing leading axes behave as size 1. For instance, adding shape $(3)$ to shape $(2,3)$ adds the same vector to every row.

Conceptually, expansion is a linear map $E$ that duplicates entries. It can be represented with zero strides on expanded axes, without materializing repeated data. Its adjoint is a sum over every duplicated occurrence. For the example $Y=X+\mathbf 1_2 b^T$ with $b\in\mathbb R^3$ and upstream cotangent $U$, the bias gradient is $U^T\mathbf 1_2$. This is the same sharing principle seen in Section 2, but now expressed as the adjoint of a tensor layout operation.

Reductions remove or retain axes depending on the API. Summation is the adjoint of expansion for corresponding shapes; its pullback expands the incoming cotangent. Mean adds a division by the number of reduced elements. A maximum reduction has a different, potentially nonsmooth pullback and requires an explicit tie convention.

A permutation's adjoint is its inverse permutation. A gather selects entries by index; its adjoint is scatter-add, not overwrite. Repeated indices accumulate. This is particularly relevant for embedding lookups in the next section.

For a matrix product $Y=AB$, the differential is $dY=dA B+A dB$. The corresponding pullback can be derived using the trace identities from Section 2. Batched matrix multiplication adds broadcasting and reduction over shared batch axes. Einstein summation provides a notation for contractions: repeated contracted indices are summed, and free indices describe output axes. In PyTorch, explicit output subscripts are useful when avoiding ambiguity.

## 5. Numerical primitives and PyTorch semantics

Stable log-sum-exp for a nonempty vector with finite entries uses

$$
\operatorname{LSE}(z)=m+\log\sum_j\exp(z_j-m),\qquad m=\max_j z_j.
$$

This avoids overflow in the exponent and enables log-softmax without taking the logarithm of rounded-to-zero probabilities. The formula needs additional handling for nonfinite inputs. Reuse the log-softmax differential from your vector calculus appendix; the point here is implementing a reliable primitive, not redoing the derivation.

PyTorch records a dynamic computation graph for differentiable operations on tensors requiring gradients. Leaf gradients accumulate across ordinary backward calls; intermediates generally do not retain their gradients unless requested. The graph's saved intermediates are normally released after backward. A second forward pass constructs a new graph. Use no_grad for manual parameter updates and clear gradients deliberately. detach cuts the gradient path but does not necessarily copy storage. clone creates new storage but remains differentiable when tracked.

The function-transform APIs torch.func.jvp and torch.func.vjp provide convenient ways to evaluate directional maps. Compare them with backward and torch.autograd.grad. Know which inputs, outputs, seeds and shapes are used. Avoid constructing large Jacobians just to compute a product.

## 6. Integration

The scalar engine explains dependency traversal and accumulation; the tensor representation explains layout; tensor pullbacks connect them. A realistic framework additionally needs dispatch, device storage, memory management, batched operations, numerical kernels, differentiation transforms and scheduling. We will not implement all of these here. Section 4 uses these ideas to build nonlinear context models; Sections 23–26 revisit kernels and compilation.

Proceed to exercises.md. Core tasks establish the foundation; native implementation and additional systems investigations are extensions that can be continued in later sections.
