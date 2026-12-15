# 3. Automatic differentiation and tensor abstractions

In Section 2 we derived the gradients of the factorized bigram model by hand and checked them against PyTorch. This section asks how PyTorch obtained those gradients. We will also study how a tensor is represented in memory, since the derivative of an operation such as broadcasting depends on how its inputs are reused.

We assume the matrix calculus in the vector calculus appendix: the derivative as a linear map, the chain rule, and gradients defined through inner products. The new material starts with differentiation of a sequence of computations.

## 1. A computational graph

Consider the function

```math
L(x,y)=xy(xy+y).
```

An implementation can evaluate it using three operations:

```math
p=xy,\qquad q=p+y,\qquad L=pq.
```

The variables x and y are inputs; p and q are intermediate values; L is the output. We can represent the dependencies as a graph. A **node** represents a computed value, and an arrow from one node to another means the first value is an operand in the computation of the second. Here are all the arrows:

| Computed value | Operands |
| --- | --- |
| p | x, y |
| q | p, y |
| L | p, q |

Notice that p is used twice: to calculate q and to calculate L directly. Likewise y participates in two operations. This is what makes the graph different from a simple chain of function compositions.

The graph is directed (arrows run from inputs to results) and acyclic (a value cannot depend on itself in this particular execution). Such a graph is called a **directed acyclic graph**, or DAG. An ordering in which every operand appears before the operation that uses it is called a **topological order**. For this example, x, y, p, q, L is one such order.

Evaluating the operations in that order is the **forward pass**. At x = 2 and y = 3, the intermediate values are p = 6, q = 9 and L = 54. We will use this same example throughout the next few subsections.

## 2. Forward-mode automatic differentiation

Suppose we want to compute how L changes when x and y change in direction $`(v_x,v_y)`$. Introduce a real scalar $`\epsilon`$ and replace the inputs by $`x+\epsilon v_x`$ and $`y+\epsilon v_y`$. For any computed value a, define

```math
\dot a=\left.\frac{d a(\epsilon)}{d\epsilon}\right|_{\epsilon=0}.
```

Thus $`\dot x=v_x`$ and $`\dot y=v_y`$. The dotted quantity is called a **tangent**: it is the first-order change in that value for the chosen input direction, not a change in the value itself.

Applying the product and sum rules to the three operations gives

```math
\begin{aligned}
\dot p &= y\dot x+x\dot y,\\
\dot q &= \dot p+\dot y,\\
\dot L &= q\dot p+p\dot q.
\end{aligned}
```

To calculate the partial derivative with respect to x, choose $`(\dot x,\dot y)=(1,0)`$. At the input values above this produces $`\dot p=3`$, $`\dot q=3`$ and $`\dot L=45`$. Choosing $`(0,1)`$ instead gives $`\dot p=2`$, $`\dot q=3`$ and $`\dot L=36`$.

The original numerical values (x, y, p, q, L) are sometimes called **primal values**, to distinguish them from their tangents. Forward-mode automatic differentiation (AD) computes each primal value and its tangent in forward order. It only needs the derivative rule for each individual operation, such as multiplication or addition. It does not need an explicit formula for the derivative of the entire function.

For a general differentiable function $`f:\mathbb{R}^n\to\mathbb{R}^m`$ and an input direction $`v\in\mathbb{R}^n`$, the resulting output tangent is

```math
Df(x)[v]=J_f(x)v.
```

This is a **Jacobian-vector product**, abbreviated JVP. We use the convention that the Jacobian has m rows and n columns. One forward-mode sweep computes one JVP without having to construct the Jacobian.

## 3. Reverse-mode automatic differentiation

Forward mode is useful for a single input direction. In training a neural network, however, we generally have a scalar loss and want its partial derivative with respect to every parameter. Reverse mode obtains all of those derivatives in a single backward sweep.

### What does a backward derivative mean?

For each graph node a, write $`\bar a`$ for the derivative of the final scalar output L with respect to that node's value. More precisely, imagine replacing the computation of a by an independent variable, leaving its downstream computations unchanged; $`\bar a`$ is the derivative of the resulting output with respect to that independent variable, evaluated at the original forward values. If there are multiple paths from a to L, all of them contribute.

In particular, $`\bar L=1`$. This is simply the derivative of L with respect to itself.

The bar notation denotes a derivative of the final output, whereas an ordinary local partial derivative refers only to one operation. For example, for the operation $`L=pq`$, its partial derivative with respect to p **holding q fixed** is q. That is not the full derivative $`\bar p`$, because q itself depends on p.

### Worked example

Start at x = 2, y = 3, with p = 6, q = 9 and L = 54. Initially every derivative accumulator is zero except $`\bar L=1`$. Visit the operations in the reverse of the forward order:

**Operation 1: L = pq.** Holding each operand fixed while differentiating with respect to the other gives local partial derivatives q and p. Therefore L contributes 9 to $`\bar p`$ and 6 to $`\bar q`$.

**Operation 2: q = p + y.** We now know that a unit change in q changes L by 6 to first order. A unit change in either operand changes q by 1. The chain rule therefore contributes another 6 to $`\bar p`$ and 6 to $`\bar y`$.

**Operation 3: p = xy.** All uses of p have now been processed. Its accumulated derivative is 9 + 6 = 15. The local partial derivatives of p with respect to x and y are y = 3 and x = 2. This operation contributes 45 to $`\bar x`$ and another 30 to $`\bar y`$.

The accumulator values after each step are:

| Step | x | y | p | q | L |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initialize | 0 | 0 | 0 | 0 | 1 |
| Process L | 0 | 0 | 9 | 6 | 1 |
| Process q | 0 | 6 | 15 | 6 | 1 |
| Process p | 45 | 36 | 15 | 6 | 1 |

The gradient with respect to the original inputs is (45, 36), agreeing with the two forward-mode calculations. As another check, expanding the original expression gives $`L=x^2y^2+xy^2`$; ordinary differentiation yields the same result.

The purpose of the graph is to make this procedure mechanical. The algorithm does not need to expand L or know that the graph represents a polynomial.

### General backward rule

Suppose a node z is computed by an operation $`\phi`$ with scalar operands $`a_1,\ldots,a_k`$. For each operand occurrence, add the following quantity to that operand's derivative accumulator:

```math
\bar a_j\ \leftarrow\ \bar a_j+\bar z\frac{\partial\phi}{\partial a_j}(a_1,\ldots,a_k).
```

The partial derivative treats the operands of this operation as independent arguments. The update is an addition, not an assignment, because the operand may also be used elsewhere.

For example, for $`z=a+a`$, addition has two arguments with local derivative 1 each. Even though both arguments refer to the same node, they each contribute $`\bar z`$ to $`\bar a`$. A graph traversal may visit a node once, but the differentiation rule must account for each operand occurrence.

Reverse topological order guarantees that, when a node is processed, all operations using it have already contributed to its accumulator. This is why we did not process p immediately after L in the worked example.

## 4. Reverse mode for vector-valued operations

The preceding example used only scalar operations. A neural network normally operates on vectors and matrices. We want a single backward rule for a matrix multiplication, rather than representing it by thousands of scalar nodes.

Let $`y=f(x)`$, where $`x\in\mathbb{R}^n`$ and $`y\in\mathbb{R}^m`$. Suppose a scalar loss L depends on y. Denote the already-computed gradient with respect to y by $`u=\nabla_y L`$. The chain rule gives

```math
dL=u^Tdy=u^TJ_f(x)dx.
```

Writing this as $`dL=(\nabla_x L)^Tdx`$ gives

```math
\nabla_x L=J_f(x)^Tu.
```

The operation that maps u to this input gradient is called a **vector-Jacobian product** (VJP). The name comes from the row-vector expression $`u^TJ_f`$; we write its transpose because our gradients are column vectors. The same operation is called the **pullback** or adjoint of the derivative:

```math
Df(x)^*[u]=J_f(x)^Tu.
```

A cotangent is a linear functional on tangent vectors. Here we represent it by the vector u using the Euclidean inner product, so its action on a tangent dy is $`u^Tdy`$. For a matrix-valued node we represent it by a matrix of the same shape, acting through the Frobenius inner product. In scalar-loss reverse mode, these cotangents are just the gradients being propagated backward.

A VJP can also be evaluated with an arbitrary u even when no particular scalar loss has been specified: it is the gradient with respect to x of the scalar function $`u^Tf(x)`$, with u held fixed.

### Example: one function, two derivative products

Let $`x=(x_1,x_2)^T`$ and

```math
f(x)=\begin{pmatrix}x_1x_2\\x_1+x_2\end{pmatrix}.
```

At x = (2, 3), the Jacobian is

```math
J_f(x)=\begin{pmatrix}3&2\\1&1\end{pmatrix}.
```

For input direction v = (1, -1), the JVP is (1, 0). For output cotangent u = (2, 4), the VJP is (10, 8). Notice that both calculations give the same scalar when paired with the other vector:

```math
u^T(J_fv)=(J_f^Tu)^Tv=2.
```

This is the adjoint identity. It holds for any v and u, and is a useful numerical test of two independently implemented derivative rules. It tests consistency between the rules, not their correctness in isolation.

We constructed the Jacobian here to make the distinction explicit. An implementation normally computes the products from the local derivative rules, avoiding the matrix itself.

### More than one operand

For an operation $`z=\phi(a,b)`$, let $`D_a\phi`$ and $`D_b\phi`$ denote derivatives with respect to each argument separately, with the other argument fixed. A perturbation of both inputs produces

```math
dz=D_a\phi[da]+D_b\phi[db].
```

Given the output gradient $`\bar z`$, the general reverse rule is to add $`D_a\phi^*[\bar z]`$ to $`\bar a`$ and $`D_b\phi^*[\bar z]`$ to $`\bar b`$. This is the scalar backward rule in subsection 3 with ordinary multiplication replaced by the adjoint of a linear map. It applies to matrices and higher-order tensors as well as vectors.

### Why reverse mode is used for training

For an n-input, m-output function, computing the full Jacobian by individual JVPs requires n input basis vectors; computing it by individual VJPs requires m output basis vectors. In the common case m = 1, one VJP with output weight 1 returns the entire gradient. For a network with many parameters, forward mode would require one direction per parameter to obtain the same gradient that way.

A sweep is not a unit of runtime: the cost depends on the sizes of intermediate values and the derivative rules. When every operation has a derivative rule comparable in cost to its original computation, a JVP or VJP usually costs a small multiple of the original evaluation. Reverse mode also needs some values from the forward pass. For instance, multiplication needs both original operands, while the exponential function can use its original result. Saving these values consumes memory; recomputing them during backward saves memory at the cost of additional work. This trade-off is revisited in Section 19.

AD differs from symbolic differentiation (manipulation of a formula into a derivative formula) and finite differences (approximation using nearby numerical evaluations). AD differentiates the operations used to evaluate a function using the chain rule. Its computations still incur floating-point rounding error.

Exercise 1 tests this distinction.

## 5. Building and testing a scalar AD engine

The first implementation is a scalar engine. Each node needs a numerical value, the identities of the operands that produced it, the operation or data needed to differentiate that operation, and a place to accumulate its derivative. Input nodes and constants have no producing operation. Two input nodes with equal numerical values are still distinct variables; two references to the same node refer to the same variable.

For instance, the node representing $`z=xy`$ needs the original values of x and y to calculate its local derivatives. If x or y can change between forward and backward, the engine must save those original values or prohibit such changes. Use whichever design is simpler for your implementation.

A backward pass needs to find all nodes on which the chosen output depends and order them so that every operation is processed after its users. This can be done by a graph traversal. Think about how a shared node should be handled during that traversal, and separately how repeated operands should be handled inside an operation.

When running backward more than once, distinguish the derivatives computed during the current pass from any gradients deliberately saved from previous passes. Reusing stale derivative accumulators on intermediate nodes would cause later passes to propagate old contributions again. Your engine may simply reset all reachable accumulators at the start of each pass.

For a smooth scalar function L, a useful independent test is the central finite difference in direction v:

```math
\frac{L(x+hv)-L(x-hv)}{2h}\approx \nabla L(x)^Tv.
```

Here h is a positive step size. Taylor expansion gives an error of order $`h^2`$ if the third directional derivative is bounded near x. Making h extremely small is not necessarily better: subtracting nearly equal floating-point results loses precision, and division by h amplifies the numerical error. Exercise 3 investigates both effects.

At a point where a function is not differentiable, the derivative in the classical sense need not exist. For example, the function $`\max(0,x)`$ has no derivative at zero. A framework may choose a particular backward value there; that is a convention, not a proof of differentiability. Test smooth points when checking analytical derivatives by finite differences.

Complete Exercises 2 and 3.

## 6. How a tensor is stored

Mathematically, a tensor here is just a multidimensional array of real numbers. A rank-k tensor of shape $`(n_0,\ldots,n_{k-1})`$ has k axes (index positions), with axis j containing $`n_j`$ entries. We use zero-based indices for implementation.

A framework does not need to store a separate multidimensional object for each tensor. It can use a one-dimensional buffer of numbers (the **storage**) and metadata that maps a multidimensional index into the buffer:

- Shape: the length of each axis.
- Stride: the change in the storage index when the corresponding tensor index increases by one.
- Storage offset: the storage index corresponding to the all-zero tensor index.

We measure strides and offsets in elements, not bytes. If the offset is o and the strides are $`s_0,\ldots,s_{k-1}`$, then index $`(i_0,\ldots,i_{k-1})`$ refers to storage location

```math
o+\sum_{j=0}^{k-1}i_js_j.
```

All indices must be in bounds. For a contiguous row-major tensor, the last index varies fastest and successive elements in that logical order occupy successive storage locations.

### Transposition and slicing without copying

Take a buffer [0, 1, 2, 3, 4, 5]. It can represent a contiguous matrix A of shape (2, 3), stride (3, 1) and offset 0:

```math
A=\begin{pmatrix}0&1&2\\3&4&5\end{pmatrix}.
```

For example, A[1, 2] uses storage index 1 times 3 plus 2 times 1, which is 5.

Transposing A gives a matrix of shape (3, 2). Instead of moving data, exchange the strides as well as the shape:

```math
A^T=\begin{pmatrix}0&3\\1&4\\2&5\end{pmatrix}.
```

Now the strides are (1, 3), the offset remains 0, and index (2, 1) again refers to location 5. The storage is unchanged. Such a tensor, which refers to existing storage with different metadata, is called a **view**.

The second column of A is another view. Its shape is (2,), offset 1, and stride 3, giving values [1, 4]. Here (2,) denotes a one-dimensional shape with two entries.

The transposed matrix is not contiguous in row-major order: its logical sequence is [0, 3, 1, 4, 2, 5], not the order of the buffer. Making it contiguous requires copying those values in logical order into a new buffer. A reshape changes the shape while preserving the logical sequence. It can be implemented as a view only if the sequence can be described by appropriate strides for the new shape. In PyTorch, `view` requires compatible strides; `reshape` may copy; `contiguous` returns a contiguous tensor, copying when necessary.

If two tensors refer to overlapping storage, they are said to **alias**. Changing an element through one view can change the other. In an AD system, this also raises the possibility of modifying a forward value needed later for differentiation. For the first descriptor implementation, shared immutable storage is sufficient.

## 7. Broadcasting, summation and indexed access

These operations are important because they reuse input values. Their backward rules must add the contributions from all uses, just as our scalar graph did.

### Broadcasting

Broadcasting is a rule for applying an elementwise operation to operands of different shapes. Align shapes from the right; treat missing leading axes as having length 1. On each aligned axis the two lengths must be equal or one must be 1. An operand of length 1 is reused at every position of that axis in the output.

For example, adding a vector b of shape (3,) to a matrix X of shape (2, 3) means adding b to each row. The vector can be represented as an expanded view with shape (2, 3) and strides (0, 1). Changing the first index does not change the storage location. An expanded view therefore need not contain a separate copy of b for each row.

The backward rule follows from the definition. Write $`Y_{ij}=X_{ij}+b_j`$ and suppose the derivative of a scalar loss with respect to $`Y_{ij}`$ is $`U_{ij}`$. For any j, # 3. Automatic differentiation and tensor abstractions

In Section 2 we derived the gradients of the factorized bigram model by hand and checked them against PyTorch. This section asks how PyTorch obtained those gradients. We will also study how a tensor is represented in memory, since the derivative of an operation such as broadcasting depends on how its inputs are reused.

We assume the matrix calculus in the vector calculus appendix: the derivative as a linear map, the chain rule, and gradients defined through inner products. The new material starts with differentiation of a sequence of computations.

## 1. A computational graph

Consider the function

```math
L(x,y)=xy(xy+y).
```

An implementation can evaluate it using three operations:

```math
p=xy,\qquad q=p+y,\qquad L=pq.
```

The variables x and y are inputs; p and q are intermediate values; L is the output. We can represent the dependencies as a graph. A **node** represents a computed value, and an arrow from one node to another means the first value is an operand in the computation of the second. Here are all the arrows:

| Computed value | Operands |
| --- | --- |
| p | x, y |
| q | p, y |
| L | p, q |

Notice that p is used twice: to calculate q and to calculate L directly. Likewise y participates in two operations. This is what makes the graph different from a simple chain of function compositions.

The graph is directed (arrows run from inputs to results) and acyclic (a value cannot depend on itself in this particular execution). Such a graph is called a **directed acyclic graph**, or DAG. An ordering in which every operand appears before the operation that uses it is called a **topological order**. For this example, x, y, p, q, L is one such order.

Evaluating the operations in that order is the **forward pass**. At x = 2 and y = 3, the intermediate values are p = 6, q = 9 and L = 54. We will use this same example throughout the next few subsections.

## 2. Forward-mode automatic differentiation

Suppose we want to compute how L changes when x and y change in direction $`(v_x,v_y)`$. Introduce a real scalar $`\epsilon`$ and replace the inputs by $`x+\epsilon v_x`$ and $`y+\epsilon v_y`$. For any computed value a, define

```math
\dot a=\left.\frac{d a(\epsilon)}{d\epsilon}\right|_{\epsilon=0}.
```

Thus $`\dot x=v_x`$ and $`\dot y=v_y`$. The dotted quantity is called a **tangent**: it is the first-order change in that value for the chosen input direction, not a change in the value itself.

Applying the product and sum rules to the three operations gives

```math
\begin{aligned}
\dot p &= y\dot x+x\dot y,\\
\dot q &= \dot p+\dot y,\\
\dot L &= q\dot p+p\dot q.
\end{aligned}
```

To calculate the partial derivative with respect to x, choose $`(\dot x,\dot y)=(1,0)`$. At the input values above this produces $`\dot p=3`$, $`\dot q=3`$ and $`\dot L=45`$. Choosing $`(0,1)`$ instead gives $`\dot p=2`$, $`\dot q=3`$ and $`\dot L=36`$.

The original numerical values (x, y, p, q, L) are sometimes called **primal values**, to distinguish them from their tangents. Forward-mode automatic differentiation (AD) computes each primal value and its tangent in forward order. It only needs the derivative rule for each individual operation, such as multiplication or addition. It does not need an explicit formula for the derivative of the entire function.

For a general differentiable function $`f:\mathbb{R}^n\to\mathbb{R}^m`$ and an input direction $`v\in\mathbb{R}^n`$, the resulting output tangent is

```math
Df(x)[v]=J_f(x)v.
```

This is a **Jacobian-vector product**, abbreviated JVP. We use the convention that the Jacobian has m rows and n columns. One forward-mode sweep computes one JVP without having to construct the Jacobian.

## 3. Reverse-mode automatic differentiation

Forward mode is useful for a single input direction. In training a neural network, however, we generally have a scalar loss and want its partial derivative with respect to every parameter. Reverse mode obtains all of those derivatives in a single backward sweep.

### What does a backward derivative mean?

For each graph node a, write $`\bar a`$ for the derivative of the final scalar output L with respect to that node's value. More precisely, imagine replacing the computation of a by an independent variable, leaving its downstream computations unchanged; $`\bar a`$ is the derivative of the resulting output with respect to that independent variable, evaluated at the original forward values. If there are multiple paths from a to L, all of them contribute.

In particular, $`\bar L=1`$. This is simply the derivative of L with respect to itself.

The bar notation denotes a derivative of the final output, whereas an ordinary local partial derivative refers only to one operation. For example, for the operation $`L=pq`$, its partial derivative with respect to p **holding q fixed** is q. That is not the full derivative $`\bar p`$, because q itself depends on p.

### Worked example

Start at x = 2, y = 3, with p = 6, q = 9 and L = 54. Initially every derivative accumulator is zero except $`\bar L=1`$. Visit the operations in the reverse of the forward order:

**Operation 1: L = pq.** Holding each operand fixed while differentiating with respect to the other gives local partial derivatives q and p. Therefore L contributes 9 to $`\bar p`$ and 6 to $`\bar q`$.

**Operation 2: q = p + y.** We now know that a unit change in q changes L by 6 to first order. A unit change in either operand changes q by 1. The chain rule therefore contributes another 6 to $`\bar p`$ and 6 to $`\bar y`$.

**Operation 3: p = xy.** All uses of p have now been processed. Its accumulated derivative is 9 + 6 = 15. The local partial derivatives of p with respect to x and y are y = 3 and x = 2. This operation contributes 45 to $`\bar x`$ and another 30 to $`\bar y`$.

The accumulator values after each step are:

| Step | x | y | p | q | L |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initialize | 0 | 0 | 0 | 0 | 1 |
| Process L | 0 | 0 | 9 | 6 | 1 |
| Process q | 0 | 6 | 15 | 6 | 1 |
| Process p | 45 | 36 | 15 | 6 | 1 |

The gradient with respect to the original inputs is (45, 36), agreeing with the two forward-mode calculations. As another check, expanding the original expression gives $`L=x^2y^2+xy^2`$; ordinary differentiation yields the same result.

The purpose of the graph is to make this procedure mechanical. The algorithm does not need to expand L or know that the graph represents a polynomial.

### General backward rule

Suppose a node z is computed by an operation $`\phi`$ with scalar operands $`a_1,\ldots,a_k`$. For each operand occurrence, add the following quantity to that operand's derivative accumulator:

```math
\bar a_j\ \leftarrow\ \bar a_j+\bar z\frac{\partial\phi}{\partial a_j}(a_1,\ldots,a_k).
```

The partial derivative treats the operands of this operation as independent arguments. The update is an addition, not an assignment, because the operand may also be used elsewhere.

For example, for $`z=a+a`$, addition has two arguments with local derivative 1 each. Even though both arguments refer to the same node, they each contribute $`\bar z`$ to $`\bar a`$. A graph traversal may visit a node once, but the differentiation rule must account for each operand occurrence.

Reverse topological order guarantees that, when a node is processed, all operations using it have already contributed to its accumulator. This is why we did not process p immediately after L in the worked example.

## 4. Reverse mode for vector-valued operations

The preceding example used only scalar operations. A neural network normally operates on vectors and matrices. We want a single backward rule for a matrix multiplication, rather than representing it by thousands of scalar nodes.

Let $`y=f(x)`$, where $`x\in\mathbb{R}^n`$ and $`y\in\mathbb{R}^m`$. Suppose a scalar loss L depends on y. Denote the already-computed gradient with respect to y by $`u=\nabla_y L`$. The chain rule gives

```math
dL=u^Tdy=u^TJ_f(x)dx.
```

Writing this as $`dL=(\nabla_x L)^Tdx`$ gives

```math
\nabla_x L=J_f(x)^Tu.
```

The operation that maps u to this input gradient is called a **vector-Jacobian product** (VJP). The name comes from the row-vector expression $`u^TJ_f`$; we write its transpose because our gradients are column vectors. The same operation is called the **pullback** or adjoint of the derivative:

```math
Df(x)^*[u]=J_f(x)^Tu.
```

A cotangent is a linear functional on tangent vectors. Here we represent it by the vector u using the Euclidean inner product, so its action on a tangent dy is $`u^Tdy`$. For a matrix-valued node we represent it by a matrix of the same shape, acting through the Frobenius inner product. In scalar-loss reverse mode, these cotangents are just the gradients being propagated backward.

A VJP can also be evaluated with an arbitrary u even when no particular scalar loss has been specified: it is the gradient with respect to x of the scalar function $`u^Tf(x)`$, with u held fixed.

### Example: one function, two derivative products

Let $`x=(x_1,x_2)^T`$ and

```math
f(x)=\begin{pmatrix}x_1x_2\\x_1+x_2\end{pmatrix}.
```

At x = (2, 3), the Jacobian is

```math
J_f(x)=\begin{pmatrix}3&2\\1&1\end{pmatrix}.
```

For input direction v = (1, -1), the JVP is (1, 0). For output cotangent u = (2, 4), the VJP is (10, 8). Notice that both calculations give the same scalar when paired with the other vector:

```math
u^T(J_fv)=(J_f^Tu)^Tv=2.
```

This is the adjoint identity. It holds for any v and u, and is a useful numerical test of two independently implemented derivative rules. It tests consistency between the rules, not their correctness in isolation.

We constructed the Jacobian here to make the distinction explicit. An implementation normally computes the products from the local derivative rules, avoiding the matrix itself.

### More than one operand

For an operation $`z=\phi(a,b)`$, let $`D_a\phi`$ and $`D_b\phi`$ denote derivatives with respect to each argument separately, with the other argument fixed. A perturbation of both inputs produces

```math
dz=D_a\phi[da]+D_b\phi[db].
```

Given the output gradient $`\bar z`$, the general reverse rule is to add $`D_a\phi^*[\bar z]`$ to $`\bar a`$ and $`D_b\phi^*[\bar z]`$ to $`\bar b`$. This is the scalar backward rule in subsection 3 with ordinary multiplication replaced by the adjoint of a linear map. It applies to matrices and higher-order tensors as well as vectors.

### Why reverse mode is used for training

For an n-input, m-output function, computing the full Jacobian by individual JVPs requires n input basis vectors; computing it by individual VJPs requires m output basis vectors. In the common case m = 1, one VJP with output weight 1 returns the entire gradient. For a network with many parameters, forward mode would require one direction per parameter to obtain the same gradient that way.

A sweep is not a unit of runtime: the cost depends on the sizes of intermediate values and the derivative rules. When every operation has a derivative rule comparable in cost to its original computation, a JVP or VJP usually costs a small multiple of the original evaluation. Reverse mode also needs some values from the forward pass. For instance, multiplication needs both original operands, while the exponential function can use its original result. Saving these values consumes memory; recomputing them during backward saves memory at the cost of additional work. This trade-off is revisited in Section 19.

AD differs from symbolic differentiation (manipulation of a formula into a derivative formula) and finite differences (approximation using nearby numerical evaluations). AD differentiates the operations used to evaluate a function using the chain rule. Its computations still incur floating-point rounding error.

Complete Exercise 1 before proceeding if you want to check the distinction between JVP and VJP.

## 5. Building and testing a scalar AD engine

The first implementation is a scalar engine. Each node needs a numerical value, the identities of the operands that produced it, the operation or data needed to differentiate that operation, and a place to accumulate its derivative. Input nodes and constants have no producing operation. Two input nodes with equal numerical values are still distinct variables; two references to the same node refer to the same variable.

For instance, the node representing $`z=xy`$ needs the original values of x and y to calculate its local derivatives. If x or y can change between forward and backward, the engine must save those original values or prohibit such changes. Use whichever design is simpler for your implementation.

A backward pass needs to find all nodes on which the chosen output depends and order them so that every operation is processed after its users. This can be done by a graph traversal. Think about how a shared node should be handled during that traversal, and separately how repeated operands should be handled inside an operation.

When running backward more than once, distinguish the derivatives computed during the current pass from any gradients deliberately saved from previous passes. Reusing stale derivative accumulators on intermediate nodes would cause later passes to propagate old contributions again. Your engine may simply reset all reachable accumulators at the start of each pass.

For a smooth scalar function L, a useful independent test is the central finite difference in direction v:

```math
\frac{L(x+hv)-L(x-hv)}{2h}\approx \nabla L(x)^Tv.
```

Here h is a positive step size. Taylor expansion gives an error of order $`h^2`$ if the third directional derivative is bounded near x. Making h extremely small is not necessarily better: subtracting nearly equal floating-point results loses precision, and division by h amplifies the numerical error. Exercise 3 investigates both effects.

At a point where a function is not differentiable, the derivative in the classical sense need not exist. For example, the function $`\max(0,x)`$ has no derivative at zero. A framework may choose a particular backward value there; that is a convention, not a proof of differentiability. Test smooth points when checking analytical derivatives by finite differences.

Complete Exercises 2 and 3.

## 6. How a tensor is stored

Mathematically, a tensor here is just a multidimensional array of real numbers. A rank-k tensor of shape $`(n_0,\ldots,n_{k-1})`$ has k axes (index positions), with axis j containing $`n_j`$ entries. We use zero-based indices for implementation.

A framework does not need to store a separate multidimensional object for each tensor. It can use a one-dimensional buffer of numbers (the **storage**) and metadata that maps a multidimensional index into the buffer:

- Shape: the length of each axis.
- Stride: the change in the storage index when the corresponding tensor index increases by one.
- Storage offset: the storage index corresponding to the all-zero tensor index.

We measure strides and offsets in elements, not bytes. If the offset is o and the strides are $`s_0,\ldots,s_{k-1}`$, then index $`(i_0,\ldots,i_{k-1})`$ refers to storage location

```math
o+\sum_{j=0}^{k-1}i_js_j.
```

All indices must be in bounds. For a contiguous row-major tensor, the last index varies fastest and successive elements in that logical order occupy successive storage locations.

### Transposition and slicing without copying

Take a buffer [0, 1, 2, 3, 4, 5]. It can represent a contiguous matrix A of shape (2, 3), stride (3, 1) and offset 0:

```math
A=\begin{pmatrix}0&1&2\\3&4&5\end{pmatrix}.
```

For example, A[1, 2] uses storage index 1 times 3 plus 2 times 1, which is 5.

Transposing A gives a matrix of shape (3, 2). Instead of moving data, exchange the strides as well as the shape:

```math
A^T=\begin{pmatrix}0&3\\1&4\\2&5\end{pmatrix}.
```

Now the strides are (1, 3), the offset remains 0, and index (2, 1) again refers to location 5. The storage is unchanged. Such a tensor, which refers to existing storage with different metadata, is called a **view**.

The second column of A is another view. Its shape is (2,), offset 1, and stride 3, giving values [1, 4]. Here (2,) denotes a one-dimensional shape with two entries.

The transposed matrix is not contiguous in row-major order: its logical sequence is [0, 3, 1, 4, 2, 5], not the order of the buffer. Making it contiguous requires copying those values in logical order into a new buffer. A reshape changes the shape while preserving the logical sequence. It can be implemented as a view only if the sequence can be described by appropriate strides for the new shape. In PyTorch, view requires compatible strides; reshape may copy; contiguous returns a contiguous tensor, copying when necessary.

If two tensors refer to overlapping storage, they are said to **alias**. Changing an element through one view can change the other. In an AD system, this also raises the possibility of modifying a forward value needed later for differentiation. For the first descriptor implementation, shared immutable storage is sufficient.

## 7. Broadcasting, summation and indexed access

These operations are important because they reuse input values. Their backward rules must add the contributions from all uses, just as our scalar graph did.

### Broadcasting

Broadcasting is a rule for applying an elementwise operation to operands of different shapes. Align shapes from the right; treat missing leading axes as having length 1. On each aligned axis the two lengths must be equal or one must be 1. An operand of length 1 is reused at every position of that axis in the output.

For example, adding a vector b of shape (3,) to a matrix X of shape (2, 3) means adding b to each row. The vector can be represented as an expanded view with shape (2, 3) and strides (0, 1). Changing the first index does not change the storage location. An expanded view therefore need not contain a separate copy of b for each row.

The backward rule follows from the definition. Write $`Y_{ij}=X_{ij}+b_j`$ and suppose the derivative of a scalar loss with respect to $`Y_{ij}`$ is $`U_{ij}`$. b_j`$ is used in both rows; applying the chain rule gives

```math
\frac{\partial L}{\partial b_j}=\sum_{i=0}^{1}U_{ij}.
```

For instance, if U has rows [1, 2, 3] and [4, 5, 6], the bias gradient is [5, 7, 9]. The gradient with respect to X is U because each entry of X is used once.

Broadcasting therefore requires summing backward contributions over axes where input entries were repeated. Missing leading axes must also be removed to recover the original shape. An in-place write to a single logical element of an expanded tensor is potentially ambiguous because several logical elements may refer to the same storage location.

### Reductions

A reduction combines entries along one or more axes, such as summing a matrix over its first axis to obtain a vector of column sums. If $`y_j=\sum_i X_{ij}`$, then an output derivative $`u_j`$ contributes that same value to every $`X_{ij}`$. The backward rule for sum thus expands the derivative over the reduced axis. For mean it additionally divides by the number of summed entries. If the reduction retained the axis with length 1 (`keepdim` in PyTorch), the shape calculation is simpler, but the derivative is the same.

### Indexed access

A gather selects entries of an array by index. For example, let e have three scalar entries and take $`y=(e_1,e_1,e_0)`$, using zero-based indices. If the derivative with respect to y is (2, 5, 7), then the derivative with respect to e is (7, 7, 0). The value at index 1 receives both 2 and 5, index 0 receives 7, and index 2 was not used.

This backward operation is often called **scatter-add**: write each contribution to its original index by addition. It is not a scatter that overwrites the previous value. In Section 4 this will be the backward rule for selecting rows of an embedding table.

### Matrix operations

The derivative of a matrix operation is a linear map on matrix perturbations. For example, for $`Y=AB`$ the product rule gives $`dY=(dA)B+A(dB)`$. Given an output gradient U, the input gradients are obtained by expressing $`\operatorname{tr}(U^T dY)`$ as a sum of Frobenius inner products with dA and dB. You already used exactly this argument for factorized bigrams. Exercise 5 applies it to a matrix multiplication, bias addition and nonlinear function composed together.

A tensor-level AD engine treats such an operation as one node and implements its backward rule in terms of tensor operations. This does not change the chain rule; it changes the size and granularity of the computations represented by the graph.

Complete Exercises 4 and 5.

## 8. Numerical stability and PyTorch behavior

### Log-softmax

For a nonempty vector z of finite logits, the definition of log-softmax is

```math
\log p_i=z_i-\log\sum_j\exp(z_j).
```

Computing the exponential directly can overflow. For example, exp(1000) is too large for a float64. Set $`m=\max_j z_j`$, and first subtract m from every logit. Then

```math
\begin{aligned}
\operatorname{LSE}(z)&=m+\log\sum_j\exp(z_j-m),\\
\log p_i&=(z_i-m)-\log\sum_j\exp(z_j-m).
\end{aligned}
```

LSE abbreviates log-sum-exp. The shifted exponent arguments are nonpositive and at least one is zero, so the sum is at least one and no individual exponential overflows. The second line is preferable to subtracting the rounded value of LSE from # 3. Automatic differentiation and tensor abstractions

In Section 2 we derived the gradients of the factorized bigram model by hand and checked them against PyTorch. This section asks how PyTorch obtained those gradients. We will also study how a tensor is represented in memory, since the derivative of an operation such as broadcasting depends on how its inputs are reused.

We assume the matrix calculus in the vector calculus appendix: the derivative as a linear map, the chain rule, and gradients defined through inner products. The new material starts with differentiation of a sequence of computations.

## 1. A computational graph

Consider the function

```math
L(x,y)=xy(xy+y).
```

An implementation can evaluate it using three operations:

```math
p=xy,\qquad q=p+y,\qquad L=pq.
```

The variables x and y are inputs; p and q are intermediate values; L is the output. We can represent the dependencies as a graph. A **node** represents a computed value, and an arrow from one node to another means the first value is an operand in the computation of the second. Here are all the arrows:

| Computed value | Operands |
| --- | --- |
| p | x, y |
| q | p, y |
| L | p, q |

Notice that p is used twice: to calculate q and to calculate L directly. Likewise y participates in two operations. This is what makes the graph different from a simple chain of function compositions.

The graph is directed (arrows run from inputs to results) and acyclic (a value cannot depend on itself in this particular execution). Such a graph is called a **directed acyclic graph**, or DAG. An ordering in which every operand appears before the operation that uses it is called a **topological order**. For this example, x, y, p, q, L is one such order.

Evaluating the operations in that order is the **forward pass**. At x = 2 and y = 3, the intermediate values are p = 6, q = 9 and L = 54. We will use this same example throughout the next few subsections.

## 2. Forward-mode automatic differentiation

Suppose we want to compute how L changes when x and y change in direction $`(v_x,v_y)`$. Introduce a real scalar $`\epsilon`$ and replace the inputs by $`x+\epsilon v_x`$ and $`y+\epsilon v_y`$. For any computed value a, define

```math
\dot a=\left.\frac{d a(\epsilon)}{d\epsilon}\right|_{\epsilon=0}.
```

Thus $`\dot x=v_x`$ and $`\dot y=v_y`$. The dotted quantity is called a **tangent**: it is the first-order change in that value for the chosen input direction, not a change in the value itself.

Applying the product and sum rules to the three operations gives

```math
\begin{aligned}
\dot p &= y\dot x+x\dot y,\\
\dot q &= \dot p+\dot y,\\
\dot L &= q\dot p+p\dot q.
\end{aligned}
```

To calculate the partial derivative with respect to x, choose $`(\dot x,\dot y)=(1,0)`$. At the input values above this produces $`\dot p=3`$, $`\dot q=3`$ and $`\dot L=45`$. Choosing $`(0,1)`$ instead gives $`\dot p=2`$, $`\dot q=3`$ and $`\dot L=36`$.

The original numerical values (x, y, p, q, L) are sometimes called **primal values**, to distinguish them from their tangents. Forward-mode automatic differentiation (AD) computes each primal value and its tangent in forward order. It only needs the derivative rule for each individual operation, such as multiplication or addition. It does not need an explicit formula for the derivative of the entire function.

For a general differentiable function $`f:\mathbb{R}^n\to\mathbb{R}^m`$ and an input direction $`v\in\mathbb{R}^n`$, the resulting output tangent is

```math
Df(x)[v]=J_f(x)v.
```

This is a **Jacobian-vector product**, abbreviated JVP. We use the convention that the Jacobian has m rows and n columns. One forward-mode sweep computes one JVP without having to construct the Jacobian.

## 3. Reverse-mode automatic differentiation

Forward mode is useful for a single input direction. In training a neural network, however, we generally have a scalar loss and want its partial derivative with respect to every parameter. Reverse mode obtains all of those derivatives in a single backward sweep.

### What does a backward derivative mean?

For each graph node a, write $`\bar a`$ for the derivative of the final scalar output L with respect to that node's value. More precisely, imagine replacing the computation of a by an independent variable, leaving its downstream computations unchanged; $`\bar a`$ is the derivative of the resulting output with respect to that independent variable, evaluated at the original forward values. If there are multiple paths from a to L, all of them contribute.

In particular, $`\bar L=1`$. This is simply the derivative of L with respect to itself.

The bar notation denotes a derivative of the final output, whereas an ordinary local partial derivative refers only to one operation. For example, for the operation $`L=pq`$, its partial derivative with respect to p **holding q fixed** is q. That is not the full derivative $`\bar p`$, because q itself depends on p.

### Worked example

Start at x = 2, y = 3, with p = 6, q = 9 and L = 54. Initially every derivative accumulator is zero except $`\bar L=1`$. Visit the operations in the reverse of the forward order:

**Operation 1: L = pq.** Holding each operand fixed while differentiating with respect to the other gives local partial derivatives q and p. Therefore L contributes 9 to $`\bar p`$ and 6 to $`\bar q`$.

**Operation 2: q = p + y.** We now know that a unit change in q changes L by 6 to first order. A unit change in either operand changes q by 1. The chain rule therefore contributes another 6 to $`\bar p`$ and 6 to $`\bar y`$.

**Operation 3: p = xy.** All uses of p have now been processed. Its accumulated derivative is 9 + 6 = 15. The local partial derivatives of p with respect to x and y are y = 3 and x = 2. This operation contributes 45 to $`\bar x`$ and another 30 to $`\bar y`$.

The accumulator values after each step are:

| Step | x | y | p | q | L |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initialize | 0 | 0 | 0 | 0 | 1 |
| Process L | 0 | 0 | 9 | 6 | 1 |
| Process q | 0 | 6 | 15 | 6 | 1 |
| Process p | 45 | 36 | 15 | 6 | 1 |

The gradient with respect to the original inputs is (45, 36), agreeing with the two forward-mode calculations. As another check, expanding the original expression gives $`L=x^2y^2+xy^2`$; ordinary differentiation yields the same result.

The purpose of the graph is to make this procedure mechanical. The algorithm does not need to expand L or know that the graph represents a polynomial.

### General backward rule

Suppose a node z is computed by an operation $`\phi`$ with scalar operands $`a_1,\ldots,a_k`$. For each operand occurrence, add the following quantity to that operand's derivative accumulator:

```math
\bar a_j\ \leftarrow\ \bar a_j+\bar z\frac{\partial\phi}{\partial a_j}(a_1,\ldots,a_k).
```

The partial derivative treats the operands of this operation as independent arguments. The update is an addition, not an assignment, because the operand may also be used elsewhere.

For example, for $`z=a+a`$, addition has two arguments with local derivative 1 each. Even though both arguments refer to the same node, they each contribute $`\bar z`$ to $`\bar a`$. A graph traversal may visit a node once, but the differentiation rule must account for each operand occurrence.

Reverse topological order guarantees that, when a node is processed, all operations using it have already contributed to its accumulator. This is why we did not process p immediately after L in the worked example.

## 4. Reverse mode for vector-valued operations

The preceding example used only scalar operations. A neural network normally operates on vectors and matrices. We want a single backward rule for a matrix multiplication, rather than representing it by thousands of scalar nodes.

Let $`y=f(x)`$, where $`x\in\mathbb{R}^n`$ and $`y\in\mathbb{R}^m`$. Suppose a scalar loss L depends on y. Denote the already-computed gradient with respect to y by $`u=\nabla_y L`$. The chain rule gives

```math
dL=u^Tdy=u^TJ_f(x)dx.
```

Writing this as $`dL=(\nabla_x L)^Tdx`$ gives

```math
\nabla_x L=J_f(x)^Tu.
```

The operation that maps u to this input gradient is called a **vector-Jacobian product** (VJP). The name comes from the row-vector expression $`u^TJ_f`$; we write its transpose because our gradients are column vectors. The same operation is called the **pullback** or adjoint of the derivative:

```math
Df(x)^*[u]=J_f(x)^Tu.
```

A cotangent is a linear functional on tangent vectors. Here we represent it by the vector u using the Euclidean inner product, so its action on a tangent dy is $`u^Tdy`$. For a matrix-valued node we represent it by a matrix of the same shape, acting through the Frobenius inner product. In scalar-loss reverse mode, these cotangents are just the gradients being propagated backward.

A VJP can also be evaluated with an arbitrary u even when no particular scalar loss has been specified: it is the gradient with respect to x of the scalar function $`u^Tf(x)`$, with u held fixed.

### Example: one function, two derivative products

Let $`x=(x_1,x_2)^T`$ and

```math
f(x)=\begin{pmatrix}x_1x_2\\x_1+x_2\end{pmatrix}.
```

At x = (2, 3), the Jacobian is

```math
J_f(x)=\begin{pmatrix}3&2\\1&1\end{pmatrix}.
```

For input direction v = (1, -1), the JVP is (1, 0). For output cotangent u = (2, 4), the VJP is (10, 8). Notice that both calculations give the same scalar when paired with the other vector:

```math
u^T(J_fv)=(J_f^Tu)^Tv=2.
```

This is the adjoint identity. It holds for any v and u, and is a useful numerical test of two independently implemented derivative rules. It tests consistency between the rules, not their correctness in isolation.

We constructed the Jacobian here to make the distinction explicit. An implementation normally computes the products from the local derivative rules, avoiding the matrix itself.

### More than one operand

For an operation $`z=\phi(a,b)`$, let $`D_a\phi`$ and $`D_b\phi`$ denote derivatives with respect to each argument separately, with the other argument fixed. A perturbation of both inputs produces

```math
dz=D_a\phi[da]+D_b\phi[db].
```

Given the output gradient $`\bar z`$, the general reverse rule is to add $`D_a\phi^*[\bar z]`$ to $`\bar a`$ and $`D_b\phi^*[\bar z]`$ to $`\bar b`$. This is the scalar backward rule in subsection 3 with ordinary multiplication replaced by the adjoint of a linear map. It applies to matrices and higher-order tensors as well as vectors.

### Why reverse mode is used for training

For an n-input, m-output function, computing the full Jacobian by individual JVPs requires n input basis vectors; computing it by individual VJPs requires m output basis vectors. In the common case m = 1, one VJP with output weight 1 returns the entire gradient. For a network with many parameters, forward mode would require one direction per parameter to obtain the same gradient that way.

A sweep is not a unit of runtime: the cost depends on the sizes of intermediate values and the derivative rules. When every operation has a derivative rule comparable in cost to its original computation, a JVP or VJP usually costs a small multiple of the original evaluation. Reverse mode also needs some values from the forward pass. For instance, multiplication needs both original operands, while the exponential function can use its original result. Saving these values consumes memory; recomputing them during backward saves memory at the cost of additional work. This trade-off is revisited in Section 19.

AD differs from symbolic differentiation (manipulation of a formula into a derivative formula) and finite differences (approximation using nearby numerical evaluations). AD differentiates the operations used to evaluate a function using the chain rule. Its computations still incur floating-point rounding error.

Complete Exercise 1 before proceeding if you want to check the distinction between JVP and VJP.

## 5. Building and testing a scalar AD engine

The first implementation is a scalar engine. Each node needs a numerical value, the identities of the operands that produced it, the operation or data needed to differentiate that operation, and a place to accumulate its derivative. Input nodes and constants have no producing operation. Two input nodes with equal numerical values are still distinct variables; two references to the same node refer to the same variable.

For instance, the node representing $`z=xy`$ needs the original values of x and y to calculate its local derivatives. If x or y can change between forward and backward, the engine must save those original values or prohibit such changes. Use whichever design is simpler for your implementation.

A backward pass needs to find all nodes on which the chosen output depends and order them so that every operation is processed after its users. This can be done by a graph traversal. Think about how a shared node should be handled during that traversal, and separately how repeated operands should be handled inside an operation.

When running backward more than once, distinguish the derivatives computed during the current pass from any gradients deliberately saved from previous passes. Reusing stale derivative accumulators on intermediate nodes would cause later passes to propagate old contributions again. Your engine may simply reset all reachable accumulators at the start of each pass.

For a smooth scalar function L, a useful independent test is the central finite difference in direction v:

```math
\frac{L(x+hv)-L(x-hv)}{2h}\approx \nabla L(x)^Tv.
```

Here h is a positive step size. Taylor expansion gives an error of order $`h^2`$ if the third directional derivative is bounded near x. Making h extremely small is not necessarily better: subtracting nearly equal floating-point results loses precision, and division by h amplifies the numerical error. Exercise 3 investigates both effects.

At a point where a function is not differentiable, the derivative in the classical sense need not exist. For example, the function $`\max(0,x)`$ has no derivative at zero. A framework may choose a particular backward value there; that is a convention, not a proof of differentiability. Test smooth points when checking analytical derivatives by finite differences.

Complete Exercises 2 and 3.

## 6. How a tensor is stored

Mathematically, a tensor here is just a multidimensional array of real numbers. A rank-k tensor of shape $`(n_0,\ldots,n_{k-1})`$ has k axes (index positions), with axis j containing $`n_j`$ entries. We use zero-based indices for implementation.

A framework does not need to store a separate multidimensional object for each tensor. It can use a one-dimensional buffer of numbers (the **storage**) and metadata that maps a multidimensional index into the buffer:

- Shape: the length of each axis.
- Stride: the change in the storage index when the corresponding tensor index increases by one.
- Storage offset: the storage index corresponding to the all-zero tensor index.

We measure strides and offsets in elements, not bytes. If the offset is o and the strides are $`s_0,\ldots,s_{k-1}`$, then index $`(i_0,\ldots,i_{k-1})`$ refers to storage location

```math
o+\sum_{j=0}^{k-1}i_js_j.
```

All indices must be in bounds. For a contiguous row-major tensor, the last index varies fastest and successive elements in that logical order occupy successive storage locations.

### Transposition and slicing without copying

Take a buffer [0, 1, 2, 3, 4, 5]. It can represent a contiguous matrix A of shape (2, 3), stride (3, 1) and offset 0:

```math
A=\begin{pmatrix}0&1&2\\3&4&5\end{pmatrix}.
```

For example, A[1, 2] uses storage index 1 times 3 plus 2 times 1, which is 5.

Transposing A gives a matrix of shape (3, 2). Instead of moving data, exchange the strides as well as the shape:

```math
A^T=\begin{pmatrix}0&3\\1&4\\2&5\end{pmatrix}.
```

Now the strides are (1, 3), the offset remains 0, and index (2, 1) again refers to location 5. The storage is unchanged. Such a tensor, which refers to existing storage with different metadata, is called a **view**.

The second column of A is another view. Its shape is (2,), offset 1, and stride 3, giving values [1, 4]. Here (2,) denotes a one-dimensional shape with two entries.

The transposed matrix is not contiguous in row-major order: its logical sequence is [0, 3, 1, 4, 2, 5], not the order of the buffer. Making it contiguous requires copying those values in logical order into a new buffer. A reshape changes the shape while preserving the logical sequence. It can be implemented as a view only if the sequence can be described by appropriate strides for the new shape. In PyTorch, view requires compatible strides; reshape may copy; contiguous returns a contiguous tensor, copying when necessary.

If two tensors refer to overlapping storage, they are said to **alias**. Changing an element through one view can change the other. In an AD system, this also raises the possibility of modifying a forward value needed later for differentiation. For the first descriptor implementation, shared immutable storage is sufficient.

## 7. Broadcasting, summation and indexed access

These operations are important because they reuse input values. Their backward rules must add the contributions from all uses, just as our scalar graph did.

### Broadcasting

Broadcasting is a rule for applying an elementwise operation to operands of different shapes. Align shapes from the right; treat missing leading axes as having length 1. On each aligned axis the two lengths must be equal or one must be 1. An operand of length 1 is reused at every position of that axis in the output.

For example, adding a vector b of shape (3,) to a matrix X of shape (2, 3) means adding b to each row. The vector can be represented as an expanded view with shape (2, 3) and strides (0, 1). Changing the first index does not change the storage location. An expanded view therefore need not contain a separate copy of b for each row.

The backward rule follows from the definition. Write $`Y_{ij}=X_{ij}+b_j`$ and suppose the derivative of a scalar loss with respect to $`Y_{ij}`$ is $`U_{ij}`$. For any j, # 3. Automatic differentiation and tensor abstractions

In Section 2 we derived the gradients of the factorized bigram model by hand and checked them against PyTorch. This section asks how PyTorch obtained those gradients. We will also study how a tensor is represented in memory, since the derivative of an operation such as broadcasting depends on how its inputs are reused.

We assume the matrix calculus in the vector calculus appendix: the derivative as a linear map, the chain rule, and gradients defined through inner products. The new material starts with differentiation of a sequence of computations.

## 1. A computational graph

Consider the function

```math
L(x,y)=xy(xy+y).
```

An implementation can evaluate it using three operations:

```math
p=xy,\qquad q=p+y,\qquad L=pq.
```

The variables x and y are inputs; p and q are intermediate values; L is the output. We can represent the dependencies as a graph. A **node** represents a computed value, and an arrow from one node to another means the first value is an operand in the computation of the second. Here are all the arrows:

| Computed value | Operands |
| --- | --- |
| p | x, y |
| q | p, y |
| L | p, q |

Notice that p is used twice: to calculate q and to calculate L directly. Likewise y participates in two operations. This is what makes the graph different from a simple chain of function compositions.

The graph is directed (arrows run from inputs to results) and acyclic (a value cannot depend on itself in this particular execution). Such a graph is called a **directed acyclic graph**, or DAG. An ordering in which every operand appears before the operation that uses it is called a **topological order**. For this example, x, y, p, q, L is one such order.

Evaluating the operations in that order is the **forward pass**. At x = 2 and y = 3, the intermediate values are p = 6, q = 9 and L = 54. We will use this same example throughout the next few subsections.

## 2. Forward-mode automatic differentiation

Suppose we want to compute how L changes when x and y change in direction $`(v_x,v_y)`$. Introduce a real scalar $`\epsilon`$ and replace the inputs by $`x+\epsilon v_x`$ and $`y+\epsilon v_y`$. For any computed value a, define

```math
\dot a=\left.\frac{d a(\epsilon)}{d\epsilon}\right|_{\epsilon=0}.
```

Thus $`\dot x=v_x`$ and $`\dot y=v_y`$. The dotted quantity is called a **tangent**: it is the first-order change in that value for the chosen input direction, not a change in the value itself.

Applying the product and sum rules to the three operations gives

```math
\begin{aligned}
\dot p &= y\dot x+x\dot y,\\
\dot q &= \dot p+\dot y,\\
\dot L &= q\dot p+p\dot q.
\end{aligned}
```

To calculate the partial derivative with respect to x, choose $`(\dot x,\dot y)=(1,0)`$. At the input values above this produces $`\dot p=3`$, $`\dot q=3`$ and $`\dot L=45`$. Choosing $`(0,1)`$ instead gives $`\dot p=2`$, $`\dot q=3`$ and $`\dot L=36`$.

The original numerical values (x, y, p, q, L) are sometimes called **primal values**, to distinguish them from their tangents. Forward-mode automatic differentiation (AD) computes each primal value and its tangent in forward order. It only needs the derivative rule for each individual operation, such as multiplication or addition. It does not need an explicit formula for the derivative of the entire function.

For a general differentiable function $`f:\mathbb{R}^n\to\mathbb{R}^m`$ and an input direction $`v\in\mathbb{R}^n`$, the resulting output tangent is

```math
Df(x)[v]=J_f(x)v.
```

This is a **Jacobian-vector product**, abbreviated JVP. We use the convention that the Jacobian has m rows and n columns. One forward-mode sweep computes one JVP without having to construct the Jacobian.

## 3. Reverse-mode automatic differentiation

Forward mode is useful for a single input direction. In training a neural network, however, we generally have a scalar loss and want its partial derivative with respect to every parameter. Reverse mode obtains all of those derivatives in a single backward sweep.

### What does a backward derivative mean?

For each graph node a, write $`\bar a`$ for the derivative of the final scalar output L with respect to that node's value. More precisely, imagine replacing the computation of a by an independent variable, leaving its downstream computations unchanged; $`\bar a`$ is the derivative of the resulting output with respect to that independent variable, evaluated at the original forward values. If there are multiple paths from a to L, all of them contribute.

In particular, $`\bar L=1`$. This is simply the derivative of L with respect to itself.

The bar notation denotes a derivative of the final output, whereas an ordinary local partial derivative refers only to one operation. For example, for the operation $`L=pq`$, its partial derivative with respect to p **holding q fixed** is q. That is not the full derivative $`\bar p`$, because q itself depends on p.

### Worked example

Start at x = 2, y = 3, with p = 6, q = 9 and L = 54. Initially every derivative accumulator is zero except $`\bar L=1`$. Visit the operations in the reverse of the forward order:

**Operation 1: L = pq.** Holding each operand fixed while differentiating with respect to the other gives local partial derivatives q and p. Therefore L contributes 9 to $`\bar p`$ and 6 to $`\bar q`$.

**Operation 2: q = p + y.** We now know that a unit change in q changes L by 6 to first order. A unit change in either operand changes q by 1. The chain rule therefore contributes another 6 to $`\bar p`$ and 6 to $`\bar y`$.

**Operation 3: p = xy.** All uses of p have now been processed. Its accumulated derivative is 9 + 6 = 15. The local partial derivatives of p with respect to x and y are y = 3 and x = 2. This operation contributes 45 to $`\bar x`$ and another 30 to $`\bar y`$.

The accumulator values after each step are:

| Step | x | y | p | q | L |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initialize | 0 | 0 | 0 | 0 | 1 |
| Process L | 0 | 0 | 9 | 6 | 1 |
| Process q | 0 | 6 | 15 | 6 | 1 |
| Process p | 45 | 36 | 15 | 6 | 1 |

The gradient with respect to the original inputs is (45, 36), agreeing with the two forward-mode calculations. As another check, expanding the original expression gives $`L=x^2y^2+xy^2`$; ordinary differentiation yields the same result.

The purpose of the graph is to make this procedure mechanical. The algorithm does not need to expand L or know that the graph represents a polynomial.

### General backward rule

Suppose a node z is computed by an operation $`\phi`$ with scalar operands $`a_1,\ldots,a_k`$. For each operand occurrence, add the following quantity to that operand's derivative accumulator:

```math
\bar a_j\ \leftarrow\ \bar a_j+\bar z\frac{\partial\phi}{\partial a_j}(a_1,\ldots,a_k).
```

The partial derivative treats the operands of this operation as independent arguments. The update is an addition, not an assignment, because the operand may also be used elsewhere.

For example, for $`z=a+a`$, addition has two arguments with local derivative 1 each. Even though both arguments refer to the same node, they each contribute $`\bar z`$ to $`\bar a`$. A graph traversal may visit a node once, but the differentiation rule must account for each operand occurrence.

Reverse topological order guarantees that, when a node is processed, all operations using it have already contributed to its accumulator. This is why we did not process p immediately after L in the worked example.

## 4. Reverse mode for vector-valued operations

The preceding example used only scalar operations. A neural network normally operates on vectors and matrices. We want a single backward rule for a matrix multiplication, rather than representing it by thousands of scalar nodes.

Let $`y=f(x)`$, where $`x\in\mathbb{R}^n`$ and $`y\in\mathbb{R}^m`$. Suppose a scalar loss L depends on y. Denote the already-computed gradient with respect to y by $`u=\nabla_y L`$. The chain rule gives

```math
dL=u^Tdy=u^TJ_f(x)dx.
```

Writing this as $`dL=(\nabla_x L)^Tdx`$ gives

```math
\nabla_x L=J_f(x)^Tu.
```

The operation that maps u to this input gradient is called a **vector-Jacobian product** (VJP). The name comes from the row-vector expression $`u^TJ_f`$; we write its transpose because our gradients are column vectors. The same operation is called the **pullback** or adjoint of the derivative:

```math
Df(x)^*[u]=J_f(x)^Tu.
```

A cotangent is a linear functional on tangent vectors. Here we represent it by the vector u using the Euclidean inner product, so its action on a tangent dy is $`u^Tdy`$. For a matrix-valued node we represent it by a matrix of the same shape, acting through the Frobenius inner product. In scalar-loss reverse mode, these cotangents are just the gradients being propagated backward.

A VJP can also be evaluated with an arbitrary u even when no particular scalar loss has been specified: it is the gradient with respect to x of the scalar function $`u^Tf(x)`$, with u held fixed.

### Example: one function, two derivative products

Let $`x=(x_1,x_2)^T`$ and

```math
f(x)=\begin{pmatrix}x_1x_2\\x_1+x_2\end{pmatrix}.
```

At x = (2, 3), the Jacobian is

```math
J_f(x)=\begin{pmatrix}3&2\\1&1\end{pmatrix}.
```

For input direction v = (1, -1), the JVP is (1, 0). For output cotangent u = (2, 4), the VJP is (10, 8). Notice that both calculations give the same scalar when paired with the other vector:

```math
u^T(J_fv)=(J_f^Tu)^Tv=2.
```

This is the adjoint identity. It holds for any v and u, and is a useful numerical test of two independently implemented derivative rules. It tests consistency between the rules, not their correctness in isolation.

We constructed the Jacobian here to make the distinction explicit. An implementation normally computes the products from the local derivative rules, avoiding the matrix itself.

### More than one operand

For an operation $`z=\phi(a,b)`$, let $`D_a\phi`$ and $`D_b\phi`$ denote derivatives with respect to each argument separately, with the other argument fixed. A perturbation of both inputs produces

```math
dz=D_a\phi[da]+D_b\phi[db].
```

Given the output gradient $`\bar z`$, the general reverse rule is to add $`D_a\phi^*[\bar z]`$ to $`\bar a`$ and $`D_b\phi^*[\bar z]`$ to $`\bar b`$. This is the scalar backward rule in subsection 3 with ordinary multiplication replaced by the adjoint of a linear map. It applies to matrices and higher-order tensors as well as vectors.

### Why reverse mode is used for training

For an n-input, m-output function, computing the full Jacobian by individual JVPs requires n input basis vectors; computing it by individual VJPs requires m output basis vectors. In the common case m = 1, one VJP with output weight 1 returns the entire gradient. For a network with many parameters, forward mode would require one direction per parameter to obtain the same gradient that way.

A sweep is not a unit of runtime: the cost depends on the sizes of intermediate values and the derivative rules. When every operation has a derivative rule comparable in cost to its original computation, a JVP or VJP usually costs a small multiple of the original evaluation. Reverse mode also needs some values from the forward pass. For instance, multiplication needs both original operands, while the exponential function can use its original result. Saving these values consumes memory; recomputing them during backward saves memory at the cost of additional work. This trade-off is revisited in Section 19.

AD differs from symbolic differentiation (manipulation of a formula into a derivative formula) and finite differences (approximation using nearby numerical evaluations). AD differentiates the operations used to evaluate a function using the chain rule. Its computations still incur floating-point rounding error.

Complete Exercise 1 before proceeding if you want to check the distinction between JVP and VJP.

## 5. Building and testing a scalar AD engine

The first implementation is a scalar engine. Each node needs a numerical value, the identities of the operands that produced it, the operation or data needed to differentiate that operation, and a place to accumulate its derivative. Input nodes and constants have no producing operation. Two input nodes with equal numerical values are still distinct variables; two references to the same node refer to the same variable.

For instance, the node representing $`z=xy`$ needs the original values of x and y to calculate its local derivatives. If x or y can change between forward and backward, the engine must save those original values or prohibit such changes. Use whichever design is simpler for your implementation.

A backward pass needs to find all nodes on which the chosen output depends and order them so that every operation is processed after its users. This can be done by a graph traversal. Think about how a shared node should be handled during that traversal, and separately how repeated operands should be handled inside an operation.

When running backward more than once, distinguish the derivatives computed during the current pass from any gradients deliberately saved from previous passes. Reusing stale derivative accumulators on intermediate nodes would cause later passes to propagate old contributions again. Your engine may simply reset all reachable accumulators at the start of each pass.

For a smooth scalar function L, a useful independent test is the central finite difference in direction v:

```math
\frac{L(x+hv)-L(x-hv)}{2h}\approx \nabla L(x)^Tv.
```

Here h is a positive step size. Taylor expansion gives an error of order $`h^2`$ if the third directional derivative is bounded near x. Making h extremely small is not necessarily better: subtracting nearly equal floating-point results loses precision, and division by h amplifies the numerical error. Exercise 3 investigates both effects.

At a point where a function is not differentiable, the derivative in the classical sense need not exist. For example, the function $`\max(0,x)`$ has no derivative at zero. A framework may choose a particular backward value there; that is a convention, not a proof of differentiability. Test smooth points when checking analytical derivatives by finite differences.

Complete Exercises 2 and 3.

## 6. How a tensor is stored

Mathematically, a tensor here is just a multidimensional array of real numbers. A rank-k tensor of shape $`(n_0,\ldots,n_{k-1})`$ has k axes (index positions), with axis j containing $`n_j`$ entries. We use zero-based indices for implementation.

A framework does not need to store a separate multidimensional object for each tensor. It can use a one-dimensional buffer of numbers (the **storage**) and metadata that maps a multidimensional index into the buffer:

- Shape: the length of each axis.
- Stride: the change in the storage index when the corresponding tensor index increases by one.
- Storage offset: the storage index corresponding to the all-zero tensor index.

We measure strides and offsets in elements, not bytes. If the offset is o and the strides are $`s_0,\ldots,s_{k-1}`$, then index $`(i_0,\ldots,i_{k-1})`$ refers to storage location

```math
o+\sum_{j=0}^{k-1}i_js_j.
```

All indices must be in bounds. For a contiguous row-major tensor, the last index varies fastest and successive elements in that logical order occupy successive storage locations.

### Transposition and slicing without copying

Take a buffer [0, 1, 2, 3, 4, 5]. It can represent a contiguous matrix A of shape (2, 3), stride (3, 1) and offset 0:

```math
A=\begin{pmatrix}0&1&2\\3&4&5\end{pmatrix}.
```

For example, A[1, 2] uses storage index 1 times 3 plus 2 times 1, which is 5.

Transposing A gives a matrix of shape (3, 2). Instead of moving data, exchange the strides as well as the shape:

```math
A^T=\begin{pmatrix}0&3\\1&4\\2&5\end{pmatrix}.
```

Now the strides are (1, 3), the offset remains 0, and index (2, 1) again refers to location 5. The storage is unchanged. Such a tensor, which refers to existing storage with different metadata, is called a **view**.

The second column of A is another view. Its shape is (2,), offset 1, and stride 3, giving values [1, 4]. Here (2,) denotes a one-dimensional shape with two entries.

The transposed matrix is not contiguous in row-major order: its logical sequence is [0, 3, 1, 4, 2, 5], not the order of the buffer. Making it contiguous requires copying those values in logical order into a new buffer. A reshape changes the shape while preserving the logical sequence. It can be implemented as a view only if the sequence can be described by appropriate strides for the new shape. In PyTorch, view requires compatible strides; reshape may copy; contiguous returns a contiguous tensor, copying when necessary.

If two tensors refer to overlapping storage, they are said to **alias**. Changing an element through one view can change the other. In an AD system, this also raises the possibility of modifying a forward value needed later for differentiation. For the first descriptor implementation, shared immutable storage is sufficient.

## 7. Broadcasting, summation and indexed access

These operations are important because they reuse input values. Their backward rules must add the contributions from all uses, just as our scalar graph did.

### Broadcasting

Broadcasting is a rule for applying an elementwise operation to operands of different shapes. Align shapes from the right; treat missing leading axes as having length 1. On each aligned axis the two lengths must be equal or one must be 1. An operand of length 1 is reused at every position of that axis in the output.

For example, adding a vector b of shape (3,) to a matrix X of shape (2, 3) means adding b to each row. The vector can be represented as an expanded view with shape (2, 3) and strides (0, 1). Changing the first index does not change the storage location. An expanded view therefore need not contain a separate copy of b for each row.

The backward rule follows from the definition. Write $`Y_{ij}=X_{ij}+b_j`$ and suppose the derivative of a scalar loss with respect to $`Y_{ij}`$ is $`U_{ij}`$. b_j`$ is used in both rows; applying the chain rule gives

```math
\frac{\partial L}{\partial b_j}=\sum_{i=0}^{1}U_{ij}.
```

For instance, if U has rows [1, 2, 3] and [4, 5, 6], the bias gradient is [5, 7, 9]. The gradient with respect to X is U because each entry of X is used once.

Broadcasting therefore requires summing backward contributions over axes where input entries were repeated. Missing leading axes must also be removed to recover the original shape. An in-place write to a single logical element of an expanded tensor is potentially ambiguous because several logical elements may refer to the same storage location.

### Reductions

A reduction combines entries along one or more axes, such as summing a matrix over its first axis to obtain a vector of column sums. If $`y_j=\sum_i X_{ij}`$, then an output derivative $`u_j`$ contributes that same value to every $`X_{ij}`$. The backward rule for sum thus expands the derivative over the reduced axis. For mean it additionally divides by the number of summed entries. If the reduction retained the axis with length 1 (keepdim in PyTorch), the shape calculation is simpler, but the derivative is the same.

### Indexed access

A gather selects entries of an array by index. For example, let e have three scalar entries and take $`y=(e_1,e_1,e_0)`$, using zero-based indices. If the derivative with respect to y is (2, 5, 7), then the derivative with respect to e is (7, 7, 0). The value at index 1 receives both 2 and 5, index 0 receives 7, and index 2 was not used.

This backward operation is often called **scatter-add**: write each contribution to its original index by addition. It is not a scatter that overwrites the previous value. In Section 4 this will be the backward rule for selecting rows of an embedding table.

### Matrix operations

The derivative of a matrix operation is a linear map on matrix perturbations. For example, for $`Y=AB`$ the product rule gives $`dY=(dA)B+A(dB)`$. Given an output gradient U, the input gradients are obtained by expressing $`\operatorname{tr}(U^T dY)`$ as a sum of Frobenius inner products with dA and dB. You already used exactly this argument for factorized bigrams. Exercise 5 applies it to a matrix multiplication, bias addition and nonlinear function composed together.

A tensor-level AD engine treats such an operation as one node and implements its backward rule in terms of tensor operations. This does not change the chain rule; it changes the size and granularity of the computations represented by the graph.

Complete Exercises 4 and 5.

## 8. Numerical stability and PyTorch behavior

### Log-softmax

For a nonempty vector z of finite logits, the definition of log-softmax is

```math
\log p_i=z_i-\log\sum_j\exp(z_j).
```

Computing the exponential directly can overflow. For example, exp(1000) is too large for a float64. Set $`m=\max_j z_j`$, and first subtract m from every logit. Then

```math
\begin{aligned}
\operatorname{LSE}(z)&=m+\log\sum_j\exp(z_j-m),\\
\log p_i&=(z_i-m)-\log\sum_j\exp(z_j-m).
\end{aligned}
```

LSE abbreviates log-sum-exp. The shifted exponent arguments are nonpositive and at least one is zero, so the sum is at least one and no individual exponential overflows. The second line is preferable to subtracting the rounded value of LSE z_i`$ when the logits share a large common offset. Extremely small probabilities may still underflow when exponentiated; keeping log-probabilities avoids that unnecessary loss of information. Inputs containing infinities or NaNs require separate conventions and are outside the exercise.

### What backward does in PyTorch

A differentiable tensor that was not produced by a recorded operation, for instance an independently created tensor with `requires_grad=True`, is called a **leaf** of the computation graph. Operations on such inputs normally record how their results were computed. Calling `backward()` on a scalar result traverses those dependencies and adds the computed derivatives to the leaf tensors' `grad` fields.

For example, if x is a scalar leaf with value 2, computing x squared and calling backward gives `x.grad` = 4. Computing x squared again (a fresh forward pass) and calling `backward()` again without clearing the old gradient gives `x.grad` = 8. The second call does not represent a derivative of 8 for x squared; it adds 4 to the existing 4. In contrast, `torch.autograd.grad` returns requested gradients without accumulating them into leaf `grad` fields.

PyTorch normally frees saved data needed for backward after using it. Calling `backward()` again on the very same graph is therefore different from running another forward pass. Some graphs with no saved data can be traversed again, but in general a second pass needs `retain_graph=True` on the first pass or a fresh forward computation. Intermediates usually do not store their derivatives in `grad` unless `retain_grad()` was called.

Two operations that are easy to confuse are `detach()` and `clone()`. Detach creates a tensor with no gradient connection to the original computation but shares its storage. Clone copies the data into new storage while preserving the gradient connection if tracking is enabled. A manual parameter update should normally occur after backward, under `torch.no_grad()`, so that the update itself is not recorded as a differentiable operation. Clear the gradients before the next independent training step.

For direct checks of the derivative products, `torch.func.jvp(f, (x,), (v,))` returns the value f(x) and its JVP in direction v. For a single input, `torch.func.vjp(f, x)` returns the value and a callable; giving that callable an output cotangent u returns a tuple containing the VJP with respect to x. These are the operations defined in subsections 2 and 4, not new kinds of derivative.

Complete Exercise 6. See the references for details of the library behavior. The optional native tensor and engine exercises can be continued alongside the neural-network implementation in Section 4.
