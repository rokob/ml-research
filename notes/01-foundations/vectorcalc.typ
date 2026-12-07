#import "@preview/ctheorems:1.1.3": *
#show: thmrules

#set heading(numbering: "1.1.a")

#let exercise = thmbox("exercise", "Exercise", inset: 0em)
#let solution = thmproof("solution", "Solution", inset: 0em)

#let assignment = thmbox("assignment", "Assignment", inset: 0em)

== Vector Calculus

The derivative is  a linear map. The differential is the application of that map to an arbitrary
direction $dif x$ or $dif X$.

For scalar valued functions we characterize the gradient through an inner product. For vector
input,

$ dif f = (gradient_x f)^T dif x, $

and for matrix input,

$ dif f = tr((gradient_X f)^T dif X), $

where this comes from the Frobenius inner product

$ chevron.l A, B chevron.r_F = tr(A^T B). $

Its induced norm satisfies

$ norm(A)_F^2 = tr(A^T A). $

It also satisfies

$ chevron.l A,B dot.o C chevron.r_F
= chevron.l A dot.o B,C chevron.r_F. $

Some other useful tricks:

Transpose of product

$ (A B)^T= B^T A^T $

Transpose of scalar

$ s^T=s $

Trace of transpose

$ tr(A^T)=tr(A) $

Linearity of trace

$ tr(A+B)=tr(A)+tr(B) $

Cyclic Trace

$ tr(A B C)=tr(B C A)=tr(C A B) $

Diagonal extraction

$ bold(1)^T "diag"(x)=x^T $

=== Rules

If $T$ is a constant linear map, its derivative is itself

$ dif(T(x)) = T(dif x). $

Examples

$ dif (A X) &= A dif X \
dif(X A) &= (dif X) A \
dif (X^T) &= (dif X)^T \
dif (tr(X)) &= tr(dif X) \
dif(X+Y) &= dif X + dif Y.
$

The chain rule:

$ dif (g compose f) = D g(f(x))[dif f]. $

Here $D g$ is the differentiation operator applied to the function $g$ to give the derivative
function which can then be evaluated at the point $f(x)$ to give a linear map $D g(f(x))$.
That linear map applied to the direction $dif f$ gives the derivative of the composition of $g$
with $f$.

If $f$ and $g$ are both functions of vectors then the linear map we get is a Jacobian matrix
$J_g(f(x))$ and then this gives

$ dif(g compose f) = J_g (f(x))J_f (x) dif x. $

The product rule comes from the chain rule and bilineraity

$ dif (A B) = (dif A)B + A(dif B). $

If $phi$ is applied to each vector coordinate independently (i.e. an element wise function),
then its Jacobian is diagonal

$ dif(phi(x)) = "diag"(phi^prime (x)) dif x. $

This can also be written using the Hadamard product

$ dif (phi(x)) = phi^prime (x) dot.o dif x $

which is the element by element product of two dimensionally equal tensors. The diagonal Jacobian
is true when $phi$ is a vector valued function but th Hadamard product representation remains
useful in higher dimensions.

There is also an element wise division operator, $slash.o$ which is useful. For example, if $p in
RR^n$ and $log$ is applied element by element then

$ dif(log(p)) &= p^(-1) dot.o dif p \
&= dif p slash.o p.
$

=== Softmax example

We are going to look at the function

$ f(W_(i j)) = frac(exp(W_(i j)), sum_k (exp(W_(i k)))), $

but without looking at single elements.

Let $Z in RR^(N times V)$ be logits. Define

$ Q = exp(Z) $

where the exponential is applied element wise, so $Q in RR^(N times V)$. 

We can get a vector of the sums of each row by multiplying by a vector of ones:

$ s = Q bold(1)_V. $

This sum is the denominator in our softmax. We use the log of the softmax and this is convenient
because it moves the denominator up to be a subtraction. Because we want to subtract this sum for
each row from all the columns in that row, we use an outer product to "broadcast" $log(s)$
across the columns.

$ F = Z - log(s)bold(1)_V^T. $

We can plug in for $s$ from above to get

$ F(Z) = Z - log(exp(Z)bold(1)_V)bold(1)_V^T. $

From here we can apply everything from above and find derivatives.

First,

$ dif Q = exp(Z) dot.o dif Z = Q dot.o dif Z, $

because $exp(Z)$ is applied element wise we need the Hadamard product with the direction $dif Z$. 

Then,

$ dif s &= dif Q bold(1)_V\
&= (Q dot.o dif Z) bold(1)_V.
$

We also see,

$ dif F &= dif Z - (dif s slash.o s) bold(1)_V^T
$

So therefore

$ dif F &= dif Z - (((Q dot.o dif Z) bold(1)_V) slash.o s) bold(1)_V^T. $

Because $Z$ are logits, the probabilities $P$ can be written

$ P = Q slash.o (s bold(1)_V^T). $

As $s$ is constant within each row, we can move this in

$ ((Q dot.o dif Z)bold(1)_V)slash.o s = (P dot.o dif Z)bold(1)_V $

which then gives

$ dif F = dif Z - ((P dot.o dif Z) bold(1)_V) bold(1)_V^T. $

Suppose we have a scalar loss $cal(L)(F)$ and know $G=gradient_F cal(L)$. We can start from

$ dif cal(L)=tr(G^T dif F) $

and use our usual Frobenius inner product trick to extract $gradient_Z cal(L)$.

$ dif cal(L) &= tr(G^T dif Z - G^T ((P dot.o dif Z) bold(1)_V) bold(1)_V^T) \
&= tr(G^T dif Z) - tr(bold(1)_V bold(1)_V^T G^T (P dot.o dif Z)) \
&= tr(G^T dif Z) - tr((G bold(1)_V bold(1)_V^T)^T (P dot.o dif Z)) \
&= tr(G^T dif Z) - tr(((G bold(1)_V bold(1)_V^T) dot.o P)^T dif Z) \
&= tr((G -(G bold(1)_V bold(1)_V^T) dot.o P)^T dif Z) \
arrow.r.double gradient_Z cal(L) &= G - (G bold(1)_V bold(1)_V^T) dot.o P.
$

So now suppose we have a target one-hot matrix $Y$, we define the mean loss as

$ cal(L) = - 1/N chevron.l Y, F chevron.r_F = -1/N tr(Y^T F) $

Then we clearly see

$ dif cal(L) &= - 1/N tr(Y^T dif F) \
arrow.r.double G = gradient_F cal(L) &= -1/N Y.
$

We can then plug this into our expresion for $gradient_Z cal(L)$ to get

$ gradient_Z cal(L) = -1/N Y + 1/N (Y bold(1)_V bold(1)_V^T) dot.o P. $

Now note that a one-hot matrix by definition has single entry with the value 1 per row and the
rest of the entries in that row are 0. Therefore, $Y bold(1)_V = bold(1)_V$. Moreover, the outer
product $bold(1)_V bold(1)_V^T$ is the matrix of all ones. Hence,

$ (bold(1)_V bold(1)_V^T) dot.o P = P. $

Putting this all together we see

$ gradient_Z cal(L) = (P - Y)/N. $
