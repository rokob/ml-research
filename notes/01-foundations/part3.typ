#import "@preview/ctheorems:1.1.3": *
#show: thmrules

#set heading(numbering: "1.1.a")

#let exercise = thmbox("exercise", "Exercise", inset: 0em)
#let solution = thmproof("solution", "Solution", inset: 0em)

#let assignment = thmbox("assignment", "Assignment", inset: 0em)

== Automatic differentiation and tensor abstractions

There are two concepts called the Jacobian-Vector Product (JVP) and Vector-Jacobian Product
(VJP) which are fancy names for somewhat simple concepts which are themselves simplified versions of
differential geometry concepts. It can all be a bit confusing in full generality, but for the
parts relevant to language models it is actually quite simple. However, I find the general
stuff to be interesting so I have some notes on the general part and then can drill down into the
more specific parts.

=== Tangent

Suppose we have

$ f: RR^n arrow RR^m, $

and we parameterize a perturbation of the input by a scalar $t$,

$ x(t) = x + t v, quad x,v in RR^n. $

Then we define

$ dot(x) = lr((dif x(t))/(dif t)|)_(t=0) = v, $

and, writing $y(t) = f(x(t))$,

$ dot(y) = lr((dif y(t))/(dif t)|)_(t=0) = J_f (x)dot(x). $

This vector $dot(x)$ represents an instantenous rate of change, it belongs to the tangent space.
The Jacobian $J_f$ is the derivative as a linear operator. So these are distinct concepts. The
tangent notation in Euclidean spaces can seem like a bit of overkill.

=== Jacobian-Vector Product and Forward Mode Autodiff

So we have this concept of finding the tangent of $y(t) = f(x(t))$ as given above and we find

$ dot(y) = J_f (x) v. $

The Jacobian $J_f (x)$ and the vector $v$ which is the direction we are looking to change our input
are being combined in a product to give the tangent $dot(y)$. This is the JVP. In other words,
$J_f (x) v$ is a JVP.

So not much new conceptually just a name. One important part though is that we will show there is a
mechanical way we can compute the JVP without having to actually construct the Jacobian. This is
useful for being able to compute things with only a minimal set of primatives.

As an example let's assume we have an input vector $x in RR^3$, then we have some intermediate nodes

$ u &= M x + b, quad quad M in RR^(2 times 3), quad b in RR^2 \
h(u) &= tanh(u), quad ("elementwise") \
f(x) &= vec(h_1 h_2, h_1 + h_2^2).
$ 

We can fix some arbitrary direction $v in RR^3$ and compute the JVP of $f$ without actually
constructing the Jacobian.

First, as we say $x(t) = x + t v$ and thus

$ dot(x) = v. $

The using typical vector calculus assuming $M$ and $b$ are fixed

$ dot(u) = M dot(x). $

The definition of $tanh(z) = sinh(z) / cosh(z)$ where $sinh(z)$ is the odd part of the exponental
function:

$ sinh(z) = (e^z - e^(-z)) / 2, $

and $cosh(z)$ is the even part:

$ cosh(z) = (e^z + e^(-z)) / 2. $

We note that $dif / (dif z) sinh(z) = cosh(z)$ and $dif / (dif z) cosh(z) = sinh(z)$, thus 

$ dif / (dif z) tanh(z) = dif / (dif z) sinh(z)/cosh(z) = (cosh^2(z) - sinh^2(z))/(cosh^2(z)) = 1 -
tanh^2(z). $

So we see that

$ dot(h) = (1 - tanh^2(u)) dot.o dot(u). $

We can then write $dot(f)$ in terms of $h$ and $dot(h)$

$ dot(f) &= vec(h_1 dot(h)_2 + dot(h)_1 h_2, dot(h)_1 + 2 h_2 dot(h)_2) \
&= mat(h_2, h_1; 1, 2 h_2) dot(h).
$

This gives us the JVP of f with respect to $x$ evaluated at $v$ without ever constructing the
Jacobian. We simply compute each term in order and we will get the derivative.


=== Vector-Jacobian Product and Backward Mode Autodiff

Let $y = f(x)$ where $x in RR^n$ and $y in RR^m$. Suppose we further have a scalar loss $L$ that
depends on $y$. If we take the gradient of $L$ with respect to $y$ and we denote it
by $u = gradient_y L$ then by the chain rule

$ dif L &= u^T dif y \
&= u^T J_f (x) dif x \
&= (J_f^T (x) u)^T dif x
$

This implies

$ gradient_x L = J_f^T (x) u. $

This is called a Vector-Jacobian Product because it is written as $u^T J_f$ when $u$ is written as a
row vector. In this notation using columns for gradients we write the transpose. This is also called
the pullback because it is pulling the gradient back to a gradient with respect to an earlier input.

So here we are working on the space of linear functionals which under all the usual conditions we
will see is the dual space. Instead of forward mode finding the Jacobian mapping from $X arrow Y$
we are looking at functions on the dual $Y^star arrow X^star$. In the case of real vector spaces the
normal space $RR^n$ and the dual are the same so that is why we get the transpose of the Jacobian as
the linear function between the dual spaces.

For moving backwards, we fix a direction in the dual space which means we fix a gradient of the loss
and then propagate that backwards mechanically until we get the gradient of the loss with respect to
the initial input parameters. This is quite similar to forward mode where we fix a direction in the
input space and propagate that forward until we get the perturbation of the output with respect to
that input direction. In backward mode we fix the output functional and then propagate that back to
get a functional for every input perturbation.

Because we typically have a scalar loss, the output dimension is 1 and the input dimension is
massive, going backward is computationally much more advantagous than going forward. To get the same
information forward we would have to run a forward pass for each basis vector representing the input
space.

Let $w in RR^2$ be an output cotangent (i.e. a linear function on tangent vectors). We will
mechanically propagate this backward to see how we can compute the gradient of our example above
with respect to all input directions.

$ gradient_(h_1) f = vec(h_2, 1), $

and

$ gradient_(h_2) f = vec(h_1, 2 h_2), $

thus

$ macron(h)_1 = w^T vec(h_2, 1), $

and

$ macron(h)_2 = w^T vec(h_1, 2 h_2), $

or another way

$ macron(h)^T = w^T mat(h_2, h_1; 1, 2 h_2). $

Then we see

$ gradient_u h = 1 - tanh^2(u), $

so

$ macron(u) = (1-tanh^2(u)) dot.o macron(h). $

Finally,

$ J_u = M^T, $

so therefore

$ macron(x) = M^T macron(u). $

=== Checking identities

If $A = dif f_x: X arrow Y$ is a differential then the pullback is defined as

$ A^star: Y^star arrow X^star $

by the requirement that

$ (A^star lambda)(v)=lambda(A v) $

for all $v in X$ and $lambda in Y^star$.

So in our case, for all $v in RR^3$ and $w in RR^2$ we require that the differntials we calculate
forwards and backwards are equal according to this formula. We identify $A v = dot(f)$ and $A^star
w = macron(x)$, where $lambda = w$ in the prior notation. In other words, the adjoint identity is:

$ macron(x)^T v = w^T dot(f). $

Let's fix some numbers and see what we get

$ x = vec(log(2), log(3), log(4)), quad v = vec(0, log(2), log(3)), quad M = mat(0, 1, 1; 1, 2, 0), quad b =
vec(log(2), 0). $

Then

$ u = M x + b = vec(log(24), log(11)), $

$ h = tanh(u) = vec(575/577, 60/61), $

$ f = vec(34500/35197, 4216775/2147017). $

$ dot(x) = vec(0, log(2), log(3)), $

$ dot(u) = M dot(x) = vec(log(6), log(4)), $

$ dot(h) = vec(2304/332929, 121/3721) dot.o dot(u) = vec(2304/332929 log(6), 121/3721 log(4)), $

$ dot(f) = mat(60/61, 575/577; 1, 120/61) dot(h) = vec(138240/20308669 log(6) + 69575/2147017
log(4), 2304/332929 log(6) + 14520/226981 log(4)). $

Now going backwards, we start with

$ w = vec(35197, 61), $

$ macron(h) = vec(a h_2 + b, a h_1 + 2 h_2 b) = vec(34681, 35195). $

$ macron(u) = vec(2304/332929, 121/3721) dot.o macron(h) = vec(79905024/332929, 4258595/3721) $

$ macron(x) = M^T macron(u) = mat(0, 1; 1, 2; 1, 0)  vec(79905024/332929, 4258595/3721) =
vec(4258595/3721, 3132946143814/1238828809, 79905024/332929). $


We can check

$ w^T dot(f) &= macron(x)^T v \
vec(35197, 61)^T vec(138240/20308669 log(6) + 69575/2147017 log(4), 2304/332929 log(6) + 14520/226981
log(4)) &= vec(4258595/3721, 3132946143814/1238828809, 79905024/332929)^T vec(0, log(2), log(3))
$

Let $alpha = 138240/20308669$, $beta = 139150/2147017$, $gamma = 2304/332929$, $delta =
29040/226981$, $rho=3132946143814/1238828809$, $phi=79905024/332929$ then

$ vec(35197, 61)^T vec(alpha log(2) + alpha log(3) + beta log(2), gamma log(2) + gamma log(3) +
delta log(2)) = rho log(2) + phi log(3). $

So we need to check

$ 35197(alpha + beta) + 61(gamma + delta) = rho $

and

$ 35197 alpha + 61 gamma = phi $

Evaluating 

$ 35197(alpha + beta) + 61(gamma + delta) = 3132946143814 / 1238828809 $

which is exactly $rho$, and then

$ 35197 alpha + 61 gamma = 79905024 / 332929 $

which is exactly $phi$!
