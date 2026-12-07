#import "@preview/ctheorems:1.1.3": *
#show: thmrules

#set heading(numbering: "1.1.a")

#let exercise = thmbox("exercise", "Exercise", inset: 0em)
#let solution = thmproof("solution", "Solution", inset: 0em)

#let assignment = thmbox("assignment", "Assignment", inset: 0em)

== Low-Rank Embeddings

Instead of learning an unrestricted matrix $W in RR^(V times V)$, where $W_(i j)$ is the logit for
token $j$ following token $i$, we instead replace this with a factorization:

$ W = A B^T, quad quad A, B in RR^(V times d). $

We can then write $a_i$ and $b_j$ for their respective rows to write

$ W_(i j) = a_i^T b_j, quad quad p(j | i) = (exp(a_i^T b_j)) / (sum_k exp(a_i^T b_k)). $

We refer to the matricies $A$ and $B$ as embeddings, and we call $A$ the current token embedding
and $B$ the next token embedding. This comes from $A$ being used to control the
disttribution of the current token $i$ in the transition $i arrow j$ for the element in the matrix
$W_(i j)$. Similarly for $B$ and $j$ being the next token.

This introduces three ideas:

- *Fewer parameters*. We learn $2 V d$ values instead of $V^2$.
- *Shared structure*. The next token embedding interacts with all current token embeddings
  so changing one $b_j$ can affect many preceding tokens.
- *Nonconvex optimization*. In general the negative log-likelihood objective is not convex in
  $A,B$ even though it is convex in the unrestricted $W$ matrix.

#exercise[Equal Embeddings][
Suppose two current tokens $i$ and $k$ have identical embeddings, $a_i=a_k$. What does that imply
about their complete next-token distributions $p( dot.c | i)$ and $p( dot.c | k)$?

And, more interestingly, what happens if their embeddings are merely close rather than identical?

] <equal-embeddings>

#solution([of @equal-embeddings])[

If two tokens $i$ and $k$ have identical embeddings, then they have identical next-token
distributions. For all tokens $x$ we see:

$ p(x | i) &= (exp(a_i^T b_x)) / (sum_m exp(a_i^T b_m))\
&=  (exp(a_k^T b_x)) / (sum_m exp(a_k^T b_m))\
&= p(x | k).
$

This was my first attempt at this where I was trying to work on the difference of the
distributions directly.

Now assume that $a_(k) = a_(i) + c$ for some $c = (epsilon, 0, ..., 0)$.
Then,

$ p(x | k) &= (exp(a_k^T b_x)) / (sum_m exp(a_k^T b_m))\
&=  (exp((a_i + c)^T b_x)) / (sum_m exp((a_i+c)^T b_m))\
&=  (exp(epsilon b_(x 1)) exp(a_i^T b_x)) / (sum_m exp(epsilon b_(m 1))exp(a_i^T b_m))\
[e^(epsilon z) approx 1]quad quad  &approx p(x | i).
$

In other words, if $a_k$ and $a_i$ are close then their probability distributions will be close. And
how close they are depends on how close the vectors are and in what dimensions. For instance,
in this example, if the $b$ vector is particularly large in the first dimension then that would move
the probabilities further apart for a fixed $epsilon$. So if they are not equal it is more than
just how close they are in their own space but also how close they are when multiplied by the $b$
vectors.

But then I realized that we need to look at the ratios of the distributions because that will let
us handle the sums better.

Instead let $c = a_k - a_i$ be arbitrary. Let us define $delta_j = c^T b_j$,  then Cauchy-Schwarz gives us

$ |(a_k - a_i)^T b_j| = |c^T b_j|  = |delta_j| lt.eq norm(c)norm(b_j) $

We define the denominator of our probability as

$ S_i = sum_m exp(a_i^T b_m), $

then we look at the ratio

$ S_k / S_i &= (sum_m exp(a_k^T b_m)) / S_i \
&= (sum_m exp(a_i^T b_m) e^(delta_m)) / S_i \
&= sum_m p(m|i) e^(delta_m)
$

Then we want to look at the ratio of probabilities

$ p(j|k) / p(j|i) &= frac(exp(a_k^T b_j),exp(a_i^T b_j), style:"horizontal") / frac(S_k,S_i,
style:"horizontal") \
&= e^(delta_j) / frac(S_k,S_i,style:"horizontal") \
$

From the Cauchy-Schwarz inequality above with $r=norm(c) max_(m) norm(b_m)$ that

$ e^(-r) lt.eq e^(delta_j) lt.eq e^r, $

and therefore

$ e^(-r) sum_m p(m|i) lt.eq S_k/S_i lt.eq e^r sum_m p(m|i) $

but those sums over all next tokens must equal 1 as they are distributions hence

$ e^(-r) lt.eq S_k/S_i lt.eq e^r. $

So putting all these bounds together and getting the most extreme we find

$ e^(-2r) lt.eq p(j|k) / p(j|i) lt.eq e^(2 r). $

So with $B$ fixed, as $a_k arrow a_i$, we have that $r arrow 0$ and thus both bounds approach 1. Therefore the probabilities approach each other for every candidate next token. So precisely, close curent token embeddings give nearby distributions, with the sensitivity controlled by the next token embeddings.

]

=== Shared Structure

Suppose we observe a single transition $i arrow t$. Its loss is

$ cal(l) = - log(p(t|i)) = -a_i^T b_t + log sum_m e^(a_i^T b_m). $

We derived before

$ (partial cal(l))/(partial W_(i j)) = p(j|i) - bb(1)[j=t]. $

Given that $W_(i j) = a_i^T b_j$, 

$ gradient_(b_j) W_(i j) &= vec((partial W_(i j))/(partial b_(j 1)), dots.v, (partial W_(i j))/(partial
b_(j d))) \
&= vec(a_(i 1), dots.v, a_(i, d)) \
&= a_i,
$

and therefore

$ gradient_(b_j) cal(l) = (p(j|i) - bb(1)[j=t])a_i. $

This is in contrast to the unrestricted model where training on an observation only affected
the row of the current token.

If we use gradient descent with rate $eta$ then a single step gives

$ b_j^prime  = b_j - eta ( (p(j|i) - bb(1)[j=t]))a_i. $

Keeping $A$ fixed, we can see how another current token, $k$ is affected by looking at the change
in the candidate $j$ logit

$ Delta W_(k j) &= a_k^T b_j^prime - a_k^T b_j \
&= a_k^T (b_j - eta ( (p(j|i) - bb(1)[j=t]))a_i) - a_k^T b_j \
&= - eta ( (p(j|i) - bb(1)[j=t]))a_k^T a_i.
$

So for $j=t$ we know that $p(t|i) - 1 < 0$ so the sign of the dot product $a_k^T a_i$ is equal to
the sign of the change in $W_(k t)$.

For $j eq.not t$, we can look at the change in the logit gap

$ Delta (W_(k t) - W_(k j)) &= - eta ( p(t|i) - 1)a_k^T a_i + eta (p(j|i))a_k^T a_i \
&= eta (p(j|i) - p(t|i) + 1) a_k^T a_i.
$

So here we see that the sign of $a_k^T a_i$ determines how much $p(t|k)$ moves relative to
possible other transitions.

This means that when you observe a transition starting at $i$ going to $t$ and do the update
this way, you will change the probability of going to $t$ from other current tokens $k$ depending
on how "close" they are to $i$. Where by close I mean how similar directionally $a_k$ and $a_i$
point. The sign and magnitude of the change is determined by the magnitude of each vector as well as how
directionally similar they are, meaning that we increase the probability of observing $t$ after $k$
when $a_k^T a_i > 0$.

This can be seen directly by noting that the difference in the logits is equal to the log odds:

$ log p(t|k) / p(j|k) = W_(k t) - W_(k j). $

Similarly, we can look at the gradient with respect to $a_i$, holding $B$ fixed:

$ gradient_(a_i) cal(l) &= gradient_(a_i) (-a_i^T b_t + log sum_(m) e^(a_i^T b_m)) \
&= vec(-b_(t 1) + (sum_m b_(m 1) e^(a_i^T b_m))/(sum_m e^(a_i^T b_m)), dots.v, -b_(t V) + (sum_m
b_(m V) e^(a_i^T b_m))/(sum_m e^(a_i^T b_m))) \
&= -b_t + 1/(sum_m e^(a_i^T b_m)) B^T vec( e^(a_i^T b_1), dots.v, e^(a_i^T b_V)) \
&= -b_t + sum_(j=1)^V p(j|i) b_j.
$

So defining that sum which is the average next token embedding under the current model as
$macron(b)_i$ we get

$ gradient_(a_i) cal(l) = macron(b)_i - b_t. $

So using gradient descent, we see that $a_i$ moves in the direction that points from the current
predicted average towards this observation with a magnitude that is proportional to how far this
observation is from the current average, $eta norm(b_t - macron(b)_i)$.

Only $a_i$ participates in the current token embedding so only that row of $A$ updates when we
observe this single transition. All the $b_j$ participate in predicting the next token. As $b_t$
represents the observed outcome, and the others represent the altervatives included in the
softmax denominator. So all of the $b$ recieve a learning signal.

Those shared $B$ updated can then change the predications, which we saw how the logits change for
other current tokens, even while their $a_k$ embeddings stay fixed.


=== Nonconvexity

Let's assume a tiny model:

- $V = 2$, $d=1$
- Current token embedding, $A = (a, c)$.
- Next token embedding, $B = (b, 0)$.
- We observe the first next token, i.e. the transition $1 arrow 1$.

The logits for the first current token are therefore $(a b, 0)$ giving

$ cal(l)(a,b) = -log (e^(a b)) / (e^(a b) + 1) = log(1+e^(-a b)). $

Consider two parameter settings

$ (a, b) = (1,1) quad quad "and" quad quad (a,b) = (-1,-1). $

Their midpoint is $(0, 0)$. If the loss was convex in $(a,b)$ then

$ cal(l)(0,0) lt.eq (cal(l)(1,1) + cal(l)(-1,-1))/2. $

We can clearly see that $cal(l)(0,0) = log(2)$, and because $1*1 = (-1)*(-1)$ both losses on the
right-hand side are the same, i.e. $cal(l)(1,1) = log(1+e^(-1))$. As $e^(-1) < 1$ we see that the
convexity condition cannot hold.

Stated more plainly, the loss is convex in $W$ but this does not carry over to the joint $(A,B)$.

Suppose we initialize both matricies to zero,

$ A = 0, quad quad B = 0. $

All logits are then zero, so every probability is $1/V$. For an observed transition $i arrow t$,
recall:

$ gradient_(a_i) cal(l) &= sum_j p(j|i)b_j - b_t,
gradient_(b_j) cal(l) &= (p(j|i) - bb(1)[j=t])a_i.
$

Given this initialization, both gradients are zero and therefore gradient descent would leave both
matricies at zero, i.e. it is a stationary point.

Considering the tiny model above, we saw the loss at zero was $cal(l)(0,0)=log(2).$ Given an
arbitrarily small $epsilon > 0$, we see that

$ cal(l)(epsilon, epsilon) &= log(1+e^(-epsilon^2)) &< log(2), \
cal(l)(epsilon, -epsilon) &= log(1+e^(epsilon^2)) &> log(2).
$

So there exist points arbitrarily close to the origin with both lower and higher loss, therefore
the origin is a saddle point.

If we instead initialize $A=0$ and give $B$ small, unequal embeddings, then the logits are still
zero and thus the probabilities are still uniform. However now the gradient with respect to $A$
will be nonzero and thus $A$ can update on the first step. After that first step, because $A$ can
move away from zero, $B$ can then recieve nonzero gradients on the next step.

== Implementation

Assuming that $cal(L)$ si the loss over the training data, we define $G$ such that

$ dif cal(L) = D cal(L)(W)[dif W] = chevron.l G, dif W chevron.r_F = tr(G^T dif W). $

As $W = A B^T$, we can compute

$ dif cal(L) &= tr(G^T (dif A)B^T) \
&= tr(B^T G^T dif A) \
&= tr((G B)^T dif A) \
arrow.r.double gradient_A cal(L) &= G B,
$

and

$ dif cal(L) &= tr(G^T A(dif B)^T) \
&= tr(dif B A^T G) \
&= tr(A^T G dif B) \
&= tr((G^T A)^T dif B) \
arrow.r.double gradient_B cal(L) &= G^T A.
$

We will verify one forward and backward pass before building out the loop.

With $V=3$ and $d=2$, we set

$ A = mat(0.1, 0.2;  0.3, 0.25; 0.15, 0.05), quad "and" quad
B = mat(0.05, 0.3;  0.15, 0.2; 0.1, 0.15 ). $

Defining the matrix $C$ such that $C_(i j)$ is the count of $i arrow j$ transitions, we can find
the analytic gradient, $G$:

$ n &= C bold(1)_V \
N &= n^T bold(1)_V \
P &= "softmax"_("row")(A B^T) \
G &= ("diag"(n) P - C) / N.
$

Therefore, we can compute $G B$ and $G^T A$ directly and then compare that to what we obtain via
autodifferentiation from the backward pass. I did this in
"experiments/01-foundations/embedding/main.py".

The next step is to do gradient descent but using the analytic gradients. So we compute $W$, $P$,
and the loss. Then we can compute $G$ using the above and then use our identities to the get the
gradients. We then update

$ A arrow.l A - eta gradient_A cal(L), quad quad B arrow.l B - eta gradient_B cal(L). $
