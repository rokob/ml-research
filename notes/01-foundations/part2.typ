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

We assume the training data consists of two pairs, $(0,1)$ and $(0,2)$.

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

After doing this training with $eta = 0.5$ and a stopping condition for the loss to change by
less than $1e-6$ I get

$ hat(A) = mat(2.08479, 1.26729;
        0.30000, 0.25000;
        0.15000, 0.05000), $
$ hat(B) =
mat(-1.60174, -0.81260;
        0.94703,  0.73762;
        0.95471,  0.72498), $

$ hat(P) = hat(A) hat(B)^T = mat(0.00035, 0.49983, 0.49983;
        0.13647, 0.43195, 0.43158;
        0.23990, 0.37995, 0.38015). $

As all of the training data has token 0 as the starting token, we expect the current token
embedding, $A$, to only change for row 0 as the other rows of the gradient with respect to $A$
are zero. On the other hand, all rows of the gradient with respect to $B$ can be (and are)
non-zero.

One interesting observation is that rows 1 and 2 of the gradient with respect to $A$ stay constant
at zero even though it equals $G B$ and $B$ is changing. This is because those rows of $G$ are
zero so it doesn't matter what happens to $B$ there.

Moreover, we notice that the final learned $P$ is changing for all rows even though we only have
a row 0 observation. This is because $B$ is causing a transfer of updates as a shared next token
embedding so we observe the rows are no longer independent like in the unrestricted model.

Now for a larger model, assume we have these observation counts:

$ C=
mat(
1,4,1;
1,1,4;
4,1,1). $

Each row contains six observations, so the empirical distribution is

$ hat(P) = C/6. $

This has a cyclic distribution where 1 most often follows 0, 2 most often follows 1, and 0 most
often follows 2. With $d=1$ every embedding is a scalar so the logits after token $i$ are

$ a_i (b_0, b_1, b_2). $

Because the $b$ vector is fixed, you can only ever have a fixed relative ordering between the output
tokens across all the curent tokens. This means if $b_0 > b_1 > b_2$ then you can only ever have
that order, the reverse, or zero depending on $a_i$. This implies that $b_1$ could never be the
most or least likely. Hence the clear distribution we know we want from this data cannot be
represented with this embedding.

We can compute the unrestricted model's optimal mean loss as:

$ cal(L)_"best" = - [ 1/6 log(1/6) + 4/6 log(4/6) + 1/6 log(1/6)] approx 0.86756. $

In code we can train an unrestricted model, the embedding model with $d=1$, and the embedding
model with $d=2$ and compare the final losses and probability matricies.

Unrestricted gives

$ cal(L) = 0.86757, quad quad P = mat(0.16665, 0.66496, 0.16839;
        0.16812, 0.16673, 0.66515;
        0.66485, 0.16787, 0.16728). $

$d=1$ gives

$ cal(L) = 0.96705, quad quad P = mat(0.34093, 0.33346, 0.32561;
        0.11740, 0.26192, 0.62068;
        0.61134, 0.27349, 0.11517). $

$d=2$ gives

$ cal(L) = 0.86757 quad quad P = mat(0.16500, 0.66674, 0.16827;
        0.16541, 0.16702, 0.66757;
        0.66564, 0.16644, 0.16792). $

Seeing that $d=2$ is sufficient to learn the unrestricted model is a more general result that you
only need $V-1$ dimensions to represent any strictly positive conditional probability matrix. We
set $B$ such that the first $V-1$ rows are the identity matrix on $V-1$ dimensions and the last
row is all zero. From this you compute the current token embedding to be the log odds relative
to the last token

$ a_i = vec(log q_(i,0)/q_(i,V-1), dots.v,log q_(i,V-2)/q_(i,V-1)). $

Once you run this through the softmax you will get the distribution $(q_(i,0), dots, q_(i,V-1))$ for
each row $i$. This works because of the row shift invariance of the softmax.


== Non-uniqueness

Suppose $S in RR^(d times d)$ is invertible and we transform $A$ to

$ A^prime = A S. $

We want to find some transformation of $B$ such that the logits remain unchanged.

$ A^prime B^(prime T) &= A S B^(prime T) \
&= A S S^(-1) B^T \
&= A B^T.
$

This implies $B^(prime T) = S^(-1) B^T$ or in other words $B^prime = B S^(-T)$.

Therefore different embedding coordinates can produce exactly the same logits and
predictions.

If we take the simple case of $S= c I$ for $c > 0$, then

$ A^prime = c A, quad quad B^prime = 1/c B. $

The predictions are identical under this transformation, and we can compute the $L 2$ penalty

$ R(A^prime,B^prime) &= norm(A^prime)^2_F + norm(B^prime)^2_F \
&= c^2 norm(A)^2_F + (1/c)^2 norm(B)^2_F.
$

Differentiating with respect to $c$ we see that

$ 2 c norm(A)^2_F - 2 c^(-3) norm(B)^2_F &= 0 \
arrow.r.double c^4 norm(A)^2_F &= norm(B)^2_F \
arrow.r.double c  = root(4, norm(B)^2_F / norm(A)^2_F).
$

Or in other words

$ c^2 norm(A)^2_F = c^(-2) norm(B)^2_F $

which implies the optimal $c$ happens when $norm(A^prime)_F = norm(B^prime)_F$. Hence, the $L 2$
regularization factors balanced factor norms.

If $S$ is orthogonal, $S^T S = I$, then norms are the same under scaling and therefore the
penalty does not prefer balanced factors:

$ A^prime = A S arrow.r.double norm(A S)_F = norm(A)_F $

and

$ B^prime = B S arrow.r.double norm(B S)_F = norm(B)_F. $

This comes from

$ norm(A S)^2_F &= tr(S^T A^T A S) && \
&= tr(S S^T A^T A) && quad ("cyclicity of trace") \
&= tr(A^T A) && quad (S S^T = I) \
&= norm(A)^2_F. &&
$

Hence, using a rotation or reflection matrix for both embeddings preserves both predictions
and L2 penalty.

== Generalization

We are going to take a corpus of text and see how an unrestricted model compares to the embedding
model at predicting held-out data.

I wrote some english text to use as a corpus. I selected the first two-thirds to be the training
data and then used the last one-third as validation data. There is nothing special about the text,
I just wrote sentences without punctuation or capitalization to make it easier to transform
into bigrams.

The loss floor for unrestricted training we can compute directly from the empirical
conditional frequencies:

$ cal(L)_star &= -1/N sum_(i,j: C_(i j) > 0) C_(i j) log C_(i j)/n_i \
&= 1/N (sum_(i j) C_(i j) log (n_i) - sum_(i j) C_(i j) log C_(i j)) \
&= 1/N (sum_i n_i log n_i - sum_(i j) C_(i j) log C_(i j)),
$

where we define the row sums

$ n &= C bold(1)_V. $

Computing this in PyTorch we get $cal(L)_star = 1.97777$.

We are going to compare an unrestricted model on training loss and held out validation loss
compared to embeddings with different dimensions.

Results

#table(
  columns: (auto, auto, auto),
  align: horizon,
  table.header(
    [*Model*], [*Training loss*], [*Validation loss*],
  ),
  [Unrestricted],
[1.9818562914568079],
[3.142528681446475],
  $d = 2$,
[2.579192827591428],
[2.955687461853027],
  $d = 4$,
[2.2208040540986134],
[4.827581300351033],
  $d = 6$,
[2.030000787219616],
[3.341524378217644],
  $d = 8$,
[1.9790731489579212],
[3.9563892893051684],
)

Tweaking how training is done, i.e. different stopping conditions and learning rates, can cause some
variation in these values but there are some clear observations that persist. It is possible
for an embedding to beat the unrestricted model on the validation set as it can generalize
better due to not being able to overfit the training data as well. Moreover, for a fixed model,
tweaking the training to reduce training loss typically causes validation loss to increase.
This is most likely due to transitions that exist in the validation set that are not observed
in the training set. When you have these, improving training loss usually drives those
probabilities, $P_(i j)$ towards zero which causes the validation loss to increase
proporitional to $-log(P_(i j))$.

Increasing embedding dimension can improve training fit but does not always reliably improve
validation performance. For example, $d=8$ has is the closest here to the optimal loss floor, but
it performs worse than most of the others in the held out data. That said, we do see a monotonic
improvement in training loss as $d$ increases. We also see that the smallest embedding dimension has
the best validation loss despite having the worst training loss.

Hence, strictly using training loss might not be the best predictor of generalized
performance. An alternative scheme would be to use validation loss while training to guide
stopping conditions. This means evaluate the validation loss periodically and save the
parameterization that yields the current best minimium on the validation set. At the end of
training you could then return that best saved checkpoint even if later steps had a lower training
loss. You would be using validation data only to select how long to train, it would not be used
for the gradients. If one did this, it would be best to have yet another validation set to
evaluate performance which is totally independent of the entire process.

As we have seen before, it is also possible to use Dirichlet priors to smooth the distributions to discourage collapsing
towards zero for unobserved transitions in the training data.
