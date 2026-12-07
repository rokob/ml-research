#import "@preview/ctheorems:1.1.3": *
#show: thmrules

#set heading(numbering: "1.1.a")

#let exercise = thmbox("exercise", "Exercise", inset: 0em)
#let solution = thmproof("solution", "Solution", inset: 0em)

#let assignment = thmbox("assignment", "Assignment", inset: 0em)

== Simple Model

We first are going to start very basic with a very small language model using conditional
distributions and bigrams.

Suppose we have a sequence of tokens $x_1,...,x_T$, drawn from a vocabulary of size $V$.

We want to model
$ p_theta (x_1,...,x_T) = product_(t=1)^T p_theta (x_t | x_1,...,x_(t-1)). $

To compute the conditional distributions we make a Markov assumption to get the bigram model

$ p_theta (x_t | x_1,...,x_(t-1)) = p_theta (x_t | x_(t-1)). $

You could do MLE directly from transition counts but instead we are going to introduce a specific
model.

Let $W in bb(R)^(V times V)$ and for a previous token $i$, we define

$ p_theta (x_t=j | x_(t-1) =i) = frac(exp(W_(i j)),sum_(k=1)^(V)exp(W_(i k))). $

The rows of $W$ are called logits. This function we are applying to $W$ is
called the softmax:

$ "softmax"(z_i) = frac(exp(z_i),sum_(k=1)^(V)exp(z_k)). $

If you take a transition probability matrix $P$ and define $W_(i j) = log(P_(i j))$ then $P =
"softmax"(W)$. The $log("softmax"(W))$ values are called log probabilities.

#exercise[
Consider a single training observation consisting of a previous token $i$ and a target token $j$.

Its loss is
$ ell(W;i,j) =-W_(i j)+log(sum_(k=1)^(V)exp(W_(i k))). $

Derive
$ 
frac(partial ell, partial W_(a b))
 $

for arbitrary $(a,b)$.
] <single-obs-gradient>

#solution([of @single-obs-gradient])[
  The partial derivative of $W_(i j)$ with respect to $W_(a b)$ is zero except when $i = a$ and $j =
  b$. So applying the derivative of $log$ and the chain rule we end up with:

  $ frac(partial ell, partial W_(a b)) = -bb(1)\[i=a\]bb(1)\[j=b\] + bb(1)\[i=a\] (exp(W_(a b))) /
  (sum_(k=1)^(V)exp(W_(i k))). $

  We then note that the last term is $p_theta (b|a)$ so we can rewrite this as

  $ frac(partial ell, partial W_(a b)) = bb(1)\[i=a\](p_theta (b|a) - bb(1)\[j=b\]) $

]

One interesting observation about softmax is that $W$ is not identifiable, meaning there are
multiple different $W$ that give the same distribution because you can add a constant to all the
elements in a row and get the same probabilities. Namely, let $W^'_(i j) = W_(i j) + c$ then

$ p_(theta^prime) (j | i) &= (exp(W_(i j) + c)) / (sum_(k=i)^V exp(W_(i k) + c)) \
 &=  (e^c exp(W_(i j))) / (e^c sum_(k=i)^V exp(W_(i k))) \
 &= p_(theta) (j | i). $

#exercise[Embeddings][
Suppose instead of learning an unrestricted $V times V$ matrix, we parameterize it as

$ W= A B^top, quad quad A,B in RR^(V times d), quad d lt.double V. $

Three questions:
1. How many parameters do we save?
2. What restriction does this impose on the possible logit matrices?
3. Does that restriction imply that the matrix of probabilities $P="softmax"(W)$, with softmax applied row-wise, also has rank at most $d$?

] <beginning-embedding>

#solution([of @beginning-embedding])[

  1. The full matrix has $V^2$ parameters. Each of $A$ and $B$ have $V d$ parameters so the
     difference is $V^2 - 2 V d$ or $V(V-2d)$.

  2. This parameterization implies that $"rank"(W) lt.eq d$.

  3. Interestingly no, the nonlinearity of softmax can take a rank $d$ matrix of logits to a full
     rank probability matrix.
]

Two interesting notes from this exercise though. One is that we need $d < V/2$ to actually have
     less parameters. However even if $d>V/2$,  by imposing this structure, we end up with redundant
     pamrameterization rather than more expressivity. This is obvious from the fact that $W$ still
     has rank $d$ which can be less than $V$ even though you have more parameters total. So you
     cannot represent every $W$. You can also see this from the fact that different A and B can give
you the same $W$. For example, for any invertible $d times d$ matrix $Q$,

$ A B^top = (A Q)(B Q^(-top))^top. $

This shows that you are redundantly parameterized by $d^2$ parameters because you can choose $Q$
arbitrarily within the set of invertible $d times d$ matricies and get the same $W$.

The second interesting point is that even though a rank deficient $W$ can be transformed into a full
rank probability matrix after going through the softmax, it is not true that you can represent every
possible transition probability matrix with such a decomposition. The simplest way to see this is to
show that even a rank 1 parameterization can give you a full rank probability matrix but the
structure this imposes on the resulting matrix precludes other valid matrices.


#assignment[Character-level bigram language model][
Implement the following in PyTorch. You can use _torch.Tensor_ and PyTorch's automatic
differentiation, but not _torch.nn.CrossEntropyLoss_ or an existing language-model class.

Build a model that learns character-to-character transition probabilities from a text corpus.

*Requirements*

- Construct a vocabulary and map characters to integer IDs.
- Build the training pairs $(x_(t-1),x_t)$.
- Represent the model with a trainable $V times V$ tensor.
- Implement the negative log-likelihood using tensor operations.
- Train using gradient descent and PyTorch autograd.
- Generate text by sampling successively from the learned conditional distributions.
- Compare the learned probabilities against empirical transition frequencies.

*Tests*

1. The gradient obtained with autograd agrees with your analytical gradient.
2. Training reduces the negative log-likelihood.
3. The learned probabilities approach the empirical transition probabilities when enough data is available.
4. Generated character pairs approximately follow the learned transition frequencies.

*Stretch experiment*

Compare maximum-likelihood training with a Dirichlet prior on each row of the transition matrix. Explain how the prior relates to regularization and why not every prior maps to ordinary L2 weight decay on logits.

] <char-bigram-lang-model>

#solution([of @char-bigram-lang-model])[
  I started this by trying to do everything all at once and ended up with some weird gradients and
  learned models. So I took a step back to derive some things and use a smaller vocabulary to test
  out my code. First, let's look at the negative log-likelihood we are going to optimize

$ cal(L) (W; D) = 1/N sum_(n=1)^N ell(W; i_n, j_n) $

We found $ell(w; i_n, j_n)$ in @single-obs-gradient and using linearity of the derivative operator:

$ (partial cal(L)) / (partial W_(a b)) = 1/N sum_(n=1)^N bb(1)\[i_n=a\](p_W (b|a) - bb(1)\[j_n=b\]) $

So we start with a dataset with two pairs $(0,1)$ and $(0,2)$ where $V=3$, this gives the negative
log-likelihood:

$ cal(L) (W; D) = - (W_(0 1) + W_(0 2)) / 2 + log(e^(W_(0 0)) + e^(W_(0 1)) + e^(W_(0 2))) $

We can then get a gradient:

$ (partial cal(L)) / (partial W_(0 1)) = p_W (1 | 0) - 1 / 2 $

If we initialize $W$ to all zeros, then the probabilities will be uniform $1/3$ for each transition.

So if the code is correct we would expect $1/3-1/2=-1/6$ to be in the $(0,1)$ entry in the
gradient matrix. You can work out the other entries for the first row and note that because no data
points start from $1$ or $2$, the second and third rows of the gradient will be zero. In other
words:

$ gradient_W cal(L) = mat(1/3, -1/6, -1/6; 0, 0, 0; 0, 0, 0) $

I had defined my loss function a little funky but I got it sorted out and I got this exact matrix
out using autodiff!

From there it was just getting a loop setup to do gradient descent. Training definitely reduces the
negative log-likelihood. The learned probabilities approach the empirical probabilities. This is
easy to see with a smaller alphabet because getting enough data is easy. For a larger alphabet it
still does but it is harder to see.

Generating text is just sampling using the learned probabilities. This makes something that looks
kinda like the input corpus, again easier to see on a small vocabulary. Then you can compute the
transition frequencies from this generated text and you can see it is close to the original
empirical and learned probabilities. That is more of a sanity check that the sampling is implemented
correctly.

For the Dirichlet prior there was a bit of work to do. First, we define maximum a posteriori
estimation (MAP) using Bayes' Theorem:

$ p(theta| D) = (p(D|theta) p(theta)) / p(D) $

where $p(theta|D)$ is the posterior distribution given some observed data $D$, $p(D|theta)$ is
the likelihood and $p(theta)$ is the prior distribution. We can ignore $p(D)$ for
optimization because it is independent of $theta$ and is just an integral over the space of
disttributions. So we are left with

$ hat(theta)_("MAP") = arg max_(theta) p(D|theta) p(theta). $

We can convert this into a minimization problem analogous to our negative log likelihood
expression used for MLE to give:

$ cal(L)_("MAP")(theta) &= -log p(D|theta) - log p(theta)\
&= cal(L)_("MLE")(W) - 1/N log(p(W)) $

where

$ cal(L)_("MLE")(W) = -1/N log p(D|W) $

is the loss function for MLE which is the mean negative log likelihood function. So doing MAP
instead of MLE means adjusting your loss by adding the mean negative log prior. This is a form
of regularization, the type of which depends on the prior distribution.

The Dirichlet density for a vector of probabilities $p = (p_1,...p_V)$ with parameters $alpha =
(alpha_1, ..., alpha_V)$ is:

$ p(p|alpha_1,...,alpha_V) = 1/(B(alpha)) product_(j=1)^V p_j^(alpha_j-1), $

where $B(alpha)$ is a normalization constant. We assume a symmetric distribution with a fixed
$alpha$ for all dimensions $alpha=alpha_1=dots.h.c=alpha_V$ and then compute the negative log of
the distribution:

$ -log(p|alpha) = (1-alpha) sum_(j=1)^V log(p_j) $

where we drop a constant term that we can ignore for the optimization.

For each row $i$ we assume

$ P_(i,:) = "softmax"(W_(i,:)), $

and also

$ P_(i,:) tilde.op "Dirichlet"(alpha,...,alpha). $

Moreover we are assuming through the symmetric Dirichlet assumption that each row is independent of
the others and thus

$ p(P|alpha) = product_(j=1)^V p(P_(i,:)|alpha). $

Therefore we have two products, one which is the product over rows and the other which is a product over
columns. The negative log prior of a single row we know from the negative log prior  of a vector of
probabilities that we did above.
To get the total negative log prior we note that taking the log will turn the outer product over
rows into a sum so we get

$ -log(p(P|alpha)) = (1-alpha)sum_(i=1)^V sum_(j=1)^V log("softmax"(W)_(i,j)). $

This gives us the negative log prior in terms of $alpha$ and our trainable logits.

We can derive the likelihood from the Markov assumption we are working under in the bigram model to
get:

$ p(D|P) = product_(i=1)^V product_(j=1)^V P_(i j)^(C_(i j)), $

where $C_(i j)$ is the number of $i arrow j$ transitions. This comes from rearranging the
products of $P_(x_(t-1),x_t)$ over the entire observed sequence. When we mutliply this by the
prior and look at a single row, we see that

$ p(P_(i,:)|D) prop product_j P_(i j)^(C_(i j)) product_j P_(i j)^(alpha - 1), $

which is a Dirichlet distribution with parameter $C_(i j) + alpha$. We can find the $P_(i j)$ which
maximizes this MAP estimate by maximizing

$ sum_(j=1)^V (C_(i j)+alpha-1) log P_(i j) $

subject to $sum_(j=1)^V P_(i j) = 1$. We introduce a Lagrange multiplier for that constraint,
differentiate and we find

$ lambda P_(i j) = C_(i j)+alpha-1 $

and by summing over $j$ and using the simplex constraint we get

$ P_(i j)^("MAP") = (C_(i j) + alpha - 1) / (sum_(k=1)^V (C_(i k) + alpha - 1)). $

We define $N_i = sum_k C_(i k)$ as the total number of observations starting with token $i$, this
simplifies to

$ P_(i j)^("MAP") = (C_(i j) + alpha - 1) / (N_i + V(alpha - 1)). $

We can compare this with the MLE estimate:

$ P_(i j)^("MLE") = (C_(i j)) / (N_i). $

So the difference between MAP and MLE in this case is to add $alpha-1$ to every transition
count. We can see that this "pulls" the probabilities towards being more uniform, in particular when
$alpha arrow infinity$

$ P_(i j)^("MAP") = (C_(i j) + alpha - 1) / (N_i + V(alpha - 1)) arrow 1 / V. $

When $alpha=1$ the adjustment goes away so MAP is equivalent to MLE. Separately you can work out
that for $0 < alpha < 1$ the prior favors distributions near the boundary where some probabilities
approach zero as this pushes the negative log prior towards $-infinity$ which is preferred as
you are minimizing.


So all this to say, without a prior we minimize the loss:

$
cal(L)_("MLE")(W)
=
-frac(1,N)sum_(n=1)^(N)log P_(r_n,c_n)
$

and with a symmetric Dirichlet prior we instead minimize the loss:

$
cal(L)_("MAP")(W)
=
-frac(1,N)sum_(n=1)^(N)log P_(r_n,c_n)
+frac(1-alpha,N)sum_(i,j)log P_(i j)
$

where $P="softmax"(W)$, and $(r_n,c_n)$ are the row, column pairs of our observed data.

Going back to our example with two data points $(0,1)$ and $(0,2)$ with $V=3$, we find that


$ P^("MLE") = mat(0,1/2,1/2;0,0,0;0,0,0), $

and

$ P^("MAP") = mat(1/5,2/5,2/5;1/3,1/3,1/3;1/3,1/3,1/3). $

We compare our learned probability matrix to these analytic values to see if our optimization
loop is correct.

Coming back to the concept of regularization, we can compare the Dirichlet prior using MAP with
doing L2 regularization using standard MLE.

We have shown that our Dirichlet regularization term is

$ R_D (W) = (1-alpha) sum_(i j) log "softmax"(W)_(i j) $

Ordinary L2 regularization would instead use

$ R_(L 2) (W) = lambda sum_(i j) W_(i j)^2 $

We can immediately see these are not the same by remembering that softmax is invariant to a constant
shift of all the logits in a row, let $W^prime_(i,dot.c) = W_(i,dot.c) + c$, then

$ R_D (W^prime) = R_D (W) $

because $"softmax"(W^prime) = "softmax"(W)$. However,

$ R_(L 2)(W^prime_i) &= lambda sum_(i j) (W_(i j) + c)^2 \
&= R_(L 2)(W_i) + lambda(2c sum_(i j) W_(i j) + V c^2)
$

Thus the model is predicting the same thing as the probabilities are not changing but the L2 penalty
is changing. So with just this simple change they are clearly different regularizers.

We can see where these two regularization techniques push the logits by looking at the gradients.
For L2 we have

$ (partial R_(L 2)) /  (partial W_(i j)) = 2 lambda W_(i j). $

For symmetric Dirichlet:

$ R_D (W) = (1-alpha)sum_(i j) log P_(i j) $

the gradient is

$ (partial R_D) / (partial W_(i j)) = (alpha - 1)(V P_(i j) - 1) $

which is a little annoying to work out but if you fix an $i$ you can get this after you derive
that

$ (partial P_(j)) / (partial W_(j)) = P_(j) - P_j^2. $

Looking at the derivatives we see that L2 pushes the logits towards zero as it penalizes large
logits. For the Dirichlet regularization, the derivative pushes logits towards uniform $1/V$.

Near the uniform distribution you can derive that the Dirichlet regularization is
approximately an L2 regularization over mean centered logits. In particular, letting $w$ be a
vector of weights for one row and using a Taylor
expansion around $w=0$, then for that one row:

$ R_D (w) = R_D (0) + (alpha - 1)/2 sum_(j=1)^V (w_j-macron(w))^2 + O(norm(w)^3). $

The first gradient is zero at the uniform distribution so working this out is computing the
Hessian of $R_D$ which takes a little index juggling but I worked it out to be

$ (partial^2 R_D (W)) / (partial W_(i j) partial W_(i k)) = V(alpha-1)P_(i j)(bb(1)[k=j] -
P_(i k)). $

Letting $p$ be the probability vector a single row you can write this as:

$ H(W) = V(alpha -1)("diag"(p) - p p^T). $

From here we note that at $W=0$ every probability is $1/V$ thus

$ H(0) = (alpha -1)(I - 1/V bold(1)bold(1)^T) $

The second order term in the Taylor series is thus

$ 1/2 w^T H(0) w = (alpha - 1)/2 w^T (w - macron(w)bold(1)), $

and because $w^T bold(1) = V macron(w)$ you can show this becomes the sum over the squared
differences from the mean of the logits.

]
