#import "@preview/ctheorems:1.1.3": *
#show: thmrules

#set heading(numbering: "1.1.a")

#let exercise = thmbox("exercise", "Exercise", inset: 0em)
#let solution = thmproof("solution", "Solution", inset: 0em)

#let assignment = thmbox("assignment", "Assignment", inset: 0em)


= Foundations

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

The rows of $W$ are called log probabilities or logits. This function we are applying to $W$ is
called the softmax:

$ "softmax"(z_i) = frac(exp(z_i),sum_(k=1)^(V)exp(z_k)). $

If you take a transition probability matrix $P$ and define $W_(i j) = log(P_(i j))$ then $P =
"softmax"(W)$.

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
