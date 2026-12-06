import torch
import numpy as np
import torch.nn.functional as F
import random
import math

def full_alphabet():
    corpus = """this is a sentence using only lowercase letters and there are no foxes and zebras involved
    i dont know if we will have enough data here to really learn the distribution because with
    twenty six characters in our alphabet it is hard to get enough transitions to learn something
    useful but maybe if i keep typing we will find something useful but definitely not enough words
    that have all the letters like zoo and zap or fuzzy it was hard to find just the letters that
    were missing i was jumping quickly to acquire janky new words
    """

    vocabulary = (chr(i) for i in range(ord('a'), ord('z')+1))

    char_to_id = {}
    id_to_char = {}
    for i,c in enumerate(vocabulary):
        char_to_id[c] = i
        id_to_char[i] = c

    V = len(char_to_id)
    pairs = training_pairs(corpus, char_to_id)
    probs = compute_empirical_frequencies(pairs, V)
    print("Empirical probabilities:")
    print(probs)
    model = train_model(pairs, char_to_id)
    out = generate(model, id_to_char, char_to_id, start='t')
    print("Generated text:")
    print(out)

def small_alphabet(dirichlet=False, alpha=2, verbose=False):
    corpus = "ab ba aaa bb ab ac ab"
    vocabulary = (chr(i) for i in range(ord('a'), ord('c')+1))
    char_to_id = {}
    id_to_char = {}
    for i,c in enumerate(vocabulary):
        char_to_id[c] = i
        id_to_char[i] = c
    V = len(char_to_id)
    pairs = training_pairs(corpus, char_to_id)
    probs = compute_empirical_frequencies(pairs, V)
    print("Empirical probabilities:")
    print(probs)
    if dirichlet:
        map_estimate = compute_analytic_map_estimate(pairs, V, alpha)
        print("Analytic MAP estimate:")
        print(map_estimate)
    model = train_model(pairs, char_to_id, dirichlet=dirichlet, alpha=alpha, verbose=verbose)
    out = generate(model, id_to_char, char_to_id, start='a')
    print("Generated text:")
    print(out)

    generated_pairs = training_pairs(out, char_to_id)
    generated_probs = compute_empirical_frequencies(generated_pairs, V)
    print("Empirical probs from generated text:")
    print(generated_probs)

def tiny_alphabet(dirichlet=False, alpha=2, verbose=False):
    vocabulary = (chr(i) for i in range(ord('a'), ord('c')+1))
    char_to_id = {}
    id_to_char = {}
    for i,c in enumerate(vocabulary):
        char_to_id[c] = i
        id_to_char[i] = c
    V = len(char_to_id)
    pairs = [(0,1), (0,2)]
    g = show_gradient(pairs, char_to_id)
    print(g)
    probs = compute_empirical_frequencies(pairs, V)
    print("Empirical probabilities:")
    print(probs)
    if dirichlet:
        map_estimate = compute_analytic_map_estimate(pairs, V, alpha)
        print("Analytic MAP estimate:")
        print(map_estimate)
    model = train_model(pairs, char_to_id, dirichlet=dirichlet, alpha=alpha, verbose=verbose)
    out = generate(model, id_to_char, char_to_id, start='a')
    print("Generated text:")
    print(out)

    generated_pairs = training_pairs(out, char_to_id)
    generated_probs = compute_empirical_frequencies(generated_pairs, V)
    print("Empirical probs from generated text:")
    print(generated_probs)

def training_pairs(text, mapping):
    last = None
    pairs = []
    for i in range(len(text)):
        if text[i] not in mapping:
            continue

        curr = mapping[text[i]]
        if last is None:
            last = curr
            continue
        pairs.append((last, curr))
        last = curr
    return pairs

def compute_change(loss, last_loss):
    if last_loss is None:
        return loss
    return last_loss - loss

def compute_empirical_frequencies(pairs, V):
    from collections import Counter
    counts = Counter(pairs)
    freqs = torch.zeros((V, V))
    for (r,c), count in counts.items():
        freqs[r, c] = count
    # this gets a vector of the total observations starting at that row
    sums = freqs.sum(1)
    # torch.div divides everything in a row element by element with the divisor, but we don't want
    # that here because sums is the sum per row. So if we transpose the frequencies then the sums
    # will match up element-by-element when we do the divide. Then we transpose back to get it
    # in the right shape to return.
    probs = torch.div(freqs.transpose(0,1),sums).transpose(0,1)
    return probs

def compute_analytic_map_estimate(pairs, V, alpha):
    from collections import Counter
    counts = Counter(pairs)
    freqs = torch.zeros((V, V))
    for (r,c), count in counts.items():
        freqs[r, c] = count
    sums = freqs.sum(1)

    # we shift the denominator of each row by V*(alpha - 1)
    sums += V*(alpha - 1)
    # we shift each count by alpha - 1
    freqs += alpha - 1

    probs = torch.div(freqs.transpose(0,1),sums).transpose(0,1)
    return probs

def show_gradient(pairs, mapping):
    V = len(mapping)
    model = torch.zeros((V, V), requires_grad=True)
    loss = compute_loss(model, pairs, V)
    loss.backward(retain_graph=True)
    return model.grad

def train_model(pairs, mapping, dirichlet=False, alpha=2, verbose=False):
    V = len(mapping)
    model = torch.zeros((V, V), requires_grad=True)

    last_loss = None
    learning_rate = 0.5
    eps = 1e-13
    for i in range(500):
        loss = compute_loss(model, pairs, V, dirichlet=dirichlet, alpha=alpha)
        change = compute_change(loss, last_loss)
        last_loss = loss
        if verbose:
            print(f"i={i}, loss={loss}, change={change}")
        if change < eps:
            break
        loss.backward(retain_graph=True)

        with torch.no_grad():
            model.add_(model.grad, alpha=-learning_rate)
            model.grad.zero_()

    return model

def compute_loss(model, pairs, V, dirichlet=False, alpha=2):
    row_indicies = torch.tensor([r for (r,c) in pairs])
    col_indicies = torch.tensor([c for (r,c) in pairs])
    probs = F.log_softmax(model, 1)
    likelihood_loss = -probs[row_indicies, col_indicies].mean()
    prior_loss = 0
    if dirichlet:
        prior_loss = torch.sum(F.log_softmax(model, 1)) * (1-alpha) / (len(pairs)*1.0)
    loss = likelihood_loss + prior_loss
    return loss

def draw_one(probs, id_to_char, char_to_id, V, char):
    r = random.random()
    curr = 0
    i = char_to_id[char]
    for j in range(V):
        p = probs[i, j]
        curr += p
        if r < curr:
            return id_to_char[j]
    return id_to_char[V-1]

def generate(model, id_to_char, char_to_id, start=None, length=50):
    V = len(id_to_char)
    probs = torch.softmax(model, 1)
    print("Learned probability matrix:")
    print(probs)
    output = []
    if start:
        output.append(start)
    else:
        c = random.random()
        a = math.floor(c*V)
        output.append(id_to_char[a])

    for _ in range(length):
        c = draw_one(probs, id_to_char, char_to_id, V, output[-1])
        output.append(c)

    return ''.join(output)


small_alphabet(dirichlet=True, verbose=False)
