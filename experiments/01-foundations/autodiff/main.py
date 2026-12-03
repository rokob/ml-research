import torch
import numpy as np
import torch.nn.functional as F
import random
import math

def full_alphabet():
    corpus = "this is a sentence using only lowercase letters and there are no foxes and zebras involved"
    simple_corpus = "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc"

    vocabulary = (chr(i) for i in range(ord('a'), ord('z')+1))

    char_to_id = {}
    id_to_char = {}
    for i,c in enumerate(vocabulary):
        char_to_id[c] = i
        id_to_char[i] = c

    model = train_model(corpus, char_to_id)
    out = generate(model, id_to_char, char_to_id, start='t')
    print(out)

def small_alphabet():
    corpus = "abc aca ababb"
    vocabulary = (chr(i) for i in range(ord('a'), ord('c')+1))
    char_to_id = {}
    id_to_char = {}
    for i,c in enumerate(vocabulary):
        char_to_id[c] = i
        id_to_char[i] = c

    g = show_gradient(corpus, char_to_id)
    print(g)
    return

    model = train_model(corpus, char_to_id)
    out = generate(model, id_to_char, char_to_id, start='a')
    print(out)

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

def show_gradient(text, mapping):
    V = len(mapping)
    model = torch.rand((V, V), requires_grad=True)
    pairs = training_pairs(text, mapping)
    loss = compute_loss(model, pairs, V)
    loss.backward(retain_graph=True)
    return model.grad

def train_model(text, mapping):
    V = len(mapping)
    model = torch.rand((V, V), requires_grad=True)
    #model = torch.add(torch.ones((V,V), requires_grad=True), torch.rand((V, V)))
    #model.retain_grad()
    pairs = training_pairs(text, mapping)
    print(pairs)

    last_loss = None
    learning_rate = 0.1
    eps = 1e-7
    for i in range(100):
        loss = compute_loss(model, pairs, V)
        change = compute_change(loss, last_loss)
        last_loss = loss
        print(f"i={i}, loss={loss}, change={change}")
        if change < eps:
            break
        loss.backward(retain_graph=True)
        model = torch.addcmul(model, torch.eye(V,V), model.grad, value=-learning_rate)
        model.retain_grad()

    return model

def compute_loss(model, pairs, V):
    row_indicies = torch.tensor([r for (r,c) in pairs])
    col_indicies = torch.tensor([c for (r,c) in pairs])
    row_hot = F.one_hot(row_indicies, num_classes=V).float()
    col_hot = F.one_hot(col_indicies, num_classes=V).float().transpose(0,1)
    probs = torch.matmul(torch.matmul(row_hot, model), col_hot)
    loss = torch.div(F.log_softmax(probs, 0).sum(), -len(pairs))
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


small_alphabet()
