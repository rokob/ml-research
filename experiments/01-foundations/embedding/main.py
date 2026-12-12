import torch
import numpy as np
import torch.nn.functional as F
import random
import math

def tiny_alphabet():
    vocabulary = ['a', 'b', 'c']
    char_to_id = {}
    id_to_char = {}
    for i,c in enumerate(vocabulary):
        char_to_id[c] = i
        id_to_char[i] = c
    V = len(char_to_id)
    pairs = [(0,1), (0,2)]

    A = torch.tensor([[0.1, 0.2], [0.3, 0.25], [0.15, 0.05]], requires_grad=True)
    B = torch.tensor([[0.05, 0.3], [0.15, 0.2], [0.1, 0.15]], requires_grad=True)
    model = torch.matmul(A, B.H)
    model.retain_grad()

    loss = compute_loss(model, pairs, V)
    loss.backward(retain_graph=True)

    counts = compute_counts(pairs, V)
    n = torch.matmul(counts,torch.ones(V))
    N = torch.matmul(n, torch.ones(V))
    P = F.softmax(torch.matmul(A, B.H), 1)
    G = torch.div(torch.matmul(torch.diag(n), P) - counts, N)

    print("gradient with respect to A")
    print(A.grad)
    print(torch.matmul(G, B))
    assert torch.allclose(A.grad, torch.matmul(G, B)), "grad_A loss should equal G*B"

    print("gradient with respect to B")
    print(B.grad)
    print(torch.matmul(G.H, A))
    assert torch.allclose(B.grad, torch.matmul(G.H, A)), "grad_B loss should equal G^T*A"

def compute_counts(pairs, V):
    counts = torch.zeros((V, V))
    for (r, c) in pairs:
        counts[r,c] += 1
    return counts

def compute_change(loss, last_loss):
    if last_loss is None:
        return loss
    return last_loss - loss

def show_gradient(pairs, mapping, model):
    V = len(mapping)
    model = torch.zeros((V, V), requires_grad=True)
    loss = compute_loss(model, pairs, V)
    loss.backward(retain_graph=True)
    return model.grad

def compute_loss(model, pairs, V):
    row_indicies = torch.tensor([r for (r,c) in pairs])
    col_indicies = torch.tensor([c for (r,c) in pairs])
    probs = F.log_softmax(model, 1)
    likelihood_loss = -probs[row_indicies, col_indicies].mean()
    return likelihood_loss

tiny_alphabet()
