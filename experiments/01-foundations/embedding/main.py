import torch
import numpy as np
import torch.nn.functional as F
import random
import math

torch.set_default_dtype(torch.float64)

torch.set_printoptions(
    precision=5,
    sci_mode=False,
    linewidth=100,
    threshold=1000,
    edgeitems=3
)

MAX_STEPS = 100000

def full_alphabet():
    vocabulary = [chr(i) for i in range(ord('a'), ord('z')+1)]
    corpus = """this is a sentence using only lowercase letters and there are no foxes and zebras involved
    i dont know if we will have enough data here to really learn the distribution because with
    maybe if i keep typing we will find something useful but definitely not enough words
    that have all the letters like zoo and zap or fuzzy it was hard to find just the letters that
    were missing i was jumping quickly to acquire janky new words
    twenty six characters in our alphabet it is hard to get enough transitions to learn something
    useful the more i type the more i think that this is nonsense there is a lot of words in here
    that probably only show up once not sure if all letters are getting some transitions or not
    """
    char_to_id = {}
    id_to_char = {}
    for i,c in enumerate(vocabulary):
        char_to_id[c] = i
        id_to_char[i] = c
    V = len(char_to_id)
    split_point = len(corpus) - (len(corpus) // 3)
    training, validation = corpus[:split_point], corpus[split_point:]
    pairs = training_pairs(training, char_to_id)
    validation_pairs = training_pairs(validation, char_to_id)

    unrestricted_model = torch.zeros((V,V), requires_grad=True)
    run_analysis_unrestricted(vocabulary, pairs, unrestricted_model, quiet=True)

    print("UNRESTRICTED")
    unrestricted_training_loss = compute_loss(unrestricted_model, pairs, V)
    unrestricted_validation_loss = compute_loss(unrestricted_model, validation_pairs, V)
    print(f"training loss={unrestricted_training_loss}, validation loss={unrestricted_validation_loss}")

    for d in range(2,10,2):
        #d = 8
        g_cpu = torch.Generator()
        g_cpu.manual_seed(2147483647)
        A = torch.zeros((V, d), requires_grad=True)
        B = torch.rand((V, d), requires_grad=True, generator=g_cpu)
        run_analysis(vocabulary, pairs, A, B, quiet=True)

        embedding_model = torch.matmul(A, B.H)
        print(f"EMBEDDING d={d}")
        embedding_training_loss = compute_loss(embedding_model, pairs, V)
        embedding_validation_loss = compute_loss(embedding_model, validation_pairs, V)
        print(f"training loss={embedding_training_loss}, validation loss={embedding_validation_loss}")

    counts = compute_counts(pairs, V)
    n = counts.sum(dim=1)
    N = counts.sum()
    # xlogy gives 0 log 0 = 0 so we can ignore those infinite values when there are no
    # observations
    best_loss = (torch.special.xlogy(n, n).sum() - torch.special.xlogy(counts, counts).sum()) / N
    print(best_loss)


def tiny_alphabet():
    vocabulary = ['a', 'b', 'c']
    pairs = [(0,1), (0,2)]
    A = torch.tensor([[0.1, 0.2], [0.3, 0.25], [0.15, 0.05]], requires_grad=True)
    B = torch.tensor([[0.05, 0.3], [0.15, 0.2], [0.1, 0.15]], requires_grad=True)
    run_analysis(vocabulary, pairs, A, B)

def cyclic_alphabet_unrestricted():
    vocabulary = ['a', 'b', 'c']
    pairs = [(0,0),
              (0,1), (0,1), (0,1), (0,1), 
              (0,2),
              (1,0), 
              (1,1),
              (1,2),(1,2),(1,2),(1,2),
              (2,0),(2,0),(2,0),(2,0),
              (2,1),
              (2,2)]
    model = torch.tensor([[0.1, 0.2, 0.3], [0.2, 0.05, 0.3], [0.1, 0.22, 0.15]], requires_grad=True)
    run_analysis_unrestricted(vocabulary, pairs, model)

def cyclic_alphabet_d1():
    vocabulary = ['a', 'b', 'c']
    pairs = [(0,0),
              (0,1), (0,1), (0,1), (0,1), 
              (0,2),
              (1,0), 
              (1,1),
              (1,2),(1,2),(1,2),(1,2),
              (2,0),(2,0),(2,0),(2,0),
              (2,1),
              (2,2)]
    A = torch.tensor([[0.1], [0.3], [0.15]], requires_grad=True)
    B = torch.tensor([[0.05], [0.15], [0.1]], requires_grad=True)
    run_analysis(vocabulary, pairs, A, B)

def cyclic_alphabet_d2():
    vocabulary = ['a', 'b', 'c']
    pairs = [(0,0),
              (0,1), (0,1), (0,1), (0,1), 
              (0,2),
              (1,0), 
              (1,1),
              (1,2),(1,2),(1,2),(1,2),
              (2,0),(2,0),(2,0),(2,0),
              (2,1),
              (2,2)]
    A = torch.tensor([[0.1, 0.2], [0.3, 0.1], [0.15, 0.05]], requires_grad=True)
    B = torch.tensor([[0.05, 0.1], [0.15, 0.3], [0.2, 0.1]], requires_grad=True)
    run_analysis(vocabulary, pairs, A, B)

def run_analysis(vocabulary, pairs, A, B, quiet=False):
    char_to_id = {}
    id_to_char = {}
    for i,c in enumerate(vocabulary):
        char_to_id[c] = i
        id_to_char[i] = c
    V = len(char_to_id)

    model = torch.matmul(A, B.H)
    if not quiet:
        print("initial P")
        print(F.softmax(model, 1))
    model.retain_grad()

    loss = compute_loss(model, pairs, V)
    loss.backward(retain_graph=True)

    counts = compute_counts(pairs, V)
    n = torch.matmul(counts,torch.ones(V))
    N = torch.matmul(n, torch.ones(V))
    P = F.softmax(torch.matmul(A, B.H), 1)
    G = torch.div(torch.matmul(torch.diag(n), P) - counts, N)

    if not quiet:
        print("gradient with respect to A")
        print(A.grad)
        print(torch.matmul(G, B))
    assert torch.allclose(A.grad, torch.matmul(G, B)), "grad_A loss should equal G*B"

    if not quiet:
        print("gradient with respect to B")
        print(B.grad)
        print(torch.matmul(G.H, A))
    assert torch.allclose(B.grad, torch.matmul(G.H, A)), "grad_B loss should equal G^T*A"

    analytic_learning(pairs, V, A, B, quiet=quiet)

    if not quiet:
        print("learned A")
        print(A)
        print("learned B")
        print(B)

    if not quiet:
        print("learned P")
        print(F.softmax(torch.matmul(A, B.H), 1))

    if not quiet:
        print("final A grad")
        print(torch.matmul(G, B))
        print("final B grad")
        print(torch.matmul(G.H, A))

def run_analysis_unrestricted(vocabulary, pairs, model, quiet=False):
    char_to_id = {}
    id_to_char = {}
    for i,c in enumerate(vocabulary):
        char_to_id[c] = i
        id_to_char[i] = c
    V = len(char_to_id)

    if not quiet:
        print("initial P")
        print(F.softmax(model, 1))

    loss = compute_loss(model, pairs, V)
    loss.backward(retain_graph=True)

    counts = compute_counts(pairs, V)
    n = torch.matmul(counts,torch.ones(V))
    N = torch.matmul(n, torch.ones(V))
    P = F.softmax(model, 1)
    G = torch.div(torch.matmul(torch.diag(n), P) - counts, N)

    if not quiet:
        print("gradient with respect to W")
        print(model.grad)
        print(G)
    assert torch.allclose(model.grad, G), "grad_W loss should equal G"

    analytic_learning_unrestricted(pairs, V, model, quiet=quiet)

    if not quiet:
        print("learned W")
        print(model)

    if not quiet:
        print("learned P")
        print(F.softmax(model, 1))

def compute_counts(pairs, V):
    counts = torch.zeros((V, V))
    for (r, c) in pairs:
        counts[r,c] += 1
    return counts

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

def analytic_learning(pairs, V, A, B, quiet=False):
    last_loss = None
    learning_rate = 0.7
    eps = 1e-7
    counts = compute_counts(pairs, V)
    n = torch.matmul(counts, torch.ones(V))
    N = torch.matmul(n, torch.ones(V))

    for i in range(MAX_STEPS):
        model = torch.matmul(A, B.H)

        loss = compute_loss(model, pairs, V)
        if not quiet:
            print(f"i={i}, loss={loss}")
        loss_change = compute_change(loss, last_loss)
        if loss_change.abs() < eps:
            print(f"Done training after: {i} steps")
            break
        if loss_change < -eps:
            print(f"Increase in loss, stopping training after: {i} steps")
            break
        last_loss = loss

        P = F.softmax(model, 1)
        G = torch.div(torch.matmul(torch.diag(n), P) - counts, N)

        gradA = torch.matmul(G, B)
        gradB = torch.matmul(G.H, A)

        with torch.no_grad():
            A.add_(gradA, alpha=-learning_rate)
            B.add_(gradB, alpha=-learning_rate)
            A.grad.zero_()
            B.grad.zero_()

def analytic_learning_unrestricted(pairs, V, model, quiet=False):
    last_loss = None
    learning_rate = 0.7
    eps = 1e-7
    counts = compute_counts(pairs, V)
    n = torch.matmul(counts, torch.ones(V))
    N = torch.matmul(n, torch.ones(V))

    for i in range(MAX_STEPS):
        loss = compute_loss(model, pairs, V)
        if not quiet:
            print(f"i={i}, loss={loss}")
        loss_change = compute_change(loss, last_loss)
        if loss_change.abs() < eps:
            print(f"Done training after: {i} steps")
            break
        if loss_change < -eps:
            print(f"Increase in loss, stopping training after: {i} steps")
            break
        last_loss = loss

        P = F.softmax(model, 1)
        G = torch.div(torch.matmul(torch.diag(n), P) - counts, N)

        with torch.no_grad():
            model.add_(G, alpha=-learning_rate)
            model.grad.zero_()

full_alphabet()
