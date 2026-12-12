"""P03 - Backpropagation (3Blue1Brown Chapters 3 and 4).

Now everything works on a BATCH of images at once (columns = images, like the videos' notation):
    X: (784, N)    Y: (10, N) one-hot    W[l]: (n_out, n_in)    b[l]: (n_out, 1)   <- note: column vector

Fill in every TODO (NumPy only), then run from the repo root:
    .venv/bin/python practice/p03_backprop/check.py
The checker verifies your gradients against finite differences, trains your network on MNIST,
and saves it to practice/p03_backprop/my_network.npz  (you will run it in C in P04).
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):
    """d sigma / dz. Hint: it can be written using sigmoid(z) itself."""
    # TODO
    raise NotImplementedError


def init_params(sizes, seed=0):
    rng = np.random.default_rng(seed)
    Ws = [rng.normal(0, 1, (n, m)) / np.sqrt(m) for m, n in zip(sizes[:-1], sizes[1:])]
    bs = [np.zeros((n, 1)) for n in sizes[1:]]
    return Ws, bs


def forward(X, Ws, bs):
    """Batch forward pass. Return (zs, activations):
        zs          = [z1, z2, ..., zL]          each z = W @ a_prev + b
        activations = [X, a1, a2, ..., aL]       each a = sigmoid(z)
    Backprop needs both lists.
    """
    # TODO
    raise NotImplementedError


def cost(X, Y, Ws, bs):
    """Mean over the batch of  sum_j (a_j - y_j)^2."""
    a = forward(X, Ws, bs)[1][-1]
    return np.mean(np.sum((a - Y) ** 2, axis=0))


def backward(X, Y, Ws, bs):
    """Gradients of cost(X, Y, Ws, bs) with respect to every W and b. Return (dWs, dbs), same shapes as (Ws, bs).

    The four equations (see the study guide, Chapter 4), with delta = dC0/dz:
        output layer:   delta_L = 2 (a_L - y) * sigma'(z_L)
        going back:     delta_l = (W_{l+1}^T @ delta_{l+1}) * sigma'(z_l)
        weights:        dC/dW_l = delta_l @ a_{l-1}^T   / N      (average over the N images in the batch)
        biases:         dC/db_l = mean of delta_l over the batch (keep shape (n, 1))
    """
    # TODO
    raise NotImplementedError


def sgd_train(X, Y, Ws, bs, epochs=3, batch=32, lr=3.0, seed=0):
    """Mini-batch stochastic gradient descent (Chapter 3).
    Each epoch: shuffle the image indices, cut them into mini-batches of `batch`,
    and for each mini-batch:  W -= lr * dW,  b -= lr * db  (using your backward()).
    Update Ws and bs in place (or rebuild the lists) and return (Ws, bs).
    """
    # TODO
    raise NotImplementedError
