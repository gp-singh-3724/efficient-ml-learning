"""P01 - Neuron and layer (3Blue1Brown Chapter 1).

Fill in every TODO using NumPy only. Then run the checker from the repo root:
    .venv/bin/python practice/p01_neuron_and_layer/check.py

Rules: no copying from 00-foundations/.../nn_from_scratch.py. Write it yourself; that is the point.
"""
import numpy as np


def sigmoid(z):
    """sigma(z) = 1 / (1 + e^(-z)). Must work for a number AND for a whole NumPy array (element by element)."""
    # TODO
    raise NotImplementedError


def neuron(a, w, b):
    """ONE neuron.
    a: activations of the previous layer, shape (n,)
    w: this neuron's weights, shape (n,)
    b: this neuron's bias, a number
    return: sigma(w . a + b), a number
    """
    # TODO
    raise NotImplementedError


def layer(a, W, b):
    """A WHOLE layer at once, using one matrix-vector product (no Python loop over neurons).
    a: shape (n_in,)
    W: shape (n_out, n_in)  - row j = weights INTO neuron j
    b: shape (n_out,)
    return: shape (n_out,)
    """
    # TODO
    raise NotImplementedError


def forward(x, Ws, bs):
    """The whole network: apply `layer` once per (W, b) pair, feeding each output into the next layer.
    x:  input, shape (784,)
    Ws: list of weight matrices, bs: list of bias vectors
    return: the output layer's activations
    """
    # TODO
    raise NotImplementedError


def count_params(sizes):
    """Number of weights + biases for a fully connected network with these layer sizes.
    Example: count_params([784, 16, 16, 10]) must be 13002.
    """
    # TODO
    raise NotImplementedError


def init_params(sizes, seed=0):
    """Random starting weights, scaled N(0, 1/n_in) (Xavier); biases zero.
    Return (Ws, bs) with Ws[i].shape == (sizes[i+1], sizes[i]) and bs[i].shape == (sizes[i+1],).
    Use rng = np.random.default_rng(seed).
    """
    # TODO
    raise NotImplementedError
