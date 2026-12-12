"""P02 - Cost and gradient descent (3Blue1Brown Chapter 2).

Fill in every TODO (NumPy only), then run from the repo root:
    .venv/bin/python practice/p02_cost_and_gradient_descent/check.py
The checker also draws YOUR gradient-descent path:  practice/p02_cost_and_gradient_descent/my_descent.png
"""
import numpy as np


def one_hot(labels, n_classes=10):
    """labels: integer array shape (N,)  ->  shape (n_classes, N), column i has a 1 at row labels[i].
    Example: one_hot(np.array([3]))[:, 0] == [0,0,0,1,0,0,0,0,0,0]
    """
    # TODO
    raise NotImplementedError


def cost(outputs, Y):
    """The video's cost, averaged over the batch.
    outputs, Y: shape (10, N).   C0 for one image = sum over the 10 outputs of (output - target)^2
    return: the MEAN of C0 over the N images (a single number)
    """
    # TODO
    raise NotImplementedError


def numerical_gradient(f, w, eps=1e-5):
    """Estimate the gradient of a function f(w) -> number, by nudging each entry of w.
    For every index i:  df/dw_i ~ ( f(w with w_i + eps) - f(w with w_i - eps) ) / (2 eps)
    w: 1-D NumPy array. Return an array with the same shape. Do NOT modify w permanently.
    """
    # TODO
    raise NotImplementedError


def gradient_descent(f, w0, lr, steps):
    """Repeat:  w <- w - lr * gradient(f, w)   (use your numerical_gradient).
    Return an array of shape (steps + 1, len(w0)) with every position visited, starting with w0.
    """
    # TODO
    raise NotImplementedError
