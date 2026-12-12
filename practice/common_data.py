"""Shared helper for the practice checkers: loads MNIST as NumPy arrays (column convention, like 3Blue1Brown).

X: (784, N) pixel values 0..1   Y: (10, N) one-hot   labels: (N,) integers
"""
import os

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_mnist():
    from torchvision import datasets      # only for downloading
    tr = datasets.MNIST(DATA, train=True, download=True)
    te = datasets.MNIST(DATA, train=False, download=True)
    X = tr.data.numpy().reshape(-1, 784).T.astype(np.float64) / 255.0
    Xt = te.data.numpy().reshape(-1, 784).T.astype(np.float64) / 255.0
    y, yt = tr.targets.numpy(), te.targets.numpy()
    return X, np.eye(10)[y].T, y, Xt, np.eye(10)[yt].T, yt
