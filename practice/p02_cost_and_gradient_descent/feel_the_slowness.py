"""Use YOUR numerical_gradient (P02) on the real 13,002-parameter network from P01, for ONE training step.

This is why backpropagation (P03) exists. Run from the repo root after P01 and P02 pass:
    .venv/bin/python practice/p02_cost_and_gradient_descent/feel_the_slowness.py
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "p01_neuron_and_layer"))
import exercise as p01  # noqa: E402
from common_data import load_mnist  # noqa: E402

sys.path.insert(0, HERE)
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("p02", os.path.join(HERE, "exercise.py"))
p02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p02)

sizes = [784, 16, 16, 10]
Ws, bs = p01.init_params(sizes)
X, Y, y, *_ = load_mnist()
Xb, Yb = X[:, :100], Y[:, :100]
shapes = [W.shape for W in Ws] + [b.shape for b in bs]


def unpack(v):
    out, k = [], 0
    for s in shapes:
        n = int(np.prod(s)); out.append(v[k:k + n].reshape(s)); k += n
    return out[:3], out[3:]


def f(v):
    W, b = unpack(v)
    outs = np.stack([p01.forward(Xb[:, i], W, b) for i in range(Xb.shape[1])], axis=1)
    return p02.cost(outs, Yb)


v = np.concatenate([a.ravel() for a in Ws + bs])
print(f"{v.size:,} parameters; cost on 100 images = {f(v):.4f}")
t = time.perf_counter()
g = p02.numerical_gradient(f, v)
dt = time.perf_counter() - t
print(f"ONE gradient by nudging every knob: {dt:.1f} s  ({2 * v.size:,} full forward passes over 100 images)")
print(f"Training needs thousands of steps -> about {dt * 5000 / 3600:.0f} hours for 5,000 steps.")
print("Backpropagation computes the same gradient with ONE forward + ONE backward pass. Build it in P03!")
