"""Experiments that answer the questions I had after Chapter 1.

  Q1  layers / neurons vs accuracy           -> figures/q1_width_depth.png
  Q2  what do layers represent?              -> figures/q2_representations.png   (+ linear-probe accuracy)
  Q5  how are weights initialised?           -> figures/q5_initialisation.png
  Q6  sigmoid vs ReLU, no activation at all  -> figures/q6_activations.png, figures/q6_vanishing_gradient.png
  Q7  what does the bias do?                 -> figures/q7_bias.png

Uses PyTorch only for speed; the network is the same kind as in the video (fully connected layers).
Run from the repo root:  .venv/bin/python 00-foundations/01-3b1b-neural-networks/code/ch1_questions.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(HERE, "figures")
DATA = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data")
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load():
    tr = datasets.MNIST(DATA, train=True, download=True)
    te = datasets.MNIST(DATA, train=False, download=True)
    X = (tr.data.float() / 255).reshape(-1, 784).to(DEV); Y = tr.targets.to(DEV)
    Xt = (te.data.float() / 255).reshape(-1, 784).to(DEV); Yt = te.targets.to(DEV)
    return X, Y, Xt, Yt


def mlp(sizes, act="relu", bias=True):
    layers = []
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(m, n, bias=bias))
        if i < len(sizes) - 2 and act != "none":
            layers.append({"relu": nn.ReLU(), "sigmoid": nn.Sigmoid()}[act])
    return nn.Sequential(*layers).to(DEV)


def fit(model, X, Y, epochs=3, lr=1e-3, opt="adam", batch=128, loss="ce"):
    o = torch.optim.Adam(model.parameters(), lr=lr) if opt == "adam" else torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(X.shape[0], device=DEV)
        for k in range(0, X.shape[0], batch):
            i = perm[k:k + batch]
            out = model(X[i])
            if loss == "ce":
                l = F.cross_entropy(out, Y[i])
            else:                                   # the video's cost: squared error on sigmoid outputs
                l = ((torch.sigmoid(out) - F.one_hot(Y[i], 10).float()) ** 2).sum(1).mean()
            o.zero_grad(); l.backward(); o.step()
    return model


@torch.no_grad()
def acc(model, X, Y):
    return (model(X).argmax(1) == Y).float().mean().item() * 100


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
def q1_width_depth(X, Y, Xt, Yt):
    print("\nQ1. How many neurons / layers?  (each model: 3 epochs, Adam, ReLU)")
    widths = [2, 4, 8, 16, 32, 64, 128, 256, 512]
    res_w = []
    torch.manual_seed(0)
    lin = fit(mlp([784, 10]), X, Y)
    print(f"  no hidden layer (pure linear)   params {n_params(lin):>7,}  train {acc(lin, X, Y):5.2f}%  test {acc(lin, Xt, Yt):5.2f}%")
    for w in widths:
        torch.manual_seed(0); m = fit(mlp([784, w, 10]), X, Y)
        res_w.append((w, n_params(m), acc(m, X, Y), acc(m, Xt, Yt)))
        print(f"  1 hidden layer, {w:3d} neurons     params {res_w[-1][1]:>7,}  train {res_w[-1][2]:5.2f}%  test {res_w[-1][3]:5.2f}%")
    res_d = []
    for d in [1, 2, 3, 4, 6]:
        torch.manual_seed(0); m = fit(mlp([784] + [16] * d + [10]), X, Y)
        res_d.append((d, n_params(m), acc(m, X, Y), acc(m, Xt, Yt)))
        print(f"  {d} hidden layers of 16           params {res_d[-1][1]:>7,}  train {res_d[-1][2]:5.2f}%  test {res_d[-1][3]:5.2f}%")
    torch.manual_seed(0)
    flat = fit(mlp([784, 16, 16, 10], act="none"), X, Y)
    print(f"  784-16-16-10 with NO activation params {n_params(flat):>7,}  test {acc(flat, Xt, Yt):5.2f}%  "
          "(= a linear model: layers collapse)")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].semilogx([r[0] for r in res_w], [r[3] for r in res_w], "o-", label="test")
    ax[0].semilogx([r[0] for r in res_w], [r[2] for r in res_w], "s--", alpha=0.7, label="train")
    ax[0].axhline(acc(lin, Xt, Yt), color="gray", ls=":", label="no hidden layer (linear)")
    ax[0].set_xlabel("neurons in the hidden layer (log scale)"); ax[0].set_ylabel("accuracy (%)")
    ax[0].set_title("WIDTH: more neurons help, with diminishing returns"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot([r[0] for r in res_d], [r[3] for r in res_d], "o-", label="test")
    ax[1].plot([r[0] for r in res_d], [r[2] for r in res_d], "s--", alpha=0.7, label="train")
    ax[1].set_xlabel("number of hidden layers (16 neurons each)"); ax[1].set_ylabel("accuracy (%)")
    ax[1].set_title("DEPTH at width 16: little gain on an easy task"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q1_width_depth.png"), dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
def q2_representations(X, Y, Xt, Yt):
    print("\nQ2. What do layers represent?  (the video's 784-16-16-10 sigmoid network)")
    torch.manual_seed(0)
    net = fit(mlp([784, 16, 16, 10], act="sigmoid"), X, Y, epochs=10)
    print(f"  network test accuracy {acc(net, Xt, Yt):.2f}%")
    with torch.no_grad():
        h1 = net[1](net[0](Xt)); h2 = net[3](net[2](h1))
        H1 = net[1](net[0](X)); H2 = net[3](net[2](H1))
    reps = {"input pixels (784 numbers)": (X, Xt), "hidden layer 1 (16 numbers)": (H1, h1),
            "hidden layer 2 (16 numbers)": (H2, h2)}
    # linear probe: how well can a straight-line (linear) classifier read the digit off each representation?
    print("  linear probe = best LINEAR classifier trained on that layer's activations:")
    for name, (Ftr, Fte) in reps.items():
        torch.manual_seed(0); probe = fit(nn.Linear(Ftr.shape[1], 10).to(DEV), Ftr, Y, epochs=5, lr=1e-2)
        print(f"    {name:30s} -> {acc(probe, Fte, Yt):5.2f}%")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    idx = torch.arange(3000)
    for ax, (name, (_, Fte)) in zip(axes, reps.items()):
        Z = Fte[idx].cpu().numpy(); Z = Z - Z.mean(0)
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)          # PCA: the 2 most informative directions
        P = Z @ Vt[:2].T
        sc = ax.scatter(P[:, 0], P[:, 1], c=Yt[idx].cpu().numpy(), cmap="tab10", s=4)
        ax.set_title(name, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(sc, ax=axes, ticks=range(10), label="true digit")
    fig.suptitle("Each layer is a new DESCRIPTION of the same 3,000 test images (2-D PCA view, colour = digit).\n"
                 "Layer by layer the digits get pulled apart into separate groups.", fontsize=10, y=1.06)
    fig.savefig(os.path.join(FIG, "q2_representations.png"), dpi=130, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------------------
def q5_initialisation(X, Y, Xt, Yt):
    print("\nQ5. How do we choose the starting weights?  (784-16-16-10 sigmoid, plain SGD, 3 epochs)")
    schemes = {
        "all zeros": lambda w: nn.init.zeros_(w),
        "all 0.5 (constant)": lambda w: nn.init.constant_(w, 0.5),
        "random, too big N(0, 1)": lambda w: nn.init.normal_(w, 0, 1.0),
        "random, tiny N(0, 0.001)": lambda w: nn.init.normal_(w, 0, 0.001),
        "random, Xavier N(0, 1/n_in)": lambda w: nn.init.normal_(w, 0, 1 / np.sqrt(w.shape[1])),
    }
    names, accs = [], []
    for name, init in schemes.items():
        torch.manual_seed(0)
        net = mlp([784, 16, 16, 10], act="sigmoid")
        for m in net:
            if isinstance(m, nn.Linear):
                init(m.weight); nn.init.zeros_(m.bias)
        fit(net, X, Y, epochs=3, lr=1.0, opt="sgd", batch=32, loss="mse")
        w1 = net[0].weight
        identical = bool(torch.allclose(w1, w1[0:1].expand_as(w1)))
        names.append(name); accs.append(acc(net, Xt, Yt))
        print(f"  {name:30s} test {accs[-1]:5.2f}%   all 16 first-layer neurons identical after training? {identical}")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(names, accs, color=["#C44E52", "#C44E52", "#DD8452", "#DD8452", "#55A868"])
    for i, a in enumerate(accs):
        ax.text(a + 1, i, f"{a:.1f}%", va="center")
    ax.set_xlim(0, 105); ax.set_xlabel("test accuracy after 3 epochs (%)")
    ax.set_title("Same network, same training, different STARTING weights")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q5_initialisation.png"), dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
def q6_activations(X, Y, Xt, Yt):
    z = np.linspace(-6, 6, 400)
    sig = 1 / (1 + np.exp(-z))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(z, sig, label="sigmoid"); ax[0].plot(z, np.tanh(z), label="tanh")
    ax[0].plot(z, np.maximum(0, z), label="ReLU = max(0, z)")
    ax[0].set_ylim(-1.2, 3); ax[0].set_title("activation functions"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(z, sig * (1 - sig), label="sigmoid'  (max 0.25!)")
    ax[1].plot(z, 1 - np.tanh(z) ** 2, label="tanh'  (max 1)")
    ax[1].plot(z, (z > 0).astype(float), label="ReLU'  (exactly 1 when active)")
    ax[1].set_title("their slopes = what backprop multiplies by"); ax[1].legend(); ax[1].grid(alpha=0.3)
    for a in ax:
        a.set_xlabel("z")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q6_activations.png"), dpi=130); plt.close(fig)

    print("\nQ6. Sigmoid vs ReLU in a DEEP network (10 hidden layers x 64 neurons, plain SGD)")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for act, col in [("sigmoid", "#C44E52"), ("relu", "#4C72B0")]:
        torch.manual_seed(0)
        net = mlp([784] + [64] * 10 + [10], act=act)
        if act == "relu":
            for m in net:
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        # gradient size per layer at the start of training
        out = net(X[:512]); F.cross_entropy(out, Y[:512]).backward()
        g = [m.weight.grad.norm().item() for m in net if isinstance(m, nn.Linear)]
        net.zero_grad()
        ax[0].semilogy(range(1, len(g) + 1), g, "o-", color=col, label=act)
        curve = []
        opt = torch.optim.SGD(net.parameters(), lr=0.05)
        for ep in range(3):
            perm = torch.randperm(X.shape[0], device=DEV)
            for k in range(0, X.shape[0], 64):
                i = perm[k:k + 64]
                l = F.cross_entropy(net(X[i]), Y[i]); opt.zero_grad(); l.backward(); opt.step()
            curve.append(acc(net, Xt, Yt))
        ax[1].plot([1, 2, 3], curve, "o-", color=col, label=act)
        print(f"  {act:7s}: gradient size layer 1 = {g[0]:.2e}, last layer = {g[-1]:.2e} (ratio {g[-1] / g[0]:.0e});"
              f"  test accuracy after 1/2/3 epochs: " + " / ".join(f"{c:.1f}%" for c in curve))
    ax[0].set_xlabel("layer (1 = first, next to the input)"); ax[0].set_ylabel("size of gradient (log)")
    ax[0].set_title("Vanishing gradient: with sigmoid, early layers\nreceive almost no learning signal")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("test accuracy (%)"); ax[1].set_title("Result: deep sigmoid net barely learns")
    for a in ax:
        a.legend(); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q6_vanishing_gradient.png"), dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
def q7_bias(X, Y, Xt, Yt):
    print("\nQ7. What does the bias do?")
    # (a) toy: one neuron must output ~1 when x > 3 and ~0 when x < 3
    x = torch.linspace(0, 6, 200).unsqueeze(1); t = (x > 3).float()
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for use_bias, col in [(False, "#C44E52"), (True, "#4C72B0")]:
        torch.manual_seed(0); n = nn.Linear(1, 1, bias=use_bias)
        o = torch.optim.Adam(n.parameters(), lr=0.1)
        for _ in range(2000):
            l = F.binary_cross_entropy(torch.sigmoid(n(x)), t); o.zero_grad(); l.backward(); o.step()
        with torch.no_grad():
            y = torch.sigmoid(n(x))
        lab = (f"with bias: σ({n.weight.item():.1f}·x {n.bias.item():+.1f}) → switches at x = "
               f"{-n.bias.item() / n.weight.item():.2f}" if use_bias else f"no bias: σ({n.weight.item():.2f}·x)")
        ax[0].plot(x, y, color=col, lw=2, label=lab)
    ax[0].plot(x, t, "k:", label="target: 1 if x > 3")
    ax[0].set_title("One neuron. Without a bias the switch point is stuck at x = 0;\nthe bias moves it to where it is needed")
    ax[0].legend(fontsize=8); ax[0].set_xlabel("x"); ax[0].grid(alpha=0.3)
    # (b) MNIST with and without biases
    res = []
    for use_bias in [True, False]:
        torch.manual_seed(0); net = fit(mlp([784, 16, 16, 10], act="sigmoid", bias=use_bias), X, Y, epochs=5)
        res.append((use_bias, n_params(net), acc(net, Xt, Yt)))
        print(f"  MNIST 784-16-16-10 sigmoid, bias={str(use_bias):5s}: params {res[-1][1]:,}, test {res[-1][2]:.2f}%")
    ax[1].bar(["with biases\n(13,002 params)", "without biases\n(12,960 params)"], [r[2] for r in res],
              color=["#4C72B0", "#C44E52"])
    for i, r in enumerate(res):
        ax[1].text(i, r[2] + 0.3, f"{r[2]:.2f}%", ha="center")
    ax[1].set_ylim(80, 100); ax[1].set_title("MNIST: removing the 42 biases"); ax[1].set_ylabel("test accuracy (%)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q7_bias.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    X, Y, Xt, Yt = load()
    q1_width_depth(X, Y, Xt, Yt)
    q2_representations(X, Y, Xt, Yt)
    q5_initialisation(X, Y, Xt, Yt)
    q6_activations(X, Y, Xt, Yt)
    q7_bias(X, Y, Xt, Yt)
