"""Companion experiments for 3Blue1Brown Chapter 2: gradient descent.

  A  rolling downhill: starting point, local minima, learning rate      -> figures/ch2_a_descent_1d.png
  B  the gradient = how much each knob matters (real network)          -> figures/ch2_b_gradient_importance.png
  C  the real cost landscape between the random start and the trained net -> figures/ch2_c_landscape_slice.png
  D  the video's ending: can a network memorise RANDOM labels?           -> figures/ch2_d_random_labels.png

Run from the repo root:  .venv/bin/python 00-foundations/01-3b1b-neural-networks/code/ch2_experiments.py
"""
import copy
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
    return ((tr.data.float() / 255).reshape(-1, 784).to(DEV), tr.targets.to(DEV),
            (te.data.float() / 255).reshape(-1, 784).to(DEV), te.targets.to(DEV))


def video_net():
    return nn.Sequential(nn.Linear(784, 16), nn.Sigmoid(), nn.Linear(16, 16), nn.Sigmoid(),
                         nn.Linear(16, 10), nn.Sigmoid()).to(DEV)


def video_cost(net, X, Y):          # the video's cost: mean over images of sum (a - y)^2
    return ((net(X) - F.one_hot(Y, 10).float()) ** 2).sum(1).mean()


# ---------------------------------------------------------------------------
def a_descent_1d():
    C = lambda w: 0.05 * w ** 4 - 0.6 * w ** 2 + 0.35 * w + 2.2          # two valleys: a deep one and a shallow one
    dC = lambda w: 0.2 * w ** 3 - 1.2 * w + 0.35
    w = np.linspace(-4, 4, 400)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ax[0].plot(w, C(w), "k", lw=2)
    for w0, col in [(-3.8, "#4C72B0"), (0.3, "#C44E52"), (3.6, "#55A868")]:
        p = [w0]
        for _ in range(40):
            p.append(p[-1] - 0.1 * dC(p[-1]))
        p = np.array(p)
        ax[0].plot(p, C(p), "o-", color=col, ms=4, label=f"start at w = {w0} → ends at {p[-1]:.2f}  (C = {C(p[-1]):.2f})")
    ax[0].set_title("Where you START decides which valley you end in\n(local minimum vs global minimum)")
    ax[0].set_xlabel("weight w"); ax[0].set_ylabel("cost C(w)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    ax[1].plot(w, C(w), "k", lw=2)
    for lr, col in [(0.02, "#4C72B0"), (0.25, "#55A868"), (1.3, "#C44E52")]:
        p = [3.6]
        for _ in range(25):
            p.append(np.clip(p[-1] - lr * dC(p[-1]), -4, 4))
        p = np.array(p)
        ax[1].plot(p, C(p), "o-", color=col, ms=4, alpha=0.85, label=f"learning rate {lr}")
    ax[1].set_title("The LEARNING RATE: too small crawls, too big jumps around")
    ax[1].set_xlabel("weight w"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "ch2_a_descent_1d.png"), dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
def b_gradient_importance(X, Y):
    torch.manual_seed(0)
    net = video_net()
    loss = video_cost(net, X[:5000], Y[:5000]); loss.backward()
    g = net[0].weight.grad.abs()                        # (16, 784): |dC/dw| for every first-layer weight
    allg = torch.cat([p.grad.abs().flatten() for p in net.parameters()]).cpu().numpy()
    allg_sorted = np.sort(allg)[::-1]
    top10 = allg_sorted[: len(allg) // 10].sum() / allg.sum()
    border_zero = (g.sum(0).reshape(28, 28).cpu() == 0).sum().item()
    print(f"B. gradient of the cost w.r.t. all {len(allg):,} parameters (random start, 5,000 images):")
    print(f"   the top 10% of knobs carry {100 * top10:.0f}% of the total gradient size")
    print(f"   {border_zero} of 784 pixel positions get EXACTLY zero gradient (always-black border pixels)")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    im = ax[0].imshow(g.sum(0).reshape(28, 28).cpu(), cmap="magma"); fig.colorbar(im, ax=ax[0])
    ax[0].set_title("Σ |∂C/∂w| over the 16 neurons, per input pixel\n(bright = these knobs matter most right now)")
    ax[0].axis("off")
    ax[1].plot(np.arange(1, len(allg) + 1) / len(allg) * 100, np.cumsum(allg_sorted) / allg.sum() * 100)
    ax[1].axvline(10, color="gray", ls=":"); ax[1].axhline(100 * top10, color="gray", ls=":")
    ax[1].set_xlabel("% of knobs (sorted by |gradient|, largest first)"); ax[1].set_ylabel("% of total |gradient|")
    ax[1].set_title(f"A few knobs matter much more than the rest\n(top 10% → {100 * top10:.0f}% of the gradient)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "ch2_b_gradient_importance.png"), dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
def c_landscape_slice(X, Y, Xt, Yt):
    torch.manual_seed(0)
    net = video_net()
    start = copy.deepcopy(net.state_dict())
    opt = torch.optim.SGD(net.parameters(), lr=3.0)
    for ep in range(5):
        perm = torch.randperm(X.shape[0], device=DEV)
        for k in range(0, X.shape[0], 32):
            i = perm[k:k + 32]; l = video_cost(net, X[i], Y[i]); opt.zero_grad(); l.backward(); opt.step()
    end = copy.deepcopy(net.state_dict())
    alphas = np.linspace(-0.5, 1.5, 41); costs, accs = [], []
    probe = video_net()
    with torch.no_grad():
        for a in alphas:
            probe.load_state_dict({k: (1 - a) * start[k] + a * end[k] for k in start})
            costs.append(video_cost(probe, X[:10000], Y[:10000]).item())
            accs.append((probe(Xt).argmax(1) == Yt).float().mean().item() * 100)
    print(f"C. cost along the straight line from random start (α=0) to trained net (α=1): "
          f"{costs[10]:.3f} → {costs[30]:.3f};  accuracy {accs[10]:.1f}% → {accs[30]:.1f}%")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(alphas, costs, "o-", ms=3, label="cost C"); ax.set_xlabel("α   (0 = random start, 1 = trained)")
    ax.set_ylabel("cost C"); ax.axvline(0, color="gray", ls=":"); ax.axvline(1, color="gray", ls=":")
    ax2 = ax.twinx(); ax2.plot(alphas, accs, color="#55A868", label="test accuracy"); ax2.set_ylabel("test accuracy (%)")
    ax.set_title("A 1-D slice through the real 13,002-dimensional cost landscape:\n"
                 "walking in a straight line from the start to the trained weights")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2)
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "ch2_c_landscape_slice.png"), dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
def d_random_labels(X, Y, Xt, Yt):
    """Zhang et al. 2017, discussed at the end of the video: same images, labels shuffled at random."""
    n = 10000
    Xs, Ys = X[:n], Y[:n]
    Yrand = Ys[torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(DEV)]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    print("D. 784-512-512-10 ReLU network, 10,000 training images, Adam:")
    for labels, name, col in [(Ys, "true labels", "#4C72B0"), (Yrand, "RANDOM labels", "#C44E52")]:
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10)).to(DEV)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3); tr_acc, te_acc = [], []
        for ep in range(60):
            perm = torch.randperm(n, device=DEV)
            for k in range(0, n, 128):
                i = perm[k:k + 128]; l = F.cross_entropy(net(Xs[i]), labels[i]); opt.zero_grad(); l.backward(); opt.step()
            with torch.no_grad():
                tr_acc.append((net(Xs).argmax(1) == labels).float().mean().item() * 100)
                te_acc.append((net(Xt).argmax(1) == Yt).float().mean().item() * 100)
        reach = next((e + 1 for e, a in enumerate(tr_acc) if a >= 99), None)
        print(f"   {name:13s}: training accuracy {tr_acc[-1]:.1f}% (99% reached at epoch {reach}),"
              f" test accuracy {te_acc[-1]:.1f}%")
        ax[0].plot(range(1, 61), tr_acc, color=col, label=name)
        ax[1].plot(range(1, 61), te_acc, color=col, label=name)
    ax[0].set_title("TRAINING accuracy: it can memorise even random labels\n(but it takes much longer)")
    ax[1].set_title("TEST accuracy: memorising random labels\nteaches nothing (10% = guessing)")
    for a in ax:
        a.set_xlabel("epoch"); a.set_ylabel("accuracy (%)"); a.legend(); a.grid(alpha=0.3); a.set_ylim(0, 102)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "ch2_d_random_labels.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    X, Y, Xt, Yt = load()
    a_descent_1d()
    b_gradient_importance(X, Y)
    c_landscape_slice(X, Y, Xt, Yt)
    d_random_labels(X, Y, Xt, Yt)
