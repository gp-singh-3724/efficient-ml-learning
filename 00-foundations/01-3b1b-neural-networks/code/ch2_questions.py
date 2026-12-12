"""Experiments that answer my questions after Chapter 2.

  Q1a saddle points: why high dimensions are different            -> figures/q2a_saddle.png
  Q1b many different minima, all equally good                      -> figures/q2b_many_minima.png
  Q1c the learning-rate limit  eta < 2 / curvature                 -> figures/q2c_lr_limit.png
  Q1d overfitting and underfitting                                 -> figures/q2d_polynomial.png, figures/q2d_overfitting.png
  Q2  does learning need exact backprop? (feedback alignment)      -> figures/q2e_feedback_alignment.png

Run from the repo root:  .venv/bin/python 00-foundations/01-3b1b-neural-networks/code/ch2_questions.py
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


def video_cost(net, X, Y):
    return ((net(X) - F.one_hot(Y, 10).float()) ** 2).sum(1).mean()


@torch.no_grad()
def acc(net, X, Y):
    return (net(X).argmax(1) == Y).float().mean().item() * 100


# ---------------------------------------------------------------------------
def q1a_saddle():
    C = lambda a, b: a ** 2 - b ** 2 + 0.25 * b ** 4            # saddle at (0,0), two minima at b = ±sqrt(2)
    g = lambda a, b: np.array([2 * a, -2 * b + b ** 3])
    rng = np.random.default_rng(0)
    paths = {}
    for name, noise in [("plain gradient descent", 0.0), ("with a little noise (like SGD)", 0.02)]:
        p = np.array([1.5, 1e-6]); path = [p.copy()]; esc = None
        for t in range(300):
            p = p - 0.05 * g(*p) + noise * rng.normal(size=2); path.append(p.copy())
            if esc is None and abs(p[1]) > 1.0:
                esc = t + 1
        paths[name] = (np.array(path), esc)
        print(f"Q1a saddle: {name:32s} escaped the saddle after {esc} steps")
    A, B = np.meshgrid(np.linspace(-1.8, 1.8, 300), np.linspace(-2, 2, 300))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].contourf(A, B, C(A, B), levels=30, cmap="viridis")
    for (name, (p, esc)), col in zip(paths.items(), ["white", "#FF9F43"]):
        ax[0].plot(p[:, 0], p[:, 1], ".-", color=col, ms=3, label=f"{name}: escaped after {esc} steps")
    ax[0].plot(0, 0, "rx", ms=12); ax[0].text(0.08, 0.12, "saddle", color="red")
    ax[0].legend(fontsize=7, loc="lower left"); ax[0].set_xlabel("w1"); ax[0].set_ylabel("w2")
    ax[0].set_title("A SADDLE: downhill in one direction, uphill in another.\nPlain descent stalls there; noise helps it escape")
    ax[1].axis("off")
    ax[1].text(0.02, 0.95, "Why minima are rare in high dimensions\n", fontsize=12, weight="bold", va="top")
    ax[1].text(0.02, 0.82,
               "At a flat point (gradient = 0), look at the curvature\nin every one of the n directions:\n\n"
               "  minimum: curves UP in all n directions\n  maximum: curves DOWN in all n directions\n"
               "  saddle:  some up, some down\n\n"
               "If each direction were a coin flip, a flat point is a\nminimum with probability (1/2)^n.\n\n"
               "  n = 2        →  1 in 4\n  n = 13,002   →  1 in 10^3914\n\n"
               "So in a big network almost every flat point is a SADDLE,\nnot a bad local minimum (Dauphin et al. 2014).",
               fontsize=10, va="top", family="monospace")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q2a_saddle.png"), dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
def train_video_net(seed, X, Y, epochs=3):
    torch.manual_seed(seed)
    net = video_net(); opt = torch.optim.SGD(net.parameters(), lr=3.0)
    for _ in range(epochs):
        perm = torch.randperm(X.shape[0], device=DEV)
        for k in range(0, X.shape[0], 32):
            i = perm[k:k + 32]; l = video_cost(net, X[i], Y[i]); opt.zero_grad(); l.backward(); opt.step()
    return net


def flat(net):
    return torch.cat([p.detach().flatten() for p in net.parameters()])


def q1b_many_minima(X, Y, Xt, Yt):
    nets = [train_video_net(s, X, Y) for s in range(8)]
    costs = [video_cost(n, X[:10000], Y[:10000]).item() for n in nets]
    accs = [acc(n, Xt, Yt) for n in nets]
    d = torch.stack([flat(n) for n in nets])
    dist = torch.cdist(d, d); mean_norm = d.norm(dim=1).mean().item()
    off = dist[~torch.eye(8, dtype=bool, device=DEV)].mean().item()
    print(f"Q1b 8 trainings from 8 random starts: final cost {np.mean(costs):.3f} ± {np.std(costs):.3f}, "
          f"test accuracy {np.mean(accs):.2f}% ± {np.std(accs):.2f}%")
    print(f"    but the 8 weight vectors are far apart: mean distance {off:.1f} vs mean length {mean_norm:.1f}")
    a_s = np.linspace(0, 1, 21); line = []
    probe = video_net(); s0, s1 = nets[0].state_dict(), nets[1].state_dict()
    with torch.no_grad():
        for a in a_s:
            probe.load_state_dict({k: (1 - a) * s0[k] + a * s1[k] for k in s0})
            line.append(video_cost(probe, X[:10000], Y[:10000]).item())
    print(f"    cost halfway between solution 1 and 2: {line[10]:.3f} (a hill between two valleys)")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar(range(1, 9), accs, color="#4C72B0"); ax[0].set_ylim(85, 100)
    for i, a in enumerate(accs):
        ax[0].text(i + 1, a + 0.3, f"{a:.1f}", ha="center", fontsize=8)
    ax[0].set_xlabel("random start (seed)"); ax[0].set_ylabel("test accuracy (%)")
    ax[0].set_title("8 different starting points → 8 DIFFERENT minima,\nall about equally good")
    ax[1].plot(a_s, line, "o-"); ax[1].set_xlabel("walk from solution 1 (0) to solution 2 (1)"); ax[1].set_ylabel("cost")
    ax[1].set_title("They really are different valleys:\nthe straight path between them goes over a hill"); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q2b_many_minima.png"), dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
def q1c_lr_limit():
    lam = np.array([2.0, 5.0])                         # curvatures of C = (w1-1)^2 + 2.5 (w2+0.5)^2  (Hessian diag(2, 5))
    wstar = np.array([1.0, -0.5])
    fig, ax = plt.subplots(figsize=(8, 4))
    for eta, col in [(0.1, "#4C72B0"), (0.3, "#55A868"), (0.39, "#DD8452"), (0.41, "#C44E52")]:
        w = np.array([-2.6, 2.4]); err = []
        for _ in range(60):
            w = w - eta * lam * (w - wstar); err.append(np.linalg.norm(w - wstar))
        ax.semilogy(err, color=col, label=f"η = {eta}  ({'converges' if eta < 0.4 else 'DIVERGES'})")
    ax.set_xlabel("step"); ax.set_ylabel("distance to the minimum (log)")
    ax.set_title("Learning-rate limit: steepest curvature λmax = 5  →  must have η < 2/λmax = 0.4")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q2c_lr_limit.png"), dpi=130); plt.close(fig)
    print("Q1c learning-rate limit: eta = 0.39 converges, eta = 0.41 diverges (limit 2/5 = 0.4)")


# ---------------------------------------------------------------------------
def q1d_overfitting(X, Y, Xt, Yt):
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(0, 1, 15)); y = np.sin(2 * np.pi * x) + rng.normal(0, 0.2, 15)
    xs = np.linspace(0, 1, 300)
    xv = rng.uniform(0, 1, 200); yv = np.sin(2 * np.pi * xv) + rng.normal(0, 0.2, 200)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for a, deg, title in zip(ax, [1, 3, 9], ["UNDERFITTING: too simple", "GOOD FIT", "OVERFITTING: memorises the noise"]):
        c = np.polyfit(x, y, deg)
        tr = np.mean((np.polyval(c, x) - y) ** 2); te = np.mean((np.polyval(c, xv) - yv) ** 2)
        a.plot(xs, np.sin(2 * np.pi * xs), "g--", label="true pattern"); a.plot(x, y, "ko", label="15 training points")
        a.plot(xs, np.clip(np.polyval(c, xs), -2, 2), "r", label=f"degree-{deg} fit")
        a.set_title(f"{title}\ntrain error {tr:.3f} · new-data error {te:.3f}", fontsize=10); a.set_ylim(-2, 2)
        a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q2d_polynomial.png"), dpi=130); plt.close(fig)

    n = 1000; Xs, Ys = X[:n], Y[:n]
    print("Q1d overfitting: big network (784-512-512-10) on only 1,000 MNIST images, 150 epochs")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for name, wd, p, col in [("no regularisation", 0.0, 0.0, "#C44E52"), ("weight decay (L2)", 1.0, 0.0, "#4C72B0"),
                             ("dropout 50%", 0.0, 0.5, "#55A868")]:
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Dropout(p), nn.Linear(512, 512), nn.ReLU(), nn.Dropout(p),
                            nn.Linear(512, 10)).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
        trl, tel, tea = [], [], []
        for ep in range(150):
            net.train()
            perm = torch.randperm(n, device=DEV)
            for k in range(0, n, 64):
                i = perm[k:k + 64]; l = F.cross_entropy(net(Xs[i]), Ys[i]); opt.zero_grad(); l.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                trl.append(F.cross_entropy(net(Xs), Ys).item()); tel.append(F.cross_entropy(net(Xt), Yt).item())
                tea.append(acc(net, Xt, Yt))
        best = int(np.argmin(tel))
        print(f"    {name:18s}: train cost {trl[-1]:.4f}  test cost min {min(tel):.3f} at epoch {best + 1} → {tel[-1]:.3f} at end;"
              f"  test accuracy best {max(tea):.1f}% end {tea[-1]:.1f}%")
        ax[0].plot(trl, color=col, ls="--", alpha=0.7); ax[0].plot(tel, color=col, label=name)
        ax[1].plot(tea, color=col, label=name)
        if wd == 0 and p == 0:
            ax[0].axvline(best, color="gray", ls=":"); ax[0].text(best + 2, 1.0, "early-stopping point", fontsize=8)
    ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("cost (dashed = training, solid = test)")
    ax[0].set_title("Training cost keeps falling; TEST cost turns back up\n= overfitting")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("test accuracy (%)"); ax[1].set_title("Regularisation keeps the test score up")
    for a in ax:
        a.legend(fontsize=8); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q2d_overfitting.png"), dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
def q2_feedback_alignment(X, Y, Xt, Yt):
    """Backprop sends errors back through W^T (the SAME weights as the forward pass). A brain can't easily do that.
    Feedback alignment (Lillicrap et al. 2016) sends them back through FIXED RANDOM matrices B instead."""
    Xn, Xtn = X.T.cpu().numpy().astype(np.float64), Xt.T.cpu().numpy().astype(np.float64)
    Yn = np.eye(10)[Y.cpu().numpy()].T; yt = Yt.cpu().numpy()
    sig = lambda z: 1 / (1 + np.exp(-z))
    sizes = [784, 64, 64, 10]
    results = {}
    fig, ax = plt.subplots(figsize=(8, 4))
    for mode, col in [("backprop (uses Wᵀ)", "#4C72B0"), ("feedback alignment (random B)", "#55A868"),
                      ("only the last layer learns", "#C44E52")]:
        rng = np.random.default_rng(0)
        W = [rng.normal(0, 1, (n, m)) / np.sqrt(m) for m, n in zip(sizes[:-1], sizes[1:])]
        b = [np.zeros((n, 1)) for n in sizes[1:]]
        B = [rng.normal(0, 1, w.shape) / np.sqrt(w.shape[1]) for w in W]
        curve = []
        for ep in range(8):
            order = rng.permutation(Xn.shape[1])
            for k in range(0, len(order), 32):
                i = order[k:k + 32]; a = [Xn[:, i]]; zs = []
                for Wl, bl in zip(W, b):
                    zs.append(Wl @ a[-1] + bl); a.append(sig(zs[-1]))
                d = 2 * (a[-1] - Yn[:, i]) * a[-1] * (1 - a[-1])
                for l in range(len(W) - 1, -1, -1):
                    gW, gb = d @ a[l].T / len(i), d.mean(1, keepdims=True)
                    if l > 0:
                        back = W[l] if mode.startswith("backprop") else B[l]
                        d = (back.T @ d) * a[l] * (1 - a[l])
                    if mode.startswith("only") and l < len(W) - 1:
                        continue
                    W[l] -= 1.0 * gW; b[l] -= 1.0 * gb
            h = Xtn
            for Wl, bl in zip(W, b):
                h = sig(Wl @ h + bl)
            curve.append(100 * np.mean(h.argmax(0) == yt))
        results[mode] = curve[-1]
        ax.plot(range(1, 9), curve, "o-", color=col, label=f"{mode}: {curve[-1]:.1f}%")
        print(f"Q2 {mode:32s}: test accuracy after 8 epochs {curve[-1]:.2f}%")
    ax.set_xlabel("epoch"); ax.set_ylabel("test accuracy (%)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_title("Learning still works when errors are sent back through RANDOM wiring\n"
                 "(a more brain-plausible variant of backprop)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "q2e_feedback_alignment.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    X, Y, Xt, Yt = load()
    q1a_saddle()
    q1b_many_minima(X, Y, Xt, Yt)
    q1c_lr_limit()
    q1d_overfitting(X, Y, Xt, Yt)
    q2_feedback_alignment(X, Y, Xt, Yt)
