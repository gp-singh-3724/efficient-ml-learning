"""Experiment e05: a two-branch network that swaps its activation functions halfway (my design).

    conventional:  input → 7 layers in a single chain → output

    my two-branch network:
                    ┌─ branch A: L1 sigmoid, L2 sigmoid │ flip │ L3 ReLU,    L4 ReLU,    L5 ReLU    ─┐
        input (784) ┤                                                                               ├─ converge → L6 → output (L7)
                    └─ branch B: L1 ReLU,    L2 ReLU    │ flip │ L3 sigmoid, L4 sigmoid, L5 sigmoid ─┘

    converge = concatenate the two branches (A next to B) or add them (A + B).

Compared at the SAME depth (7 layers) and about the same number of weights:
    plain ReLU, plain sigmoid, two-branch WITHOUT the flip (A all sigmoid, B all ReLU), two-branch WITH the flip.

Besides clean accuracy, each trained network is DAMAGED (the "single point of failure" question, idea I9):
    noise  : add noise to the first hidden layer's outputs (std = 1× that layer's own spread)
    delete : skip hidden layer 3 (pass its input straight through), in every branch

Dataset: MNIST digits. 3 seeds × 5 epochs, Adam. Run from the repo root:
    .venv/bin/python -u experiments/e05_two_branch_flip.py        (~5–10 min)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "01-pruning", "code"))
from common import DATA_DIR, get_device  # noqa: E402

DEV = get_device(); FIG = os.path.join(HERE, "figures")
H = 64                                                     # width of each branch
ACT = {"sig": torch.sigmoid, "relu": F.relu}


def load():
    tr, te = datasets.MNIST(DATA_DIR, train=True, download=True), datasets.MNIST(DATA_DIR, train=False, download=True)
    f = lambda d: (d.data.float().reshape(-1, 784) / 255).to(DEV)
    return f(tr), tr.targets.to(DEV), f(te), te.targets.to(DEV)


class Chain(nn.Module):
    """5 hidden layers of width w with the given activations (used for plain nets and for each branch)."""
    def __init__(self, w, acts, nin=784):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(nin if i == 0 else w, w) for i in range(5)])
        self.acts = acts

    def forward(self, x, noise=0.0, skip=None):
        for i, (lin, a) in enumerate(zip(self.layers, self.acts)):
            if skip == i:
                continue                                    # damage: this layer is deleted, its input passes through
            x = ACT[a](lin(x))
            if i == 0 and noise > 0:
                x = x + noise * x.std() * torch.randn_like(x)   # damage: noise on the first hidden layer
        return x


class Plain(nn.Module):
    def __init__(self, w, act):
        super().__init__()
        self.body = Chain(w, [act] * 5); self.l6 = nn.Linear(w, w); self.out = nn.Linear(w, 10); self.act = act

    def forward(self, x, only=None, **dmg):            # one chain: "branch A only" damage = damage to the whole chain
        return self.out(ACT[self.act](self.l6(self.body(x, **dmg))))


class TwoBranch(nn.Module):
    def __init__(self, flip=True, merge="concat"):
        super().__init__()
        a = ["sig", "sig", "relu", "relu", "relu"] if flip else ["sig"] * 5
        b = ["relu", "relu", "sig", "sig", "sig"] if flip else ["relu"] * 5
        self.A, self.B, self.merge = Chain(H, a), Chain(H, b), merge
        self.l6 = nn.Linear(2 * H if merge == "concat" else H, H); self.out = nn.Linear(H, 10)

    def forward(self, x, only=None, **dmg):
        a = self.A(x, **dmg) if only in (None, "A") else self.A(x)
        b = self.B(x, **dmg) if only in (None, "B") else self.B(x)
        m = torch.cat([a, b], 1) if self.merge == "concat" else a + b
        return self.out(F.relu(self.l6(m)))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def matched_width():
    target = n_params(TwoBranch())
    return min(range(40, 200), key=lambda w: abs(n_params(Plain(w, "relu")) - target))


def train(m, X, Y, epochs=5, seed=0):
    g = torch.Generator().manual_seed(seed); opt = torch.optim.Adam(m.parameters(), lr=1e-3); m.train(); curve = []
    for _ in range(epochs):
        perm = torch.randperm(len(Y), generator=g).to(DEV); tot = 0.0
        for k in range(0, len(Y), 128):
            i = perm[k:k + 128]; loss = F.cross_entropy(m(X[i]), Y[i]); opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(i)
        curve.append(tot / len(Y))
    return curve


@torch.no_grad()
def acc(m, X, Y, **dmg):
    m.eval(); torch.manual_seed(123)
    return 100 * (m(X, **dmg).argmax(1) == Y).float().mean().item()


def main():
    X, Y, Xt, Yt = load()
    w = matched_width()
    makers = {"plain ReLU": lambda: Plain(w, "relu"), "plain sigmoid": lambda: Plain(w, "sig"),
              "two-branch, no flip (concat)": lambda: TwoBranch(False, "concat"),
              "two-branch + flip (concat)": lambda: TwoBranch(True, "concat"),
              "two-branch + flip (add)": lambda: TwoBranch(True, "add")}
    print(f"plain networks: width {w}; two-branch: {H} per branch. 7 layers each.")
    for k, mk in makers.items():
        print(f"   {k:30s} {n_params(mk()):,} parameters")
    tests = {"clean": {}, "noise on layer 1": {"noise": 1.0}, "layer 3 deleted": {"skip": 2},
             "noise, branch A only": {"noise": 1.0, "only": "A"}, "layer 3 deleted, A only": {"skip": 2, "only": "A"},
             "noise, branch B only": {"noise": 1.0, "only": "B"}, "layer 3 deleted, B only": {"skip": 2, "only": "B"}}
    R, curves = {}, {}
    print("(damage to BOTH branches unless 'A only' / 'B only'; for plain networks those = the whole chain)")
    print(f"\n{'':32s}" + "".join(f"{t:>25s}" for t in tests))
    for k, mk in makers.items():
        res = {t: [] for t in tests}
        for seed in range(3):
            torch.manual_seed(seed); m = mk().to(DEV)
            c = train(m, X, Y, seed=seed)
            if seed == 0:
                curves[k] = c
            for t, d in tests.items():
                res[t].append(acc(m, Xt, Yt, **d))
        R[k] = {t: (np.mean(v), np.std(v)) for t, v in res.items()}
        print(f"   {k:30s}" + "".join(f"{R[k][t][0]:18.2f} ± {R[k][t][1]:4.2f}" for t in tests))

    fig, ax = plt.subplots(1, 2, figsize=(22, 4.8), gridspec_kw={"width_ratios": [2.8, 1]})
    cols = ["#4C72B0", "#8172B2", "#DD8452", "#C44E52", "#55A868"]; x = np.arange(len(tests)); bw = 0.16
    for j, (k, c) in enumerate(zip(makers, cols)):
        ax[0].bar(x + (j - 2) * bw, [R[k][t][0] for t in tests], bw, yerr=[R[k][t][1] for t in tests], color=c, label=k, capsize=3)
    ax[0].set_xticks(x); ax[0].set_xticklabels([t.replace(", ", ",\n") for t in tests]); ax[0].set_ylabel("MNIST test accuracy (%)")
    ax[0].set_ylim(0, 112); ax[0].legend(fontsize=8, loc="upper center", ncol=5); ax[0].grid(alpha=.3, axis="y")
    ax[0].set_title("Clean accuracy and after damage (3 seeds); 'A only' / 'B only' = one branch damaged, the other intact\n(plain networks have one chain, so those damage the whole chain)", fontsize=10)
    for k, c in zip(makers, cols):
        ax[1].plot(range(1, 6), curves[k], "o-", color=c, label=k)
    ax[1].set_yscale("log"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("training loss (log)"); ax[1].grid(alpha=.3, which="both")
    ax[1].set_title("How fast each learns (seed 0)", fontsize=11); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "e05_two_branch_flip.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
