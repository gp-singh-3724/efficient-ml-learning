"""Experiment e06 (idea I4): five children learn a NEW concept from a compressed parent's feature space, each in
its own way. Does combining them beat the best single child, and does diversity make their weights harder to merge?

  1. PARENT: SmallCNN on Fashion-MNIST (clothing), train → prune + retrain loop 50 → 75 → 90 → 95% (2 epochs each),
     then 4-bit k-means quantization (e01's pipeline).
  2. FEATURE SPACE: the parent's conv features (64 × 7 × 7 = 3,136 numbers per image), quantized to 4 bits (e02).
     The parent stays frozen.
  3. CHILDREN: 5 small heads (3,136 → 256 → 10) learn KMNIST (Japanese characters), a concept the parent never saw,
     using only the parent's features. Four diversity levels, 5 children each:
        L0 same start     same initial weights, only the order of the training data differs
        L1 own start      different initial weights
        L2 own data       + each child sees its own fifth of the training images (disjoint)
        L3 own way        + each child looks at the images its own way: none / shifts / rotations / noise / erasing
  4. COMBINE the 5 children of each level:
        ensemble   average their predicted probabilities (keeps all 5 children: 5× memory and compute)
        weight avg average their weights into one head (1× cost)
        distil     one new head learns to copy the ensemble's soft answers on unlabelled images (1× cost)
     Controls: the best single child, and ONE child trained 5× as long on all the data (the same training compute).

I4 prediction (IDEAS.md): combining diverse learners beats any single one; but the more different they are, the
harder it is to merge their weights.
Run from the repo root:  .venv/bin/python -u experiments/e06_diverse_children.py      (~10 min)
"""
import copy
import itertools
import math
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
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "01-pruning", "code")); sys.path.insert(0, HERE)
from common import DATA_DIR, SmallCNN, evaluate, get_baseline, get_device, get_loaders, prunable_layers, train  # noqa: E402
from e01_prune_quantize_features import apply_masks, global_magnitude_masks, quant_kmeans  # noqa: E402

DEV = get_device(); FIG = os.path.join(HERE, "figures")
PARENT = os.path.join(DATA_DIR, "e06_parent.pt")
MEAN, STD = 0.2860, 0.3530                    # Fashion-MNIST normalisation: the parent's own input statistics
STEPS, BATCH, LR, HIDDEN, T = 3000, 128, 1e-3, 256, 2.0
LEVELS = ["L0 same start", "L1 own start", "L2 own data", "L3 own way"]
WAYS = ["none", "shift", "rotate", "noise", "erase"]


# ----------------------------------------------------------------------------- 1. the parent
def build_parent():
    tr, te = get_loaders()
    if os.path.exists(PARENT):
        p = SmallCNN().to(DEV); p.load_state_dict(torch.load(PARENT, map_location=DEV))
        print(f"Parent (cached): {evaluate(p, te, DEV):.2f}% on Fashion-MNIST"); return p
    torch.manual_seed(0)
    p = copy.deepcopy(get_baseline(DEV, tr))
    print(f"Parent · dense: {evaluate(p, te, DEV):.2f}%")
    for s in [0.5, 0.75, 0.9, 0.95]:
        masks = global_magnitude_masks(p, s); apply_masks(p, masks)
        cut = evaluate(p, te, DEV)
        train(p, tr, DEV, epochs=2, lr=5e-4, masks=masks, log=False)
        print(f"   {100 * s:3.0f}% pruned: {cut:6.2f}% right after cutting → {evaluate(p, te, DEV):.2f}% after retraining")
    with torch.no_grad():
        for _, m in prunable_layers(p):
            m.weight.copy_(quant_kmeans(m.weight, 4))
    nz = sum(int((m.weight != 0).sum()) for _, m in prunable_layers(p))
    print(f"   + 4-bit k-means: {evaluate(p, te, DEV):.2f}% · {nz:,} nonzero weights · ≈{nz / 2 / 1024:.1f} KiB of 4-bit values")
    torch.save(p.state_dict(), PARENT)
    return p


def parent_convs(p, x):
    h = F.max_pool2d(F.relu(p.bn1(p.conv1(x))), 2)
    return F.max_pool2d(F.relu(p.bn2(p.conv2(h))), 2)            # (B, 64, 7, 7), ≥ 0


# ----------------------------------------------------------------------------- 2. the 4-bit feature space
class FeatureSpace:
    """The parent's conv features, quantized to 16 levels per channel. Stored as uint8 codes 0..15."""
    def __init__(self, p, Xcal):
        self.p = p.eval()
        with torch.no_grad():
            self.mx = torch.cat([parent_convs(p, Xcal[i:i + 1000]) for i in range(0, 5000, 1000)]).amax((0, 2, 3))
        self.mx = self.mx.clamp_min(1e-6).view(1, -1, 1, 1)

    @torch.no_grad()
    def codes(self, x):
        return torch.round((parent_convs(self.p, x) / self.mx).clamp(0, 1) * 15).to(torch.uint8).flatten(1)

    def all_codes(self, X):
        return torch.cat([self.codes(X[i:i + 2500]) for i in range(0, len(X), 2500)])


def f(codes):
    return codes.float() / 15


# ----------------------------------------------------------------------------- 3. the children
def head(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64 * 49, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 10)).to(DEV)


def augment(x, way, g):
    """A child's own way of looking at the images (applied before the frozen parent)."""
    B = len(x)
    if way == "shift" or way == "rotate":
        ang = (torch.rand(B, generator=g) * 2 - 1) * (math.radians(20) if way == "rotate" else 0)
        sh = (torch.rand(B, 2, generator=g) * 2 - 1) * (3 / 14 if way == "shift" else 0)     # ±3 px
        th = torch.zeros(B, 2, 3)
        th[:, 0, 0], th[:, 0, 1], th[:, 1, 0], th[:, 1, 1] = ang.cos(), -ang.sin(), ang.sin(), ang.cos()
        th[:, :, 2] = sh
        grid = F.affine_grid(th.to(DEV), x.shape, align_corners=False)
        bg = -MEAN / STD                                                   # pad with "black", not zero
        return F.grid_sample(x - bg, grid, align_corners=False) + bg
    if way == "noise":
        return x + 0.5 * torch.randn(x.shape, generator=g).to(DEV)
    if way == "erase":
        x = x.clone(); r, c = torch.randint(0, 19, (2, B), generator=g)
        for i in range(B):
            x[i, :, r[i]:r[i] + 10, c[i]:c[i] + 10] = -MEAN / STD
        return x
    return x


def train_child(fs, D, idx, init_seed, order_seed, way="none", steps=STEPS):
    """One child: a head trained on the parent's 4-bit features of the images in idx."""
    h = head(init_seed); opt = torch.optim.Adam(h.parameters(), lr=LR)
    g = torch.Generator().manual_seed(order_seed)
    for _ in range(steps):
        b = idx[torch.randint(0, len(idx), (BATCH,), generator=g)]
        feats = f(D["Ctr"][b]) if way == "none" else f(fs.codes(augment(D["Xtr"][b], way, g)))
        loss = F.cross_entropy(h(feats), D["Ytr"][b])
        opt.zero_grad(); loss.backward(); opt.step()
    return h.eval()


@torch.no_grad()
def probs(h, C):
    return torch.cat([F.softmax(h(f(C[i:i + 2500])), 1) for i in range(0, len(C), 2500)])


def acc_from(p, Y):
    return 100 * (p.argmax(1) == Y).float().mean().item()


# ----------------------------------------------------------------------------- 4. combining
def weight_average(children):
    avg = copy.deepcopy(children[0])
    with torch.no_grad():
        for name, prm in avg.named_parameters():
            prm.copy_(torch.stack([dict(c.named_parameters())[name] for c in children]).mean(0))
    return avg


def distil(children, D, seed=100):
    """A new head copies the ensemble's soft answers (temperature T) on the training images, WITHOUT labels."""
    h = head(seed); opt = torch.optim.Adam(h.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed); n = len(D["Ytr"])
    for _ in range(STEPS):
        b = torch.randint(0, n, (BATCH,), generator=g).to(DEV); x = f(D["Ctr"][b])
        with torch.no_grad():
            target = torch.stack([F.softmax(c(x) / T, 1) for c in children]).mean(0)
        loss = F.kl_div(F.log_softmax(h(x) / T, 1), target, reduction="batchmean") * T * T
        opt.zero_grad(); loss.backward(); opt.step()
    return h.eval()


def disagreement(ps):
    return 100 * np.mean([(a.argmax(1) != b.argmax(1)).float().mean().item() for a, b in itertools.combinations(ps, 2)])


# ----------------------------------------------------------------------------- main
def main():
    torch.manual_seed(0)
    parent = build_parent()

    tr, te = datasets.KMNIST(DATA_DIR, train=True, download=True), datasets.KMNIST(DATA_DIR, train=False, download=True)
    norm = lambda d: ((d.data.float() / 255 - MEAN) / STD).unsqueeze(1).to(DEV)
    X, Y = norm(tr), tr.targets.to(DEV)
    D = {"Xtr": X[:55000], "Ytr": Y[:55000], "Xte": norm(te), "Yte": te.targets.to(DEV)}
    fs = FeatureSpace(parent, D["Xtr"])
    D["Ctr"], D["Cte"] = fs.all_codes(D["Xtr"]), fs.all_codes(D["Xte"])
    print(f"\nFeature space: 3,136 features × 4 bits = {3136 / 2:,.0f} bytes per image "
          f"(the image itself: 784 bytes). Children learn KMNIST, which the parent never saw.")

    allidx = torch.arange(55000, device=DEV)
    shards = torch.randperm(55000, generator=torch.Generator().manual_seed(0)).to(DEV).chunk(5)

    print(f"\nControl · one child trained 5× as long ({5 * STEPS} steps) on all the data")
    long = train_child(fs, D, allidx, init_seed=0, order_seed=0, steps=5 * STEPS)
    long_acc = acc_from(probs(long, D["Cte"]), D["Yte"]); print(f"   {long_acc:.2f}%")

    res = {}
    for L, name in enumerate(LEVELS):
        kids = []
        for k in range(5):
            idx = shards[k] if L >= 2 else allidx
            kids.append(train_child(fs, D, idx, init_seed=0 if L == 0 else k + 1, order_seed=k + 1,
                                    way=WAYS[k] if L == 3 else "none"))
        ps = [probs(c, D["Cte"]) for c in kids]
        singles = [acc_from(p, D["Yte"]) for p in ps]
        r = {"singles": singles, "best": max(singles), "disagree": disagreement(ps),
             "ensemble": acc_from(torch.stack(ps).mean(0), D["Yte"]),
             "wavg": acc_from(probs(weight_average(kids), D["Cte"]), D["Yte"]),
             "distil": acc_from(probs(distil(kids, D), D["Cte"]), D["Yte"])}
        res[name] = r
        print(f"\n{name}: children " + " ".join(f"{a:.2f}" for a in singles) +
              f"  (they disagree on {r['disagree']:.1f}% of test images)"
              + (f"  ways: {', '.join(WAYS)}" if L == 3 else ""))
        print(f"   best child {r['best']:.2f}% · ensemble {r['ensemble']:.2f}% · weight avg {r['wavg']:.2f}% · "
              f"distilled {r['distil']:.2f}%")

    # ---------------- figure
    C1, C2, C3, C4 = "#4C72B0", "#DD8452", "#55A868", "#C44E52"
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    x = np.arange(len(LEVELS)); w = 0.2
    for j, (key, lab, col) in enumerate([("best", "best single child", C1), ("ensemble", "ensemble (5× cost)", C3),
                                          ("wavg", "weight average (1×)", C4), ("distil", "distilled (1×)", C2)]):
        vals = [res[n][key] for n in LEVELS]
        a.bar(x + (j - 1.5) * w, vals, w, label=lab, color=col)
        for xi, v in zip(x + (j - 1.5) * w, vals):
            a.text(xi, v + 0.4, f"{v:.1f}", ha="center", fontsize=7.5)
    a.axhline(long_acc, color="k", ls="--", lw=1, label=f"one child, 5× training ({long_acc:.1f}%)")
    lo = min(min(res[n][k] for k in ["best", "ensemble", "wavg", "distil"]) for n in LEVELS)
    a.set_ylim(max(0, lo - 8), 100); a.set_xticks(x); a.set_xticklabels(LEVELS)
    a.set_ylabel("KMNIST test accuracy (%)"); a.set_title("Five children on the parent's 4-bit features: combining them")
    a.legend(fontsize=8, loc="lower left")
    b.plot(x, [res[n]["disagree"] for n in LEVELS], "o-", color=C1, label="children disagree (% of images)")
    b.plot(x, [res[n]["best"] - res[n]["wavg"] for n in LEVELS], "s-", color=C4, label="weight-average loss vs best child (points)")
    b.plot(x, [res[n]["ensemble"] - res[n]["best"] for n in LEVELS], "^-", color=C3, label="ensemble gain vs best child (points)")
    b.axhline(0, color="grey", lw=0.8); b.set_xticks(x); b.set_xticklabels([n.split()[0] for n in LEVELS])
    b.set_xlabel("diversity →"); b.set_title("More diverse: what changes"); b.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "e06_diverse_children.png"), dpi=130); plt.close(fig)
    print(f"\nFigure: experiments/figures/e06_diverse_children.png")


if __name__ == "__main__":
    main()
