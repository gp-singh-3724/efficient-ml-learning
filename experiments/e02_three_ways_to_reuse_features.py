"""Experiment e02: three ways for a NEW model to use what a compressed network has learned.

Teacher: the e01 backbone, SmallCNN trained on Fashion-MNIST (clothing), pruned to 90% with retraining, 4-bit k-means
quantized. Its conv features (64 × 7 × 7, quantized to 4 bits) are "what it has learned".

New task: MNIST digits, which the teacher never saw, with only L labelled images (L = 100, 1,000, 60,000).

  scratch   a tiny CNN (~9k weights) trained from zero on the L labelled images                  [baseline]
  probe     frozen teacher → 4-bit features → linear classifier (e01's setup)                    [baseline]
  A  distil the tiny CNN learns to REPRODUCE the teacher's quantized features from raw images (on all 60,000 digit
            images, no labels needed) while learning the answer from the L labels. Deployed: tiny CNN only.
  B  extra  the tiny CNN learns its own features; they are CONCATENATED with the teacher's features. Deployed: both.
  C  tune   start from the teacher's conv layers and KEEP TRAINING them on the new task (pruning masks kept), then
            re-quantize. Deployed: the fine-tuned teacher convs + a linear head.

Every deployed model is k-means quantized to 4 bits before testing. Sizes count values + a bitmap for sparse layers.
Run from the repo root:  .venv/bin/python -u experiments/e02_three_ways_to_reuse_features.py     (~10 min)
"""
import copy
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "01-pruning", "code")); sys.path.insert(0, HERE)
from common import DATA_DIR, evaluate, get_baseline, get_device, get_loaders, prunable_layers, train  # noqa: E402
from e01_prune_quantize_features import apply_masks, global_magnitude_masks, quant_kmeans  # noqa: E402

DEV = get_device(); FIG = os.path.join(HERE, "figures")
TEACHER = os.path.join(os.path.dirname(HERE), "data", "e02_teacher.pt")
STEPS, LR = 1500, 1e-3


# ----------------------------------------------------------------------------- teacher
def build_teacher():
    tr, te = get_loaders(); base = get_baseline(DEV, tr)
    if os.path.exists(TEACHER):
        base.load_state_dict(torch.load(TEACHER, map_location=DEV)); return base
    print("building the teacher: prune 50 → 75 → 90% with 2 epochs of retraining each, then 4-bit k-means")
    for s in [0.5, 0.75, 0.9]:
        masks = global_magnitude_masks(base, s); apply_masks(base, masks)
        train(base, tr, DEV, epochs=2, lr=5e-4, masks=masks, log=False)
    with torch.no_grad():
        for _, m in prunable_layers(base):
            m.weight.copy_(quant_kmeans(m.weight, 4))
    print(f"   teacher on Fashion-MNIST: {evaluate(base, te, DEV):.2f}%")
    torch.save(base.state_dict(), TEACHER)
    return base


def teacher_convs(t, x):
    h = F.max_pool2d(F.relu(t.bn1(t.conv1(x))), 2)
    return F.max_pool2d(F.relu(t.bn2(t.conv2(h))), 2)          # (B, 64, 7, 7), ≥ 0


class QFeat:
    """4-bit unsigned quantization of the teacher's features, one range per channel (set from training images)."""
    def __init__(self, t, X):
        with torch.no_grad():
            self.mx = torch.cat([teacher_convs(t, X[i:i + 1000]) for i in range(0, 5000, 1000)]).amax((0, 2, 3)).clamp_min(1e-6)
        self.mx = self.mx.view(1, -1, 1, 1)

    def __call__(self, f):
        return torch.round((f / self.mx).clamp(0, 1) * 15) / 15          # in [0, 1], 16 levels


# ----------------------------------------------------------------------------- the new models
class Tiny(nn.Module):
    """The new model: conv(1→8) → conv(8→16) → its own 16×7×7 features. ~9k weights with a linear head."""
    def __init__(self, extra=0):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1); self.bn1 = nn.BatchNorm2d(8)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1); self.bn2 = nn.BatchNorm2d(16)
        self.head = nn.Linear(16 * 49 + extra, 10)

    def features(self, x):
        h = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        return F.max_pool2d(F.relu(self.bn2(self.conv2(h))), 2)          # (B, 16, 7, 7)

    def forward(self, x, extra=None):
        f = self.features(x).flatten(1)
        return self.head(f if extra is None else torch.cat([f, extra], 1))


class Tuned(nn.Module):
    """Variant C: the teacher's conv blocks (copied, still pruned) + a new linear head; everything keeps training."""
    def __init__(self, t):
        super().__init__()
        self.conv1, self.bn1, self.conv2, self.bn2 = (copy.deepcopy(t.conv1), copy.deepcopy(t.bn1),
                                                      copy.deepcopy(t.conv2), copy.deepcopy(t.bn2))
        self.head = nn.Linear(64 * 49, 10)

    def forward(self, x):
        return self.head(teacher_convs(self, x).flatten(1))


# ----------------------------------------------------------------------------- training
def run(method, t, qf, Xl, Yl, Xall, seed):
    torch.manual_seed(seed); g = torch.Generator(device="cpu").manual_seed(seed)
    tfeat = lambda x: qf(teacher_convs(t, x)).flatten(1)
    if method in ("scratch", "A"):
        model = Tiny().to(DEV)
    elif method == "B":
        model = Tiny(extra=64 * 49).to(DEV)
    elif method == "probe":
        model = nn.Linear(64 * 49, 10).to(DEV)
    else:
        model = Tuned(t).to(DEV)
        masks = {n: (m.weight != 0).float() for n, m in [("conv1", model.conv1), ("conv2", model.conv2)]}
    reg = nn.Conv2d(16, 64, 1).to(DEV) if method == "A" else None        # A: maps student features → teacher's (training only)
    params = list(model.parameters()) + (list(reg.parameters()) if reg else [])
    opt = torch.optim.Adam(params, lr=LR if method != "C" else 5e-4)
    t.eval()
    for step in range(STEPS):
        model.train()
        i = torch.randint(0, len(Yl), (64,), generator=g)
        x, y = Xl[i], Yl[i]
        if method == "probe":
            with torch.no_grad():
                f = tfeat(x)
            loss = F.cross_entropy(model(f), y)
        elif method == "B":
            with torch.no_grad():
                f = tfeat(x)
            loss = F.cross_entropy(model(x, f), y)
        else:
            loss = F.cross_entropy(model(x), y)
        if method == "A":                                                # the "learn to make the features" part: NO labels
            u = Xall[torch.randint(0, len(Xall), (256,), generator=g)]
            with torch.no_grad():
                target = qf(teacher_convs(t, u))
            loss = loss + 4.0 * F.mse_loss(reg(model.features(u)), target)
        opt.zero_grad(); loss.backward()
        if method == "C":
            model.conv1.weight.grad.mul_(masks["conv1"]); model.conv2.weight.grad.mul_(masks["conv2"])
        opt.step()
        if method == "C":
            with torch.no_grad():
                model.conv1.weight.mul_(masks["conv1"]); model.conv2.weight.mul_(masks["conv2"])
    return model


def quantize_deployed(model):
    """4-bit k-means on every conv/linear weight of the deployed model (zeros stay zero)."""
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)) and m.weight.numel() > 16:
                m.weight.copy_(quant_kmeans(m.weight, 4))
    return model


def kib(weights, bits=4):
    tot = 0
    for w in weights:
        n, nnz = w.numel(), int((w != 0).sum())
        tot += min(n * bits, nnz * bits + n) + 16 * 32
    return tot / 8 / 1024


def macs(c_a, c_b, head_in):
    return c_a * 9 * 784 + c_b * c_a * 9 * 196 + head_in * 10


@torch.no_grad()
def accuracy(method, model, t, qf, Xt, Yt):
    model.eval(); correct = 0
    for k in range(0, len(Yt), 2000):
        x = Xt[k:k + 2000]
        if method == "probe":
            out = model(qf(teacher_convs(t, x)).flatten(1))
        elif method == "B":
            out = model(x, qf(teacher_convs(t, x)).flatten(1))
        else:
            out = model(x)
        correct += (out.argmax(1) == Yt[k:k + 2000]).sum().item()
    return 100 * correct / len(Yt)


def main():
    t = build_teacher().eval()
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    load = lambda train: datasets.MNIST(DATA_DIR, train=train, download=True, transform=tf)
    tr, te = load(True), load(False)
    X = torch.stack([tr[i][0] for i in range(len(tr))]).to(DEV); Y = tr.targets.to(DEV)
    Xt = torch.stack([te[i][0] for i in range(len(te))]).to(DEV); Yt = te.targets.to(DEV)
    qf = QFeat(t, X)
    tw = [t.conv1.weight, t.conv2.weight]
    tiny_w = lambda m: [m.conv1.weight, m.conv2.weight, m.head.weight]
    sizes = {"scratch": kib(tiny_w(Tiny())), "A": kib(tiny_w(Tiny())), "probe": kib(tw + [torch.ones(10, 3136)]),
             "B": kib(tw + tiny_w(Tiny(extra=3136))), "C": kib(tw + [torch.ones(10, 3136)])}
    mac = {"scratch": macs(8, 16, 784), "A": macs(8, 16, 784), "probe": macs(32, 64, 3136),
           "B": macs(32, 64, 3136) + macs(8, 16, 3920) - 3136 * 10, "C": macs(32, 64, 3136)}
    names = {"scratch": "tiny CNN from scratch", "probe": "frozen teacher + linear", "A": "A: learns to MAKE the features",
             "B": "B: features as extra input", "C": "C: start from them, keep training"}
    print("deployed size (KiB, 4-bit) and MACs per image:")
    for k in names:
        print(f"   {names[k]:36s} {sizes[k]:6.1f} KiB   {mac[k] / 1e6:5.2f} M MACs   needs the teacher: {'yes' if k in ('probe', 'B') else 'no (C: it IS the tuned teacher)' if k == 'C' else 'no'}")
    results = {}
    for L in [100, 1000, 60000]:
        seeds = [0, 1, 2] if L < 60000 else [0]
        print(f"\nlabelled digit images L = {L:,}  ({len(seeds)} seed{'s' if len(seeds) > 1 else ''}; test accuracy after 4-bit quantization)")
        for method in names:
            accs = []
            for s in seeds:
                idx = torch.randperm(len(Y), generator=torch.Generator().manual_seed(100 + s))[:L].to(DEV)
                Xl, Yl = X[idx], Y[idx]
                m = quantize_deployed(run(method, t, qf, Xl, Yl, X, s))
                accs.append(accuracy(method, m, t, qf, Xt, Yt))
            results[(method, L)] = (np.mean(accs), np.std(accs))
            print(f"   {names[method]:36s} {np.mean(accs):6.2f}% ± {np.std(accs):.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
    cols = {"scratch": "#999999", "probe": "#4C72B0", "A": "#C44E52", "B": "#DD8452", "C": "#55A868"}
    Ls = [100, 1000, 60000]
    for k in names:
        mu = [results[(k, L)][0] for L in Ls]; sd = [results[(k, L)][1] for L in Ls]
        ax[0].errorbar(range(3), mu, yerr=sd, marker="o", capsize=4, color=cols[k], label=names[k], lw=2)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["100 labels", "1,000 labels", "60,000 labels"])
    ax[0].set_ylabel("MNIST test accuracy (%) after 4-bit quantization"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[0].set_title("Reusing a compressed clothing network's features on digits", fontsize=11)
    for k in names:
        ax[1].scatter(sizes[k], results[(k, 1000)][0], s=40 + mac[k] / 2e4, color=cols[k], label=names[k], edgecolor="k")
        ax[1].annotate(f"{mac[k] / 1e6:.2f}M MACs", (sizes[k], results[(k, 1000)][0]), textcoords="offset points", xytext=(8, -4), fontsize=8)
    ax[1].set_xscale("log"); ax[1].set_xlabel("deployed size (KiB, 4-bit, log)"); ax[1].set_ylabel("accuracy with 1,000 labels (%)")
    ax[1].grid(alpha=.3, which="both"); ax[1].set_title("What you deploy vs what you get (1,000 labels)\nbubble size = compute per image", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "e02_three_ways.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
