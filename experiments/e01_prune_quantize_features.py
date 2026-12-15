"""Experiment e01: two ideas I had after the pruning chapter.

  IDEA 1: train → prune + retrain (repeat until the target sparsity) → quantize.
          How small can the model get, and what does each step cost in accuracy?
          (This turns out to be the "Deep Compression" pipeline, Han et al. 2016.)

  IDEA 2: take the compressed network, write its hidden-layer outputs (the extracted features) as a matrix,
          quantize that matrix, and train a NEW model on the quantized features.
          Same task (Fashion-MNIST) and a different task (handwritten digits, MNIST).

Model: the pruning chapter's SmallCNN on Fashion-MNIST (dense baseline 91.19%, cached in data/baseline.pt).
Run from the repo root:  .venv/bin/python experiments/e01_prune_quantize_features.py      (~25 min on an M-series Mac; the k-means retraining is the slow part)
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
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "01-pruning", "code"))
from common import DATA_DIR, evaluate, get_baseline, get_device, get_loaders, prunable_layers, train  # noqa: E402

FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
DEV = get_device()
C1, C2, C3, C4 = "#4C72B0", "#DD8452", "#55A868", "#C44E52"


# ----------------------------------------------------------------------------- pruning
def global_magnitude_masks(model, sparsity):
    """Keep the largest-|w| weights over ALL layers together; zero the rest."""
    ws = [m.weight.detach().abs().flatten() for _, m in prunable_layers(model)]
    k = int(sparsity * sum(w.numel() for w in ws))
    thr = torch.cat(ws).kthvalue(k).values if k > 0 else torch.tensor(-1.0, device=DEV)
    return {n: (m.weight.detach().abs() > thr).float() for n, m in prunable_layers(model)}


def apply_masks(model, masks):
    with torch.no_grad():
        for n, m in prunable_layers(model):
            m.weight.mul_(masks[n])


def sparsity_of(model):
    tot = sum(m.weight.numel() for _, m in prunable_layers(model))
    return 1 - sum(int((m.weight != 0).sum()) for _, m in prunable_layers(model)) / tot


# ----------------------------------------------------------------------------- quantization
def quant_uniform(w, bits):
    """Symmetric uniform quantization, one scale per output channel. Zero stays exactly zero (pruned weights survive).
    bits = 2 gives the ternary values {-s, 0, +s}."""
    if bits >= 32:
        return w
    qmax = 2 ** (bits - 1) - 1
    scale = w.abs().flatten(1).max(1).values.clamp_min(1e-12) / qmax
    shape = (-1,) + (1,) * (w.dim() - 1)
    return torch.round(w / scale.view(shape)).clamp(-qmax, qmax) * scale.view(shape)


def quant_kmeans(w, bits, iters=25):
    """Weight sharing (Deep Compression): cluster the NONZERO weights of the layer into 2^bits values (k-means, linear
    init). Each weight then stores only a bits-wide index into a tiny table of shared values. Zeros stay zero."""
    if bits >= 32:
        return w
    nz = w != 0; v = w[nz]
    cent = torch.linspace(v.min().item(), v.max().item(), 2 ** bits, device=w.device)
    for _ in range(iters):
        idx = (v[:, None] - cent[None]).abs().argmin(1)
        for c in range(len(cent)):
            sel = idx == c
            if sel.any():
                cent[c] = v[sel].mean()
    out = torch.zeros_like(w); out[nz] = cent[(v[:, None] - cent[None]).abs().argmin(1)]
    return out


def quantize_model(model, bits, method):
    q = copy.deepcopy(model)
    with torch.no_grad():
        for _, m in prunable_layers(q):
            m.weight.copy_((quant_uniform if method == "uniform" else quant_kmeans)(m.weight, bits))
    return q


def qat_finetune(model, masks, bits, method, loader, epochs=1, lr=2e-4):
    """Quantization-aware fine-tuning with the straight-through estimator: the forward pass uses the QUANTIZED
    weights, the gradient is applied to hidden full-precision weights (as if rounding had slope 1)."""
    q = (quant_uniform if method == "uniform" else quant_kmeans)
    opt = torch.optim.Adam(model.parameters(), lr=lr); layers = prunable_layers(model)
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(DEV), y.to(DEV)
            full = [m.weight.detach().clone() for _, m in layers]
            with torch.no_grad():
                for _, m in layers:
                    m.weight.copy_(q(m.weight, bits))
            loss = F.cross_entropy(model(x), y); opt.zero_grad(); loss.backward()
            with torch.no_grad():
                for (n, m), wf in zip(layers, full):
                    m.weight.copy_(wf); m.weight.grad.mul_(masks[n])
            opt.step(); apply_masks(model, masks)
    return quantize_model(model, bits, method)


# ----------------------------------------------------------------------------- storage
def storage_bytes(model, bits, method):
    """Honest size of the weights. Dense: n × bits. Sparse: nonzeros × bits + a 1-bit-per-weight bitmap saying where
    they are (cheaper than CSR indices below ~90% sparsity). Plus per-channel scales or k-means tables (fp32)."""
    total = 0.0
    for _, m in prunable_layers(model):
        n, nnz = m.weight.numel(), int((m.weight != 0).sum())
        b = 32 if bits >= 32 else bits
        dense = n * b
        sparse = nnz * b + n                               # values + bitmap
        extra = 0 if bits >= 32 else (m.weight.shape[0] * 32 if method == "uniform" else (2 ** bits) * 32)
        total += min(dense, sparse) + extra
    return total / 8


# ----------------------------------------------------------------------------- idea 2: features
def mnist_loaders():
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])   # same input scaling
    tr = datasets.MNIST(DATA_DIR, train=True, download=True, transform=tf)
    te = datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)
    return DataLoader(tr, batch_size=1024), DataLoader(te, batch_size=1024)


@torch.no_grad()
def extract(model, loader):
    """The hidden layers as matrices: one row per image.
       conv features: output of the conv blocks, 64 channels × 7 × 7 = 3,136 numbers per image
       fc1 features:  the 128 ReLU outputs of the first fully connected layer"""
    model.eval(); fc, fl, ys = [], [], []
    for x, y in loader:
        x = x.to(DEV)
        h = F.max_pool2d(F.relu(model.bn1(model.conv1(x))), 2)
        h = F.max_pool2d(F.relu(model.bn2(model.conv2(h))), 2).flatten(1)
        fc.append(h.cpu()); fl.append(F.relu(model.fc1(h)).cpu()); ys.append(y)
    return torch.cat(fc), torch.cat(fl), torch.cat(ys)


def quant_features(F_train, F_test, bits):
    """Unsigned uniform quantization of each feature column (features are ≥ 0 after ReLU); the range comes from the
    training set only."""
    if bits >= 32:
        return F_train, F_test
    mx = F_train.max(0).values.clamp_min(1e-8); L = 2 ** bits - 1
    q = lambda Fm: torch.round((Fm / mx).clamp(0, 1) * L) / L * mx
    return q(F_train), q(F_test)


def train_new_model(Xtr, Ytr, Xte, Yte, hidden=0, epochs=15, seed=0):
    """The NEW model trained on the (quantized) features: a linear classifier, or a small MLP if hidden > 0."""
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = ((Xtr - mu) / sd).to(DEV), ((Xte - mu) / sd).to(DEV); Ytr, Yte = Ytr.to(DEV), Yte.to(DEV)
    d = Xtr.shape[1]
    net = (nn.Linear(d, 10) if hidden == 0 else nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 10))).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        perm = torch.randperm(len(Ytr), device=DEV)
        for k in range(0, len(Ytr), 256):
            i = perm[k:k + 256]; loss = F.cross_entropy(net(Xtr[i]), Ytr[i]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return 100 * (net(Xte).argmax(1) == Yte).float().mean().item()


# ----------------------------------------------------------------------------- main
def main():
    torch.manual_seed(0)
    train_loader, test_loader = get_loaders()
    base = get_baseline(DEV, train_loader)
    base_acc = evaluate(base, test_loader, DEV)
    n_w = sum(m.weight.numel() for _, m in prunable_layers(base))
    print(f"Dense baseline: {base_acc:.2f}%, {n_w:,} weights, {storage_bytes(base, 32, 'uniform') / 1024:.0f} KiB at fp32")

    # ---------------- IDEA 1, step 1: iterative pruning with retraining
    print("\nIDEA 1 · step 1: prune 50% → 75% → 90% → 95%, retraining 2 epochs after each step")
    model = copy.deepcopy(base); pruned = {0.0: (copy.deepcopy(base), None, base_acc)}
    for s in [0.5, 0.75, 0.9, 0.95]:
        masks = global_magnitude_masks(model, s); apply_masks(model, masks)
        before = evaluate(model, test_loader, DEV)
        train(model, train_loader, DEV, epochs=2, lr=5e-4, masks=masks, log=False)
        after = evaluate(model, test_loader, DEV)
        pruned[s] = (copy.deepcopy(model), {k: v.clone() for k, v in masks.items()}, after)
        print(f"   {100 * s:4.0f}% pruned: {before:6.2f}% right after cutting → {after:.2f}% after retraining")

    # ---------------- IDEA 1, step 2: quantize (post-training, no retraining)
    print("\nIDEA 1 · step 2: quantize the weights (no retraining). Accuracy % | size KiB | compression vs fp32 dense")
    full_bytes = storage_bytes(base, 32, "uniform"); grid = {}
    bits_list = [32, 8, 4, 3, 2]
    for method in ["uniform", "kmeans"]:
        for s, (m, _, _) in pruned.items():
            row = []
            for b in bits_list:
                qm = quantize_model(m, b, method); a = evaluate(qm, test_loader, DEV); sz = storage_bytes(qm, b, method)
                row.append((a, sz)); grid[(method, s, b)] = (a, sz)
            print(f"   {method:7s} {100 * s:3.0f}% pruned: " + "  ".join(f"{b:2d}b {a:5.2f}% {sz / 1024:6.1f}K ({full_bytes / sz:4.0f}×)" for b, (a, sz) in zip(bits_list, row)))

    # ---------------- IDEA 1, step 3: quantization-aware fine-tuning at the hardest settings
    print("\nIDEA 1 · step 3: retrain WITH quantization in the loop (1 epoch, straight-through estimator)")
    qat = {}
    for s in [0.9, 0.95]:
        for method in ["uniform", "kmeans"]:
            for b in [3, 2]:
                m0, masks, _ = pruned[s]
                qm = qat_finetune(copy.deepcopy(m0), masks, b, method, train_loader)
                a = evaluate(qm, test_loader, DEV); sz = storage_bytes(qm, b, method); qat[(method, s, b)] = (a, sz)
                print(f"   {100 * s:.0f}% pruned, {method:7s} {b} bits: {grid[(method, s, b)][0]:.2f}% → {a:.2f}% after QAT,"
                      f" {sz / 1024:.1f} KiB ({full_bytes / sz:.0f}× smaller)")
    print(f"   order check, QUANTIZE ONLY (dense, uniform 4 bits): {grid[('uniform', 0.0, 4)][0]:.2f}%, "
          f"{full_bytes / grid[('uniform', 0.0, 4)][1]:.1f}× smaller")

    # ---------------- IDEA 2: quantized features → a new model
    best = qat[("kmeans", 0.9, 3)]
    m_c = qat_finetune(copy.deepcopy(pruned[0.9][0]), pruned[0.9][1], 4, "kmeans", train_loader)   # 90% pruned + 4-bit
    acc_c = evaluate(m_c, test_loader, DEV)
    print(f"\nIDEA 2: backbone = 90% pruned + 4-bit k-means network ({acc_c:.2f}%). Extract the hidden layers as matrices")
    tr_plain = DataLoader(train_loader.dataset, batch_size=1024, shuffle=False)
    Fc_tr, Fl_tr, Y_tr = extract(m_c, tr_plain); Fc_te, Fl_te, Y_te = extract(m_c, test_loader)
    mtr, mte = mnist_loaders(); Mc_tr, Ml_tr, MY_tr = extract(m_c, mtr); Mc_te, Ml_te, MY_te = extract(m_c, mte)
    raw = lambda ld: torch.cat([x.flatten(1) for x, _ in ld])
    res = {}
    print(f"   matrices: conv features {tuple(Fc_tr.shape)}, fc1 features {tuple(Fl_tr.shape)} (rows = training images)")
    for task, (ctr, cte, ltr, lte, ytr, yte, rtr, rte) in {
            "same task (Fashion-MNIST)": (Fc_tr, Fc_te, Fl_tr, Fl_te, Y_tr, Y_te, raw(tr_plain), raw(test_loader)),
            "new task (MNIST digits)": (Mc_tr, Mc_te, Ml_tr, Ml_te, MY_tr, MY_te, raw(mtr), raw(mte))}.items():
        print(f"   {task}:")
        r0 = train_new_model(rtr, ytr, rte, yte); print(f"      linear model on RAW PIXELS (no network): {r0:.2f}%")
        res[(task, "raw")] = r0
        for name, (a, b) in [("fc1 (128)", (ltr, lte)), ("conv (3136)", (ctr, cte))]:
            for bits in [32, 8, 4, 2, 1]:
                qa, qb = quant_features(a, b, bits)
                lin = train_new_model(qa, ytr, qb, yte)
                res[(task, name, bits)] = lin
            mlp = train_new_model(*quant_features(a, b, 4)[:1], ytr, quant_features(a, b, 4)[1], yte, hidden=128)
            res[(task, name, "mlp4")] = mlp
            kb = lambda bits: a.shape[1] * bits / 8 / 1024
            print(f"      {name:11s} → linear model: " + "  ".join(f"{bt if bt < 32 else 'fp32'}{'b' if bt < 32 else ''} {res[(task, name, bt)]:.2f}%" for bt in [32, 8, 4, 2, 1])
                  + f"   | small MLP on 4-bit features: {mlp:.2f}%   | {a.shape[1] * 4 / 8:.0f} bytes/image at 4 bits")
    print(f"   bytes per image: raw pixels 784 (8-bit), fc1 at 4 bits {128 * 4 // 8}, conv at 4 bits {3136 * 4 // 8}")

    # ---------------- figures
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.6))
    for s, col in zip([0.0, 0.5, 0.75, 0.9, 0.95], [C1, C3, C2, C4, "#8172B2"]):
        for method, ls in [("uniform", "--"), ("kmeans", "-")]:
            xs = [full_bytes / grid[(method, s, b)][1] for b in bits_list]; ys = [grid[(method, s, b)][0] for b in bits_list]
            ax[0].plot(xs, ys, ls, marker="o", ms=4, color=col, label=f"{100 * s:.0f}% pruned, {method}" if method == "kmeans" or s == 0 else None)
    for (method, s, b), (a, sz) in qat.items():
        ax[0].plot(full_bytes / sz, a, "*", ms=13, color="k")
    ax[0].plot([], [], "k*", ms=10, label="after quantization-aware retraining")
    ax[0].set_xscale("log"); ax[0].set_ylim(60, 93); ax[0].axhline(base_acc, color="gray", ls=":")
    ax[0].set_xlabel("compression vs fp32 dense (×, log)"); ax[0].set_ylabel("test accuracy (%)"); ax[0].legend(fontsize=7, loc="lower left")
    ax[0].set_title("IDEA 1: prune → retrain → quantize\n(each line: 32 → 8 → 4 → 3 → 2 bits; dashed = uniform, solid = k-means)", fontsize=10)
    ax[0].grid(alpha=.3, which="both")
    for task, col in [("same task (Fashion-MNIST)", C1), ("new task (MNIST digits)", C4)]:
        for name, ls in [("fc1 (128)", "-"), ("conv (3136)", "--")]:
            bl = [32, 8, 4, 2, 1]
            ax[1].plot(range(5), [res[(task, name, b)] for b in bl], ls, marker="o", color=col, label=f"{task}: {name}")
        ax[1].axhline(res[(task, "raw")], color=col, ls=":", lw=1)
    ax[1].set_xticks(range(5)); ax[1].set_xticklabels(["fp32", "8 bit", "4 bit", "2 bit", "1 bit"]); ax[1].legend(fontsize=7)
    ax[1].set_ylabel("accuracy of the NEW linear model (%)"); ax[1].set_xlabel("feature precision"); ax[1].grid(alpha=.3)
    ax[1].set_title("IDEA 2: train a new model on the compressed network's\nquantized features (dotted = linear model on raw pixels)", fontsize=10)
    labels = ["raw pixels\n(8 bit)", "fc1 features\n4 bit", "fc1 features\n1 bit", "conv features\n4 bit"]
    sizes = [784, 64, 16, 1568]
    ax[2].bar(labels, sizes, color=[C1, C3, C3, C2])
    for i, v in enumerate(sizes):
        ax[2].text(i, v + 20, f"{v} B", ha="center")
    ax[2].set_ylabel("bytes per image"); ax[2].set_title("Size of what you store / send per image\n(early-layer features are BIGGER than the input)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "e01_prune_quantize_features.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
