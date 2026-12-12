"""Lab 4: Is pruning "hit and trial"? How well can we PREDICT the damage before removing anything?

We take the 64 output channels of conv2 and compare predictions against reality.

  Part A  remove ONE channel at a time: actual loss increase vs each predictor
          (L2 norm, |gamma|, 1st-order Taylor, 2nd-order Taylor with the exact Hessian)
                                                    -> figures/lab4_predicted_vs_actual.png
  Part B  remove MANY channels together: does damage add up? (interactions)
                                                    -> figures/lab4_interactions.png
  Part C  one LINEAR layer, judged by its own output: the damage is exactly a quadratic form,
          predictable with zero error (this is why OBS / SparseGPT work layer by layer)

"Removing" channel c = setting BN gamma_c = beta_c = 0, so the channel outputs exactly 0 after
BN + ReLU: identical to deleting it.

Run:  ../../.venv/bin/python lab4_predictability.py   (from 01-pruning/code)
"""
import copy
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from common import FIG_DIR, get_baseline, get_device, get_loaders


def spearman(a, b):
    """Rank correlation: 1 = predicts the ORDER of damage perfectly, 0 = no better than random."""
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    torch.manual_seed(0)
    device = get_device()
    train_loader, test_loader = get_loaders()
    base = get_baseline(device, train_loader).eval()

    # A fixed evaluation set (2,000 training images): every "loss" below is measured on it.
    xs, ys = [], []
    for x, y in train_loader:
        xs.append(x); ys.append(y)
        if sum(len(t) for t in xs) >= 2000:
            break
    X = torch.cat(xs)[:2000].to(device); Y = torch.cat(ys)[:2000].to(device)

    def loss_of(model):
        with torch.no_grad():
            return F.cross_entropy(model(X), Y).item()

    def acc_of(model):
        with torch.no_grad():
            return (model(X).argmax(1) == Y).float().mean().item() * 100

    def remove(model, chans):
        m = copy.deepcopy(model)
        with torch.no_grad():
            m.bn2.weight[chans] = 0.0
            m.bn2.bias[chans] = 0.0
        return m

    L0 = loss_of(base)
    C = base.bn2.weight.numel()
    print(f"Base loss {L0:.4f}, accuracy {acc_of(base):.2f}% on the 2,000-image evaluation set")

    # ---- exact gradient and Hessian w.r.t. the 128 BN2 parameters -----------
    # theta = [gamma_0..gamma_63, beta_0..beta_63]. Removing channel c = moving gamma_c and beta_c to 0.
    gamma0, beta0 = base.bn2.weight.detach().clone(), base.bn2.bias.detach().clone()
    theta0 = torch.cat([gamma0, beta0])

    with torch.no_grad():                               # everything before BN2 does not depend on theta
        pre_bn2 = base.conv2(F.max_pool2d(F.relu(base.bn1(base.conv1(X))), 2))

    def loss_theta(theta):
        g, b = theta[:C], theta[C:]
        h = F.batch_norm(pre_bn2, base.bn2.running_mean, base.bn2.running_var, g, b, training=False,
                         eps=base.bn2.eps)
        # return_indices=True makes max-pool twice differentiable (needed for the Hessian)
        h = torch.flatten(F.max_pool2d(F.relu(h), 2, return_indices=True)[0], 1)
        return F.cross_entropy(base.fc2(F.relu(base.fc1(h))), Y)

    theta = theta0.clone().requires_grad_(True)
    L = loss_theta(theta)
    grad = torch.autograd.grad(L, theta, create_graph=True)[0]
    H = torch.stack([torch.autograd.grad(grad[i], theta, retain_graph=True)[0] for i in range(2 * C)]).detach()
    grad = grad.detach()

    def delta_for(chans):
        d = torch.zeros(2 * C, device=device)
        for c in chans:
            d[c], d[C + c] = -gamma0[c], -beta0[c]
        return d

    # ---- Part A: one channel at a time --------------------------------------
    actual, first, second = [], [], []
    for c in range(C):
        actual.append(loss_of(remove(base, [c])) - L0)
        d = delta_for([c])
        first.append((grad @ d).item())
        second.append((grad @ d + 0.5 * d @ H @ d).item())
    actual, first, second = map(np.array, (actual, first, second))
    l2 = base.conv2.weight.detach().flatten(1).norm(dim=1).cpu().numpy()
    gam = gamma0.abs().cpu().numpy()

    print("\nPart A - remove ONE channel. How well does each score rank the real damage? (Spearman, 1 = perfect)")
    rows = [("L2 norm of filter", l2), ("|gamma| (BN scale)", gam),
            ("1st-order Taylor  g·δ", first), ("2nd-order Taylor  g·δ + ½δᵀHδ", second)]
    for name, s in rows:
        print(f"  {name:32s} rank corr = {spearman(s, actual):+.3f}")
    print(f"  2nd-order: mean |prediction error| = {np.abs(second - actual).mean():.5f}"
          f"  (actual ΔL range {actual.min():.4f} … {actual.max():.4f})")
    print(f"  channels whose removal LOWERS the loss: {(actual < 0).sum()} of {C}  "
          "(magnitude-style scores can never say that)")

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, (name, s) in zip(axes, rows):
        ax.scatter(s, actual, s=14, alpha=0.75)
        ax.set_title(f"{name}\nrank corr = {spearman(s, actual):+.2f}", fontsize=9)
        ax.set_xlabel("predicted importance / ΔL"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("ACTUAL loss increase ΔL")
    lim = [min(second.min(), actual.min()), max(second.max(), actual.max())]
    axes[3].plot(lim, lim, "k--", lw=1, label="perfect prediction"); axes[3].legend(fontsize=8)
    fig.suptitle("Remove one conv2 channel at a time (64 experiments): how well can we predict the damage?",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "lab4_predicted_vs_actual.png"), dpi=130); plt.close(fig)

    # ---- Part B: many channels together -----------------------------------
    order = np.argsort(actual)           # least harmful first (the best greedy choice)
    ks = [1, 2, 4, 8, 16, 24, 32, 40, 48, 56]
    joint, summed, quad, accs = [], [], [], []
    for k in ks:
        chans = order[:k].tolist()
        m = remove(base, chans)
        joint.append(loss_of(m) - L0); accs.append(acc_of(m))
        summed.append(actual[chans].sum())
        d = delta_for(chans)
        quad.append((grad @ d + 0.5 * d @ H @ d).item())    # includes cross terms H_ij between channels
    print("\nPart B - remove the k least-harmful channels TOGETHER:")
    print(f"  {'k':>3s} {'actual ΔL':>10s} {'sum of singles':>15s} {'2nd-order (with cross terms)':>29s} {'accuracy':>9s}")
    for k, j, s, q, a in zip(ks, joint, summed, quad, accs):
        print(f"  {k:3d} {j:10.4f} {s:15.4f} {q:29.4f} {a:8.2f}%")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, joint, "o-", lw=2, label="ACTUAL loss increase")
    ax.plot(ks, summed, "s--", label="sum of one-at-a-time damages (assumes no interaction)")
    ax.plot(ks, quad, "^--", label="2nd-order Taylor with cross terms")
    ax.set_xlabel("number of conv2 channels removed together (of 64)"); ax.set_ylabel("ΔL")
    ax.set_title("Damage is not additive: removed channels interact,\nand the Taylor model breaks for big removals")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_yscale("symlog", linthresh=0.01)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "lab4_interactions.png"), dpi=130); plt.close(fig)
    print(f"\n  subsets of 64 channels you could remove: 2^64 = {2 ** 64:.2e}  -> checking them all is impossible")

    # ---- Part C: a linear layer, judged layer-wise --------------------------
    # fc2: z = W h (+b). Zeroing a set of weights changes row i by δ_i, and the output error is EXACTLY
    #   ||ΔZ||^2 = Σ_i δ_iᵀ (H Hᵀ) δ_i     with H = the layer's inputs. No approximation at all.
    with torch.no_grad():
        h = F.relu(base.fc1(torch.flatten(F.max_pool2d(F.relu(base.bn2(base.conv2(
            F.max_pool2d(F.relu(base.bn1(base.conv1(X))), 2)))), 2), 1)))      # [2000, 128]
        W = base.fc2.weight.detach()                                          # [10, 128]
        G = h.T @ h                                                           # [128, 128] = H Hᵀ
        mask = (torch.rand_like(W) > 0.5).float()                             # prune a random 50%
        Dw = W * mask - W
        measured = ((h @ (W * mask).T) - (h @ W.T)).pow(2).sum().item()
        predicted = sum((Dw[i] @ G @ Dw[i]).item() for i in range(W.shape[0]))
    print("\nPart C - fc2 judged by its OWN output (layer-wise reconstruction error):")
    print(f"  predicted ||ΔZ||² = {predicted:.4f}   measured ||ΔZ||² = {measured:.4f}   "
          f"relative difference = {abs(predicted - measured) / measured:.1e}")
    print("  -> exact (up to float rounding): one layer's output error is a closed-form quadratic.")


if __name__ == "__main__":
    main()
