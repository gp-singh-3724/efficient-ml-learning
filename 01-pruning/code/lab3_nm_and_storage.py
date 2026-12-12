"""Lab 3: N:M (2:4) semi-structured sparsity, and the real storage cost of sparse weights.

Part A - 2:4 sparsity: in every group of 4 consecutive weights (along the input dimension)
          keep the 2 largest |w|. Exactly 50% sparse, but in a pattern hardware can exploit
          (NVIDIA Ampere+ sparse tensor cores store 2 values + 2-bit indices per group).
Part B - storing a sparse matrix in CSR costs index bits too. When does it actually save memory?
                                                       -> figures/lab3_storage_breakeven.png

Run:  ../../.venv/bin/python lab3_nm_and_storage.py   (from 01-pruning/code)
"""
import copy
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import FIG_DIR, evaluate, get_baseline, get_device, get_loaders, prunable_layers, train


def nm_mask(weight, n=2, m=4):
    """Keep the n largest-|w| weights in every group of m along the input dimension."""
    w = weight.detach()
    shape = w.shape
    w2 = w.reshape(shape[0], -1)                       # (out, in*kh*kw)
    assert w2.shape[1] % m == 0, "input dim must be divisible by m"
    groups = w2.abs().reshape(shape[0], -1, m)         # (out, groups, m)
    idx = groups.topk(n, dim=-1).indices
    mask = torch.zeros_like(groups).scatter_(-1, idx, 1.0)
    return mask.reshape(shape)


def unstructured_mask(weight, sparsity):
    w = weight.detach().abs().flatten()
    tau = w.kthvalue(int(sparsity * w.numel())).values
    return (weight.detach().abs() > tau).float()


def main():
    torch.manual_seed(0)
    device = get_device()
    train_loader, test_loader = get_loaders()
    base = get_baseline(device, train_loader)
    print(f"Dense baseline: {evaluate(base, test_loader, device):.2f}%")

    # ---- Part A: 2:4 vs unstructured 50% on conv2 + fc1 + fc2 --------------
    targets = ["conv2", "fc1", "fc2"]       # conv1 has 1*3*3 = 9 inputs per filter: not divisible by 4
    print(f"\n{'pattern':22s} {'no FT':>8s} {'1 epoch FT':>11s}")
    for label, fn in [("unstructured 50%", lambda w: unstructured_mask(w, 0.5)),
                      ("2:4 semi-structured", lambda w: nm_mask(w, 2, 4))]:
        m = copy.deepcopy(base)
        layers = dict(prunable_layers(m))
        masks = {n: fn(layers[n].weight) for n in targets}
        with torch.no_grad():
            for n, mk in masks.items():
                layers[n].weight.mul_(mk)
        a0 = evaluate(m, test_loader, device)
        train(m, train_loader, device, epochs=1, lr=5e-4, masks=masks, log=False)
        print(f"{label:22s} {a0:7.2f}% {evaluate(m, test_loader, device):10.2f}%")
    w = base.fc1.weight[:2, :8].detach().cpu()
    print("\nfc1 weights, first 2 rows x 8 cols, and their 2:4 mask (each group of 4 keeps exactly 2):")
    print(w.numpy().round(3)); print(nm_mask(w).numpy().astype(int))

    # ---- Part B: CSR storage break-even -------------------------------------
    rows, cols = base.fc1.weight.shape
    N = rows * cols
    print(f"\nStorage of fc1 ({rows}x{cols} = {N:,} weights) in CSR format:")
    print("  CSR bits = nnz*(b_w + b_idx) + (rows+1)*b_ptr      dense bits = N*b_w")
    sparsities = [i / 100 for i in range(0, 100)]
    fig, ax = plt.subplots(figsize=(7, 4))
    for b_w, b_idx, label in [(32, 32, "fp32 weights, 32-bit index"),
                              (8, 16, "int8 weights, 16-bit index"),
                              (8, 4, "int8 weights, 4-bit relative index")]:
        b_ptr = 32
        ratio = [((1 - s) * N * (b_w + b_idx) + (rows + 1) * b_ptr) / (N * b_w) for s in sparsities]
        be = 1 - b_w / (b_w + b_idx)
        ax.plot([100 * s for s in sparsities], ratio, label=f"{label} (break-even {100 * be:.0f}%)")
        print(f"  {label:36s}: break-even sparsity ~ {100 * be:.0f}%;"
              f" at 90% sparsity size = {100 * ratio[90]:.0f}% of dense")
    ax.axhline(1.0, color="k", lw=1)
    ax.set_xlabel("sparsity (%)"); ax.set_ylabel("CSR size / dense size")
    ax.set_title("Sparse storage only pays off above the break-even sparsity")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_ylim(0, 2.2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "lab3_storage_breakeven.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
