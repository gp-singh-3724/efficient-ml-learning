"""Lab 1: unstructured (fine-grained) magnitude pruning, written from scratch.

What you will see:
  1. weight histogram before / after pruning            -> figures/lab1_histogram.png
  2. per-layer sensitivity analysis                      -> figures/lab1_sensitivity.png
  3. accuracy vs sparsity: one-shot, one-shot + fine-tune,
     iterative (gradual) pruning                         -> figures/lab1_accuracy_vs_sparsity.png
  4. the catch: a 90%-sparse model is NOT faster on a CPU
  5. the same thing with PyTorch's built-in torch.nn.utils.prune

Run:  ../../.venv/bin/python lab1_unstructured.py      (from 01-pruning/code)
"""
import copy
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.utils.prune as tprune

from common import (FIG_DIR, count_params, evaluate, get_baseline, get_device, get_loaders,
                    latency_ms, prunable_layers, train)


# ---------------------------------------------------------------------------
# The core of magnitude pruning: build 0/1 masks from |W|.
# ---------------------------------------------------------------------------
def magnitude_masks(model, sparsity, scope="global", skip=()):
    """Return {layer_name: mask} that zeroes the `sparsity` fraction of smallest-|w| weights.

    scope="global":    one threshold tau for the whole network (layers end up with different sparsities)
    scope="layerwise": every layer is pruned to exactly `sparsity`
    M_ij = 1[ |W_ij| > tau ],  tau = the k-th smallest |w|, k = sparsity * N
    """
    layers = [(n, m) for n, m in prunable_layers(model) if n not in skip]
    masks = {}
    if scope == "global":
        all_w = torch.cat([m.weight.detach().abs().flatten() for _, m in layers])
        k = int(sparsity * all_w.numel())
        tau = all_w.kthvalue(k).values if k > 0 else torch.tensor(-1.0)
        for n, m in layers:
            masks[n] = (m.weight.detach().abs() > tau).float()
    else:
        for n, m in layers:
            w = m.weight.detach().abs().flatten()
            k = int(sparsity * w.numel())
            tau = w.kthvalue(k).values if k > 0 else torch.tensor(-1.0)
            masks[n] = (m.weight.detach().abs() > tau).float()
    return masks


def apply_masks(model, masks):
    layers = dict(prunable_layers(model))
    with torch.no_grad():
        for n, m in masks.items():
            layers[n].weight.mul_(m)


def sparsity_report(model):
    print(f"  {'layer':8s} {'weights':>9s} {'non-zero':>9s} {'sparsity':>9s}")
    for n, m in prunable_layers(model):
        tot, nz = m.weight.numel(), int((m.weight != 0).sum())
        print(f"  {n:8s} {tot:9d} {nz:9d} {100 * (1 - nz / tot):8.1f}%")


def main():
    torch.manual_seed(0)
    device = get_device()
    train_loader, test_loader = get_loaders()
    base = get_baseline(device, train_loader)
    base_acc = evaluate(base, test_loader, device)
    print(f"\nDense baseline: {count_params(base):,} weights, test accuracy {base_acc:.2f}%")

    # ---- 1. histogram ------------------------------------------------------
    m = copy.deepcopy(base)
    w_before = torch.cat([l.weight.detach().flatten().cpu() for _, l in prunable_layers(m)])
    apply_masks(m, magnitude_masks(m, 0.7))
    w_after = torch.cat([l.weight.detach().flatten().cpu() for _, l in prunable_layers(m)])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    ax[0].hist(w_before.numpy(), bins=200, color="#4C72B0")
    ax[0].set_title("Before pruning: most weights sit near 0")
    ax[1].hist(w_after[w_after != 0].numpy(), bins=200, color="#DD8452")
    ax[1].set_title("After 70% magnitude pruning (non-zeros only)")
    for a in ax:
        a.set_xlabel("weight value"); a.set_xlim(-0.15, 0.15)
    ax[0].set_ylabel("count")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "lab1_histogram.png"), dpi=130); plt.close(fig)

    print("\nGlobal threshold at 70% sparsity -> layers get DIFFERENT sparsities:")
    sparsity_report(m)
    print(f"  accuracy with no fine-tuning: {evaluate(m, test_loader, device):.2f}%")

    # ---- 2. sensitivity analysis ------------------------------------------
    print("\nSensitivity analysis (prune ONE layer at a time, no fine-tuning):")
    levels = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, _ in prunable_layers(base):
        accs = []
        for s in levels:
            m = copy.deepcopy(base)
            layer = dict(prunable_layers(m))[name]
            w = layer.weight.detach().abs().flatten()
            k = int(s * w.numel())
            if k > 0:
                tau = w.kthvalue(k).values
                with torch.no_grad():
                    layer.weight.mul_((layer.weight.abs() > tau).float())
            accs.append(evaluate(m, test_loader, device))
        print(f"  {name:6s}: " + "  ".join(f"{int(s * 100)}%->{a:.1f}" for s, a in zip(levels, accs)))
        ax.plot([100 * s for s in levels], accs, marker="o", label=name)
    ax.set_xlabel("sparsity of this one layer (%)"); ax.set_ylabel("test accuracy (%)")
    ax.set_title("Layer sensitivity: which layers can be pruned hard?")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "lab1_sensitivity.png"), dpi=130); plt.close(fig)

    # ---- 3. accuracy vs sparsity -------------------------------------------
    targets = [0.5, 0.7, 0.8, 0.9, 0.95, 0.98]
    oneshot, oneshot_ft, iterative = [], [], []
    print("\nOne-shot pruning, then 1 epoch of masked fine-tuning:")
    for s in targets:
        m = copy.deepcopy(base)
        masks = magnitude_masks(m, s)
        apply_masks(m, masks)
        oneshot.append(evaluate(m, test_loader, device))
        train(m, train_loader, device, epochs=1, lr=5e-4, masks=masks, log=False)
        oneshot_ft.append(evaluate(m, test_loader, device))
        print(f"  {int(s * 100)}% sparse: no FT {oneshot[-1]:.2f}%  ->  with FT {oneshot_ft[-1]:.2f}%")

    print("\nIterative pruning (prune a bit, fine-tune, repeat):")
    m = copy.deepcopy(base)
    for s in targets:
        masks = magnitude_masks(m, s)       # already-zero weights stay below tau, so the mask only grows
        apply_masks(m, masks)
        train(m, train_loader, device, epochs=1, lr=5e-4, masks=masks, log=False)
        iterative.append(evaluate(m, test_loader, device))
        print(f"  {int(s * 100)}% sparse: {iterative[-1]:.2f}%")

    fig, ax = plt.subplots(figsize=(7, 4))
    x = [100 * s for s in targets]
    ax.axhline(base_acc, color="gray", ls="--", label=f"dense baseline ({base_acc:.1f}%)")
    ax.plot(x, oneshot, "o-", label="one-shot, no fine-tune")
    ax.plot(x, oneshot_ft, "s-", label="one-shot + fine-tune")
    ax.plot(x, iterative, "^-", label="iterative prune + fine-tune")
    ax.set_xlabel("global sparsity (%)"); ax.set_ylabel("test accuracy (%)")
    ax.set_title("Fine-tuning is what makes pruning work")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "lab1_accuracy_vs_sparsity.png"), dpi=130); plt.close(fig)

    # ---- 4. the catch: no speed-up -----------------------------------------
    sparse90 = copy.deepcopy(base)
    apply_masks(sparse90, magnitude_masks(sparse90, 0.9))
    print("\nLatency on CPU, dense vs 90% sparse:")
    d = copy.deepcopy(base)
    print(f"  dense:      batch 1 {latency_ms(d):.3f} ms, batch 64 {latency_ms(d, 64, 100):.2f} ms,"
          f" non-zero weights {count_params(base, True):,}")
    print(f"  90% sparse: batch 1 {latency_ms(sparse90):.3f} ms, batch 64 {latency_ms(sparse90, 64, 100):.2f} ms,"
          f" non-zero weights {count_params(sparse90, True):,}")
    print("  -> same speed: the zeros are still stored and still multiplied (dense kernels).")

    # ---- 5. the built-in way -----------------------------------------------
    m = copy.deepcopy(base)
    params = [(l, "weight") for _, l in prunable_layers(m)]
    tprune.global_unstructured(params, pruning_method=tprune.L1Unstructured, amount=0.9)
    print("\ntorch.nn.utils.prune.global_unstructured(amount=0.9):")
    print(f"  conv1 now has attributes weight_orig + weight_mask: {hasattr(m.conv1, 'weight_mask')}")
    print(f"  non-zero weights {count_params(m, True):,} (same as ours), accuracy {evaluate(m, test_loader, device):.2f}%")
    for l, _ in params:
        tprune.remove(l, "weight")          # bake the mask in, drop weight_orig / weight_mask
    print(f"  after prune.remove: has weight_mask? {hasattr(m.conv1, 'weight_mask')}")


if __name__ == "__main__":
    main()
