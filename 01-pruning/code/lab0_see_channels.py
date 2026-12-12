"""Lab 0: LOOK inside the trained model: real kernels, real channels (feature maps).

  figures/lab0_conv1_kernels_and_maps.png   the 32 learned 3x3 kernels of conv1 and the 32 channels they produce
  figures/lab0_strong_vs_weak_channels.png  conv2 channels with the largest vs smallest filter norm:
                                            the "weak" ones are the channels pruning removes first

Run:  ../../.venv/bin/python lab0_see_channels.py     (from 01-pruning/code)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from common import FIG_DIR, get_baseline, get_device, get_loaders

CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


@torch.no_grad()
def main():
    device = get_device()
    train_loader, test_loader = get_loaders()
    model = get_baseline(device, train_loader).eval()
    x, y = test_loader.dataset[0]                       # an ankle boot
    x = x.unsqueeze(0).to(device)

    a1 = F.relu(model.bn1(model.conv1(x)))              # [1, 32, 28, 28]  -> 32 channels
    a2 = F.relu(model.bn2(model.conv2(F.max_pool2d(a1, 2))))   # [1, 64, 14, 14] -> 64 channels
    k1 = model.conv1.weight.cpu()                       # [32, 1, 3, 3]: 32 filters, each ONE 3x3 kernel (C_in = 1)

    # ---- conv1: kernels and the channels they produce ----------------------
    fig = plt.figure(figsize=(16, 7.5))
    ax = fig.add_axes([0.01, 0.30, 0.12, 0.4])
    ax.imshow(x[0, 0].cpu(), cmap="gray"); ax.axis("off")
    ax.set_title(f"input image\n1 channel (grayscale)\n28×28  [{CLASSES[y]}]", fontsize=9)
    for i in range(32):
        r, c = divmod(i, 8)
        axk = fig.add_axes([0.16 + c * 0.035, 0.70 - r * 0.17, 0.03, 0.07])
        axk.imshow(k1[i, 0], cmap="bwr", vmin=-k1.abs().max(), vmax=k1.abs().max()); axk.axis("off")
        axk.set_title(f"k{i}", fontsize=6)
        axm = fig.add_axes([0.47 + c * 0.065, 0.66 - r * 0.17, 0.06, 0.12])
        axm.imshow(a1[0, i].cpu(), cmap="viridis"); axm.axis("off")
        axm.set_title(f"channel {i}", fontsize=6)
    fig.text(0.29, 0.86, "conv1 = 32 filters; with 1 input channel each filter is ONE 3×3 kernel\n"
             "(red = positive weight, blue = negative): edge / blob detectors", ha="center", fontsize=9)
    fig.text(0.73, 0.86, "conv1 OUTPUT = 32 channels (feature maps, 28×28)\n"
             "channel i = image slid over by kernel i → BN → ReLU", ha="center", fontsize=9)
    fig.text(0.5, 0.04, "conv2 then takes these 32 channels as its input: each of its 64 filters has 32 kernels "
             "(one per input channel), weight shape [64, 32, 3, 3]", ha="center", fontsize=9,
             bbox=dict(fc="#F5F5F5", ec="#BBBBBB"))
    fig.savefig(os.path.join(FIG_DIR, "lab0_conv1_kernels_and_maps.png"), dpi=130); plt.close(fig)

    # ---- conv2: strongest vs weakest channels ------------------------------
    norms = model.conv2.weight.detach().flatten(1).norm(dim=1).cpu()
    order = norms.argsort(descending=True)
    strong, weak = order[:8], order[-8:]
    fig, axes = plt.subplots(2, 8, figsize=(14, 4.2))
    vmax = a2.max().item()
    for row, (idx, name) in enumerate([(strong, "LARGEST filter norm"), (weak, "SMALLEST filter norm")]):
        for j, c in enumerate(idx.tolist()):
            ax = axes[row, j]
            ax.imshow(a2[0, c].cpu(), cmap="viridis", vmin=0, vmax=vmax); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"ch {c}\n‖W‖={norms[c]:.2f}, mean act={a2[0, c].mean():.2f}", fontsize=7)
        axes[row, 0].set_ylabel(name, fontsize=9)
    fig.suptitle("conv2 output channels for the same image, on ONE colour scale.  Weak-norm channels tend to be "
                 "dimmer: the first candidates for channel pruning.\n(Only a tendency: norm is a proxy, "
                 "which is why we measure accuracy after pruning.)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "lab0_strong_vs_weak_channels.png"), dpi=130); plt.close(fig)

    print("conv1.weight", tuple(model.conv1.weight.shape), "-> 32 filters x 1 kernel x 3x3")
    print("conv2.weight", tuple(model.conv2.weight.shape), "-> 64 filters x 32 kernels x 3x3 =",
          model.conv2.weight.numel(), "weights")
    print("activations: conv1 out", tuple(a1.shape), " conv2 out", tuple(a2.shape))
    print(f"mean activation, 8 strongest conv2 channels: {a2[0, strong].mean():.3f}; 8 weakest: {a2[0, weak].mean():.3f}")


if __name__ == "__main__":
    main()
