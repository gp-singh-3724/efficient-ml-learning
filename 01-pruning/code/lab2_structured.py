"""Lab 2: structured (channel) pruning that PHYSICALLY shrinks the model.

Unlike lab 1 (masks full of zeros), here we delete whole output channels and build a
smaller dense network. Removing channel c of conv_k forces three coupled edits:
    conv_k.weight[c, :, :, :]      (the filter that produces channel c)
    bn_k.{weight,bias,mean,var}[c] (its BatchNorm statistics)
    conv_{k+1}.weight[:, c, :, :]  (every next-layer filter's slice that reads channel c)
For the last conv, the "next layer" is fc1, which reads channel c as 7*7 = 49 columns.

What you will see:
  1. the importance scores of each channel             -> figures/lab2_channel_importance.png
  2. params / MACs / real CPU latency / accuracy at several prune ratios
                                                       -> figures/lab2_tradeoff.png
  3. does the importance criterion matter? (L2 vs BN-gamma vs random)

Run:  ../../.venv/bin/python lab2_structured.py      (from 01-pruning/code)
"""
import copy
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (FIG_DIR, SmallCNN, count_macs, count_params, evaluate, get_baseline,
                    get_device, get_loaders, latency_ms, train)


def channel_scores(conv, bn, criterion):
    """Importance of each output channel of `conv`."""
    if criterion == "l2":        # s_c = ||W[c,:,:,:]||_2
        return conv.weight.detach().flatten(1).norm(p=2, dim=1)
    if criterion == "bn_gamma":  # s_c = |gamma_c|  (Network Slimming)
        return bn.weight.detach().abs()
    if criterion == "random":
        return torch.rand(conv.out_channels, device=conv.weight.device)
    raise ValueError(criterion)


def keep_indices(scores, ratio):
    """Indices of the channels to KEEP (largest scores), in original order."""
    n_keep = max(1, int(round(len(scores) * (1 - ratio))))
    return scores.topk(n_keep).indices.sort().values


@torch.no_grad()
def prune_channels(model, ratio, criterion="l2"):
    """Return a NEW, smaller SmallCNN with `ratio` of the channels of conv1 and conv2 removed."""
    k1 = keep_indices(channel_scores(model.conv1, model.bn1, criterion), ratio)
    k2 = keep_indices(channel_scores(model.conv2, model.bn2, criterion), ratio)
    small = SmallCNN(c1=len(k1), c2=len(k2), hidden=model.fc1.out_features).to(model.conv1.weight.device)

    def copy_bn(dst, src, idx):
        dst.weight.copy_(src.weight[idx]); dst.bias.copy_(src.bias[idx])
        dst.running_mean.copy_(src.running_mean[idx]); dst.running_var.copy_(src.running_var[idx])

    # conv1: keep output channels k1
    small.conv1.weight.copy_(model.conv1.weight[k1]); small.conv1.bias.copy_(model.conv1.bias[k1])
    copy_bn(small.bn1, model.bn1, k1)
    # conv2: keep output channels k2 AND input channels k1 (the dependency!)
    small.conv2.weight.copy_(model.conv2.weight[k2][:, k1]); small.conv2.bias.copy_(model.conv2.bias[k2])
    copy_bn(small.bn2, model.bn2, k2)
    # fc1: input is flatten(c2, 7, 7) -> channel c occupies columns c*49 ... c*49+48
    cols = torch.cat([torch.arange(c * 49, (c + 1) * 49, device=k2.device) for c in k2])
    small.fc1.weight.copy_(model.fc1.weight[:, cols]); small.fc1.bias.copy_(model.fc1.bias)
    small.fc2.load_state_dict(model.fc2.state_dict())
    return small


def main():
    torch.manual_seed(0)
    device = get_device()
    train_loader, test_loader = get_loaders()
    base = get_baseline(device, train_loader)
    base_acc = evaluate(base, test_loader, device)

    # ---- 1. channel importance plot ---------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for a, (conv, bn, name) in zip(ax, [(base.conv1, base.bn1, "conv1"), (base.conv2, base.bn2, "conv2")]):
        s = channel_scores(conv, bn, "l2").cpu().sort(descending=True).values
        cut = int(round(len(s) * 0.5))
        a.bar(range(len(s)), s, color=["#4C72B0"] * cut + ["#C44E52"] * (len(s) - cut))
        a.set_title(f"{name}: L2 norm per output channel (red = pruned at 50%)")
        a.set_xlabel("channel (sorted)"); a.set_ylabel("||W_c||_2")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "lab2_channel_importance.png"), dpi=130); plt.close(fig)

    # ---- 2. trade-off table -----------------------------------------------
    rows = []
    base_cpu = copy.deepcopy(base)
    rows.append(dict(ratio=0.0, params=count_params(base), macs=count_macs(base),
                     lat=latency_ms(base_cpu), lat64=latency_ms(base_cpu, batch=64, runs=100),
                     acc0=base_acc, acc_ft=base_acc))
    for ratio in [0.25, 0.5, 0.75]:
        small = prune_channels(base, ratio, "l2")
        acc0 = evaluate(small, test_loader, device)
        train(small, train_loader, device, epochs=2, lr=5e-4, log=False)
        acc_ft = evaluate(small, test_loader, device)
        rows.append(dict(ratio=ratio, params=count_params(small), macs=count_macs(small),
                         lat=latency_ms(copy.deepcopy(small)),
                         lat64=latency_ms(copy.deepcopy(small), batch=64, runs=100), acc0=acc0, acc_ft=acc_ft))

    print(f"\n{'pruned':>7s} {'channels':>9s} {'weights':>9s} {'MACs':>11s} {'ms b=1':>7s} {'ms b=64':>8s} "
          f"{'acc (no FT)':>11s} {'acc (FT)':>9s}")
    for r in rows:
        c1, c2 = int(round(32 * (1 - r['ratio']))), int(round(64 * (1 - r['ratio'])))
        print(f"{int(100 * r['ratio']):6d}% {c1:4d}/{c2:<4d} {r['params']:9,d} {r['macs']:11,d} "
              f"{r['lat']:7.3f} {r['lat64']:8.2f} {r['acc0']:10.2f}% {r['acc_ft']:8.2f}%")
    print("  Batch 1: latency barely moves -- for a model this tiny, PyTorch's per-layer call overhead\n"
          "  dominates, not arithmetic. Batch 64: compute dominates and latency tracks MACs.\n"
          "  On an MCU (no framework overhead) latency tracks MACs even at batch 1.")
    print("  Note: removing 50% of channels removes ~75% of conv2 MACs, because conv2 loses\n"
          "  both input AND output channels: cost scales with (1-p_in)(1-p_out).")

    fig, ax1 = plt.subplots(figsize=(7, 4))
    x = [100 * r["ratio"] for r in rows]
    ax1.plot(x, [100 * r["macs"] / rows[0]["macs"] for r in rows], "o-", label="MACs (% of dense)")
    ax1.plot(x, [100 * r["lat"] / rows[0]["lat"] for r in rows], "s-", label="CPU latency, batch 1 (% of dense)")
    ax1.plot(x, [100 * r["lat64"] / rows[0]["lat64"] for r in rows], "v-", label="CPU latency, batch 64 (% of dense)")
    ax1.plot(x, [100 * r["params"] / rows[0]["params"] for r in rows], "^-", label="weights (% of dense)")
    ax1.set_xlabel("channels removed (%)"); ax1.set_ylabel("% of dense model")
    ax2 = ax1.twinx()
    ax2.plot(x, [r["acc_ft"] for r in rows], "k--", marker="D", label="accuracy after FT")
    ax2.set_ylabel("test accuracy (%)")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8); ax1.grid(alpha=0.3)
    ax1.set_title("Structured pruning: a genuinely smaller and faster model")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "lab2_tradeoff.png"), dpi=130); plt.close(fig)

    # ---- 3. does the criterion matter? ------------------------------------
    print("\nCriterion comparison at 50% channels removed:")
    for crit in ["l2", "bn_gamma", "random"]:
        torch.manual_seed(1)
        small = prune_channels(base, 0.5, crit)
        a0 = evaluate(small, test_loader, device)
        train(small, train_loader, device, epochs=1, lr=5e-4, log=False)
        print(f"  {crit:9s}: before FT {a0:6.2f}%   after 1 epoch FT {evaluate(small, test_loader, device):.2f}%")


if __name__ == "__main__":
    main()
