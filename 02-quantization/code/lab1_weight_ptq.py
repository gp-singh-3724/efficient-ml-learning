"""Lab 1: post-training quantization of the WEIGHTS: the error theory, then accuracy vs bits.
Run:  ../../.venv/bin/python lab1_weight_ptq.py      (~30 s)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from qcommon import FIG, evaluate, fold_bn, get_baseline, get_device, get_loaders, prunable_layers, quant_weight, quantize_weights, weight_bytes

dev = get_device(); tr, te = get_loaders()
base = get_baseline(dev, tr); m = fold_bn(base)
print(f"baseline {evaluate(base, te, dev):.2f}%   after folding BatchNorm into the convs {evaluate(m, te, dev):.2f}% (exact)")

# ---- 1. error theory on one layer -------------------------------------------------------------------------------------
w = m.conv2.weight.detach().cpu()
print("\n1. conv2 weights: signal-to-quantization-noise ratio  SQNR = 10·log10(Σw² / Σ(ŵ − w)²)")
bits = list(range(2, 9)); sq = {"per-tensor": [], "per-channel": []}
for b in bits:
    for k, pc in [("per-tensor", False), ("per-channel", True)]:
        e = quant_weight(w, b, per_channel=pc) - w
        sq[k].append(10 * np.log10((w ** 2).sum().item() / (e ** 2).sum().item()))
    print(f"   {b} bits: per-tensor {sq['per-tensor'][-1]:5.1f} dB   per-channel {sq['per-channel'][-1]:5.1f} dB")
slope = np.polyfit(bits[2:], sq["per-tensor"][2:], 1)[0]
print(f"   slope {slope:.2f} dB per extra bit (theory: 6.02 dB, because each bit halves the step s → error power ÷ 4)")
s = w.abs().max() / 127; e = quant_weight(w, 8, per_channel=False) - w
print(f"   8-bit per-tensor: error variance {e.var().item():.3e} vs s²/12 = {(s ** 2 / 12).item():.3e}")

# ---- 2. channel ranges ------------------------------------------------------------------------------------------------
r1 = m.conv1.weight.detach().abs().flatten(1).max(1).values.cpu(); r2 = m.conv2.weight.detach().abs().flatten(1).max(1).values.cpu()
r1b = base.conv1.weight.detach().abs().flatten(1).max(1).values.cpu()
print(f"\n2. largest |w| per output channel: conv1 ranges from {r1.min():.3f} to {r1.max():.3f} ({(r1.max() / r1.min()):.0f}× apart) "
      f"after folding BN (before folding: {(r1b.max() / r1b.min()):.0f}×)")

# ---- 3. accuracy ------------------------------------------------------------------------------------------------------
print("\n3. whole model, weights only (activations stay float). accuracy % | weight storage")
res = {}
for b in [8, 6, 5, 4, 3, 2]:
    row = {}
    for k, pc in [("per-tensor", False), ("per-channel", True)]:
        row[k] = evaluate(quantize_weights(m, b, per_channel=pc), te, dev)
    res[b] = row
    print(f"   {b} bits: per-tensor {row['per-tensor']:6.2f}%   per-channel {row['per-channel']:6.2f}%   "
          f"{weight_bytes(m, b) / 1024:6.1f} KiB (fp32: {weight_bytes(m, 32) / 1024:.0f} KiB)")

fig, ax = plt.subplots(1, 3, figsize=(17, 4.3))
ax[0].plot(bits, sq["per-tensor"], "o-", color="#4C72B0", label="per-tensor"); ax[0].plot(bits, sq["per-channel"], "s-", color="#55A868", label="per-channel")
ax[0].plot(bits, [sq["per-tensor"][2] + 6.02 * (b - bits[2]) for b in bits], "k--", lw=1, label="+6.02 dB per bit (theory)")
ax[0].set_xlabel("bits"); ax[0].set_ylabel("SQNR (dB)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3); ax[0].set_title("conv2 weights: each bit adds ~6 dB", fontsize=10)
ax[1].bar(range(32), np.sort(r1.numpy())[::-1], color="#C44E52"); ax[1].set_xlabel("conv1 output channel (sorted)"); ax[1].set_ylabel("max |w| in the channel")
ax[1].set_title(f"Channels have very different ranges ({(r1.max() / r1.min()):.0f}×):\none shared scale wastes levels on the small ones", fontsize=10); ax[1].grid(alpha=.3, axis="y")
bb = [8, 6, 5, 4, 3, 2]
ax[2].plot(bb, [res[b]["per-tensor"] for b in bb], "o-", color="#4C72B0", label="per-tensor"); ax[2].plot(bb, [res[b]["per-channel"] for b in bb], "s-", color="#55A868", label="per-channel")
ax[2].axhline(evaluate(m, te, dev), color="gray", ls=":", label="float"); ax[2].invert_xaxis(); ax[2].set_xlabel("bits per weight")
ax[2].set_ylabel("test accuracy (%)"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3); ax[2].set_title("Accuracy, weights quantized (no retraining)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "lab1_weight_ptq.png"), dpi=130); plt.close(fig)
