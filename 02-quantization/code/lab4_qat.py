"""Lab 4: post-training quantization (PTQ) vs quantization-aware training (QAT) at low bit-widths.
Weights per-channel symmetric at 4 / 3 / 2 bits, activations 8-bit (calibrated). QAT = 2 epochs of training with
fake quantization in the forward pass and the straight-through estimator in the backward pass.
Run:  ../../.venv/bin/python lab4_qat.py      (~5 min)
"""
import copy
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from qcommon import FIG, ActQuant, evaluate, fake_quant_ste, fold_bn, get_baseline, get_device, get_loaders, qparams

dev = get_device(); tr, te = get_loaders(); torch.manual_seed(0)
m0 = fold_bn(get_baseline(dev, tr))
A = ActQuant(m0, 8, "minmax").calibrate(tr, dev, 512).q                     # fixed 8-bit activation ranges


def qw(w, bits):
    flat = w.flatten(1); s, z, lo, hi = qparams(flat.min(1).values, flat.max(1).values, bits, True)
    shape = (-1,) + (1,) * (w.dim() - 1)
    return fake_quant_ste(w, s.detach().view(shape), z.view(shape), lo, hi)


def qforward(m, x, bits):
    a = lambda t, n: fake_quant_ste(t, *A[n])
    x = F.max_pool2d(F.relu(F.conv2d(a(x, "conv1"), qw(m.conv1.weight, bits), m.conv1.bias, padding=1)), 2)
    x = F.max_pool2d(F.relu(F.conv2d(a(x, "conv2"), qw(m.conv2.weight, bits), m.conv2.bias, padding=1)), 2)
    x = F.relu(F.linear(a(x.flatten(1), "fc1"), qw(m.fc1.weight, bits), m.fc1.bias))
    return F.linear(a(x, "fc2"), qw(m.fc2.weight, bits), m.fc2.bias)


@torch.no_grad()
def acc(m, bits):
    m.eval(); c = n = 0
    for x, y in te:
        x, y = x.to(dev), y.to(dev); c += (qforward(m, x, bits).argmax(1) == y).sum().item(); n += len(y)
    return 100 * c / n


# Control: QAT trains 2 more epochs. Is the gain from quantization-awareness, or just from more training?
torch.manual_seed(0); mf = copy.deepcopy(m0); opt = torch.optim.Adam(mf.parameters(), lr=1e-4)
for ep in range(2):
    mf.train()
    for x, y in tr:
        x, y = x.to(dev), y.to(dev); loss = F.cross_entropy(mf(x), y); opt.zero_grad(); loss.backward(); opt.step()
print(f"control: float model after the same 2 extra epochs: {evaluate(mf, te, dev):.2f}% (before: {evaluate(m0, te, dev):.2f}%)")
ctrl = {b: acc(mf, b) for b in [8, 4, 3, 2]}
print("control: that float model, THEN quantized (PTQ): " + "   ".join(f"W{b}A8 {v:.2f}%" for b, v in ctrl.items()))

R = {}
print("weights per-channel at b bits, activations 8-bit:")
for bits in [8, 4, 3, 2]:
    ptq = acc(m0, bits); m = copy.deepcopy(m0); opt = torch.optim.Adam(m.parameters(), lr=1e-4); curve = [ptq]
    if bits < 8:
        for ep in range(2):
            m.train()
            for x, y in tr:
                x, y = x.to(dev), y.to(dev); loss = F.cross_entropy(qforward(m, x, bits), y)
                opt.zero_grad(); loss.backward(); opt.step()
            curve.append(acc(m, bits))
    R[bits] = (ptq, curve[-1], curve)
    print(f"   W{bits}A8: PTQ {ptq:6.2f}%   →   QAT {curve[-1]:6.2f}%   (after each epoch: {', '.join(f'{c:.2f}' for c in curve[1:])})")

fig, ax = plt.subplots(figsize=(8, 4.3)); bb = [8, 4, 3, 2]; x = range(len(bb))
ax.bar([i - 0.2 for i in x], [R[b][0] for b in bb], 0.4, color="#C44E52", label="PTQ: quantize the trained model")
ax.bar([i + 0.2 for i in x], [R[b][1] for b in bb], 0.4, color="#55A868", label="QAT: + 2 epochs training with quantization")
ax.scatter(list(x), [ctrl[b] for b in bb], marker="_", s=900, color="k", zorder=3, label="control: 2 float epochs, then PTQ")
for i, b in enumerate(bb):
    ax.text(i - 0.2, R[b][0] + 1, f"{R[b][0]:.1f}", ha="center", fontsize=8); ax.text(i + 0.2, R[b][1] + 1, f"{R[b][1]:.1f}", ha="center", fontsize=8)
ax.set_xticks(list(x)); ax.set_xticklabels([f"W{b}A8" for b in bb]); ax.set_ylim(0, 100); ax.set_ylabel("test accuracy (%)")
ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=.3, axis="y"); ax.set_title("PTQ vs QAT: retraining with quantization rescues low bit-widths", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "lab4_ptq_vs_qat.png"), dpi=130); plt.close(fig)
