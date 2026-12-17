"""Lab 3: INTEGER-ONLY inference, from scratch in NumPy: no floating point at run time.

Model: an MLP 784 → 256 → 128 → 10 (ReLU) on Fashion-MNIST, inputs = raw pixels / 255 (so the input is ALREADY
uint8 with scale 1/255). After training in float, every layer runs as:
    acc   = W_q (int8) @ x_q (uint8)  + b_q (int32)        int32 accumulation
    y_q   = clamp((acc · M0 + round) >> shift, 0, 255)     requantize; the clamp at 0 is the ReLU
    where M = s_x · s_W / s_y is stored as an integer M0 (31 bits) and a shift: M ≈ M0 · 2^(−shift)
This is what CMSIS-NN / TFLite Micro do on a microcontroller, and what you will write in C (practice P08).
Run:  ../../.venv/bin/python lab3_integer_inference.py      (~30 s)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

from qcommon import DATA_DIR

torch.manual_seed(0)
tr, te = datasets.FashionMNIST(DATA_DIR, train=True, download=True), datasets.FashionMNIST(DATA_DIR, train=False, download=True)
X = tr.data.reshape(-1, 784).float() / 255; Y = tr.targets
Xt8 = te.data.reshape(-1, 784).numpy().astype(np.int64); yt = te.targets.numpy()        # test pixels as integers 0..255

net = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))
opt = torch.optim.Adam(net.parameters(), 1e-3)
for ep in range(4):
    perm = torch.randperm(60000)
    for k in range(0, 60000, 128):
        i = perm[k:k + 128]; loss = F.cross_entropy(net(X[i]), Y[i]); opt.zero_grad(); loss.backward(); opt.step()
lin = [l for l in net if isinstance(l, nn.Linear)]
Wf = [l.weight.detach().numpy().astype(np.float64) for l in lin]; Bf = [l.bias.detach().numpy().astype(np.float64) for l in lin]


def float_forward(x):
    for i, (W, b) in enumerate(zip(Wf, Bf)):
        x = x @ W.T + b
        if i < 2:
            x = np.maximum(x, 0)
    return x


acc_float = 100 * np.mean(float_forward(Xt8 / 255.0).argmax(1) == yt)

# ---- calibration: activation scales from 1,000 training images (outputs of ReLU are ≥ 0 → zero-point 0) ----------------
cal = X[:1000].numpy().astype(np.float64); s_act = [1 / 255]; h = cal
for i, (W, b) in enumerate(zip(Wf[:2], Bf[:2])):
    h = np.maximum(h @ W.T + b, 0); s_act.append(h.max() / 255)
s_w = [np.abs(W).max(1) / 127 for W in Wf]                                                     # per output channel
Wq = [np.round(W / s[:, None]).astype(np.int64) for W, s in zip(Wf, s_w)]
Bq = [np.round(b / (s_act[i] * s_w[i])).astype(np.int64) for i, b in enumerate(Bf)]           # int32 bias


def to_fixed(M):
    """M (0 < M < 1) → (M0, shift) with M ≈ M0 · 2^-shift, M0 in [2^30, 2^31): a 31-bit integer multiplier."""
    shift = np.floor(-np.log2(M)).astype(np.int64) + 31; M0 = np.round(M * 2.0 ** shift).astype(np.int64)
    return M0, shift


Mq = [to_fixed(s_act[i] * s_w[i] / s_act[i + 1]) for i in range(2)]
# Last layer: each class has its own weight scale s_w[2][c], so raw int32 logits are NOT comparable across classes.
# Bring them to one common scale (the largest) with the same integer multiply-and-shift before the argmax.
Mout = to_fixed(s_w[2] / s_w[2].max())


def int_forward(x8, rescale_last=True):
    """Integers only: int64 here stands in for the int32 accumulators and 64-bit products of a real MCU kernel."""
    x = x8
    for i in range(3):
        acc = x @ Wq[i].T + Bq[i]                                       # int32 accumulate
        if i == 2:
            if not rescale_last:
                return acc                                              # the bug I first wrote: mixed scales
            M0, sh = Mout
            return (acc * M0 + (1 << (sh - 1))) >> sh                   # logits on one common scale
        M0, sh = Mq[i]
        y = (acc * M0 + (1 << (sh - 1))) >> sh                          # fixed-point multiply with rounding
        x = np.clip(y, 0, 255)                                          # ReLU + saturate to uint8
    return x


def fake_quant_forward(x8):
    """The same quantization simulated in floating point (what PyTorch 'fake quant' computes)."""
    x = x8 * s_act[0]
    for i in range(3):
        z = x @ (Wq[i] * s_w[i][:, None]).T + Bq[i] * s_act[i] * s_w[i]
        if i == 2:
            return z
        x = np.clip(np.round(np.maximum(z, 0) / s_act[i + 1]), 0, 255) * s_act[i + 1]


li = int_forward(Xt8); lf = fake_quant_forward(Xt8); lbug = int_forward(Xt8, rescale_last=False)
acc_int = 100 * np.mean(li.argmax(1) == yt); acc_fq = 100 * np.mean(lf.argmax(1) == yt)
agree = 100 * np.mean(li.argmax(1) == lf.argmax(1))
print(f"float32 model:                {acc_float:.2f}%")
print(f"fake-quant (simulated int8):  {acc_fq:.2f}%")
print(f"integer-only (uint8/int8/int32, no floats): {acc_int:.2f}%   same prediction as fake-quant on {agree:.2f}% of images")
print(f"   (my first version took argmax of the raw int32 logits, ignoring the per-class scales: "
      f"{100 * np.mean(lbug.argmax(1) == yt):.2f}%, agreeing on only {100 * np.mean(lbug.argmax(1) == lf.argmax(1)):.2f}%)")
x1i = np.clip((Xt8 @ Wq[0].T + Bq[0]) * Mq[0][0] + (1 << (Mq[0][1] - 1)) >> Mq[0][1], 0, 255)
x1f = np.clip(np.round(np.maximum((Xt8 @ Wq[0].T + Bq[0]) * s_act[0] * s_w[0], 0) / s_act[1]), 0, 255)
print(f"layer-1 outputs, integer vs float requantization: {100 * np.mean(x1i == x1f):.4f}% identical, "
      f"max difference {np.abs(x1i - x1f).max():.0f} level")
for i in range(2):
    M = s_act[i] * s_w[i] / s_act[i + 1]; M0, sh = Mq[i]
    print(f"layer {i + 1} requantization: M ranges {M.min():.2e}..{M.max():.2e}; channel 0: M = {M[0]:.6e} ≈ {M0[0]} · 2^-{sh[0]}"
          f" = {M0[0] / 2.0 ** sh[0]:.6e}")
amax = max(np.abs(x8 @ Wq[0].T).max() for x8 in [Xt8[:2000]])
print(f"largest |accumulator| in layer 1: {amax:,} (int32 holds ±2,147,483,647: no overflow, {np.log2(amax):.1f} bits used)")
nw = sum(W.size for W in Wf)
print(f"weights: {nw:,} → float32 {nw * 4 / 1024:.0f} KiB, int8 {nw / 1024:.0f} KiB (+ {sum(len(s) for s in s_w)} per-channel scales)")
