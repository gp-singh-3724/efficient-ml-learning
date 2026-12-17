"""Shared tools for the quantization labs: everything written from scratch (no torch.ao.quantization).

Reuses the pruning chapter's model, data and cached baseline (SmallCNN on Fashion-MNIST, 91.19%).

    quantization of a real number x with b bits:
        q = clamp(round(x / s) + z, qmin, qmax)        (integer that is stored)
        x̂ = s · (q − z)                                (value it stands for)
    symmetric: z = 0, signed range [−(2^(b−1)−1), 2^(b−1)−1]       (weights)
    asymmetric: z chosen so x_min ↦ 0, unsigned range [0, 2^b − 1]  (activations, e.g. after ReLU)
"""
import copy
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "01-pruning", "code"))
from common import (DATA_DIR, SmallCNN, evaluate, get_baseline, get_device,  # noqa: E402,F401
                    get_loaders, prunable_layers, train)

FIG = os.path.join(os.path.dirname(HERE), "figures"); os.makedirs(FIG, exist_ok=True)


# ---------------------------------------------------------------------------------------------- quantization primitives
def qparams(xmin, xmax, bits, symmetric):
    """Scale s and zero-point z that map [xmin, xmax] onto the integer grid. Works element-wise (per channel)."""
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        s = torch.maximum(xmin.abs(), xmax.abs()).clamp_min(1e-12) / qmax
        return s, torch.zeros_like(s), -qmax, qmax
    qmax = 2 ** bits - 1
    xmin, xmax = torch.minimum(xmin, torch.zeros_like(xmin)), torch.maximum(xmax, torch.zeros_like(xmax))  # 0 exact
    s = (xmax - xmin).clamp_min(1e-12) / qmax
    z = torch.round(-xmin / s)
    return s, z, 0, qmax


def fake_quant(x, s, z, qmin, qmax):
    """Quantize then dequantize: the float value the integer stands for (what the network actually 'sees')."""
    return (torch.clamp(torch.round(x / s) + z, qmin, qmax) - z) * s


def quant_weight(w, bits, per_channel=True, symmetric=True):
    """Weight quantization with the min/max range, one scale per output channel (or one for the whole tensor)."""
    if bits >= 32:
        return w
    if per_channel:
        flat = w.flatten(1); shape = (-1,) + (1,) * (w.dim() - 1)
        s, z, lo, hi = qparams(flat.min(1).values, flat.max(1).values, bits, symmetric)
        return fake_quant(w, s.view(shape), z.view(shape), lo, hi)
    s, z, lo, hi = qparams(w.min(), w.max(), bits, symmetric)
    return fake_quant(w, s, z, lo, hi)


class RoundSTE(torch.autograd.Function):
    """round() in the forward pass; gradient 1 in the backward pass (straight-through estimator)."""
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def fake_quant_ste(x, s, z, qmin, qmax):
    """Differentiable fake quantization for training (QAT): gradients flow through round() as if it were x,
    and are zero where the value was clipped (clamp's own gradient)."""
    return (torch.clamp(RoundSTE.apply(x / s) + z, qmin, qmax) - z) * s


# ---------------------------------------------------------------------------------------------- the model
def fold_bn(model):
    """Merge every BatchNorm into the conv before it:  W' = W·γ/σ,  b' = (b − μ)·γ/σ + β.
    Real deployments do this before quantizing: the BN disappears and costs nothing at inference."""
    m = copy.deepcopy(model).eval()
    for conv, bn in [(m.conv1, m.bn1), (m.conv2, m.bn2)]:
        k = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        with torch.no_grad():
            conv.weight.mul_(k.view(-1, 1, 1, 1))
            conv.bias.copy_((conv.bias - bn.running_mean) * k + bn.bias)
    m.bn1, m.bn2 = nn.Identity(), nn.Identity()
    return m


def quantize_weights(model, bits, per_channel=True, symmetric=True):
    """A copy of the model with every conv/linear weight fake-quantized (bits may be an int or {layer: bits})."""
    q = copy.deepcopy(model)
    with torch.no_grad():
        for n, l in prunable_layers(q):
            b = bits[n] if isinstance(bits, dict) else bits
            l.weight.copy_(quant_weight(l.weight, b, per_channel, symmetric))
    return q


# ---------------------------------------------------------------------------------------------- activation quantization
class ActQuant:
    """Fake-quantizes the INPUT of every conv/linear layer (= the activations flowing between layers), with ranges
    found by calibration on a few training images. Implemented with forward pre-hooks, so the model is unchanged."""

    def __init__(self, model, bits, method="minmax", pct=99.99):
        self.model, self.bits, self.method, self.pct = model, bits, method, pct
        self.layers = prunable_layers(model); self.stats = {n: [] for n, _ in self.layers}; self.q = {}
        self.hooks = []

    def _range(self, x):
        x = x.flatten()
        if self.method == "minmax":
            return x.min(), x.max()
        if self.method == "percentile":
            k = max(1, int(len(x) * (1 - self.pct / 100)))
            lo = -torch.topk(-x, k).values[-1]; hi = torch.topk(x, k).values[-1]
            return lo, hi
        # "mse": try shrinking the min/max range, keep the one with the smallest quantization error on this data
        lo0, hi0, best = x.min(), x.max(), None
        for f in torch.linspace(0.3, 1.0, 36):
            s, z, a, b = qparams(lo0 * f, hi0 * f, self.bits, False)
            e = ((fake_quant(x, s, z, a, b) - x) ** 2).mean()
            if best is None or e < best[0]:
                best = (e, lo0 * f, hi0 * f)
        return best[1], best[2]

    @torch.no_grad()
    def calibrate(self, loader, device, n_images):
        def rec(name):
            def hook(_m, inp):
                self.stats[name].append(inp[0].detach())
            return hook
        hs = [l.register_forward_pre_hook(rec(n)) for n, l in self.layers]
        self.model.eval(); seen = 0
        for x, _ in loader:
            take = min(len(x), n_images - seen)
            self.model(x[:take].to(device)); seen += take
            if seen >= n_images:
                break
        for h in hs:
            h.remove()
        for n, _ in self.layers:
            lo, hi = self._range(torch.cat([t.flatten() for t in self.stats[n]]))
            self.q[n] = qparams(lo, hi, self.bits, False)
        return self

    def attach(self):
        def quant(name):
            def hook(_m, inp):
                return (fake_quant(inp[0], *self.q[name]),)
            return hook
        self.hooks = [l.register_forward_pre_hook(quant(n)) for n, l in self.layers]
        return self

    def detach(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []


def weight_bytes(model, bits):
    """Storage of the conv/linear weights at `bits` (int or {layer: bits}), plus one fp32 scale per output channel."""
    tot = 0
    for n, l in prunable_layers(model):
        b = bits[n] if isinstance(bits, dict) else bits
        tot += l.weight.numel() * b / 8 + (0 if b >= 32 else l.weight.shape[0] * 4)
    return tot
