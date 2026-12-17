"""Lab 2: quantizing the ACTIVATIONS: calibration methods and how many calibration images are needed.
Weights: 8-bit per-channel throughout. Run:  ../../.venv/bin/python lab2_activations.py      (~1–2 min)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from qcommon import FIG, ActQuant, evaluate, fold_bn, get_baseline, get_device, get_loaders, quantize_weights

dev = get_device(); tr, te = get_loaders(); torch.manual_seed(0)   # calibration images come from a shuffled loader
m = quantize_weights(fold_bn(get_baseline(dev, tr)), 8)
print(f"W8 (per-channel), float activations: {evaluate(m, te, dev):.2f}%")

print("\n1. activation bits × calibration method (512 calibration images). accuracy %")
methods = ["minmax", "percentile", "mse"]; R = {}
for b in [8, 6, 5, 4, 3]:
    R[b] = {}
    for meth in methods:
        aq = ActQuant(m, b, meth).calibrate(tr, dev, 512).attach(); R[b][meth] = evaluate(m, te, dev); aq.detach()
    print(f"   A{b}: " + "   ".join(f"{k} {v:6.2f}%" for k, v in R[b].items()))

print("\n2. how many calibration images? (A4, mse method)")
ns = [8, 32, 128, 512, 2048]; C = []
for n in ns:
    aq = ActQuant(m, 4, "mse").calibrate(tr, dev, n).attach(); C.append(evaluate(m, te, dev)); aq.detach()
    print(f"   {n:5d} images: {C[-1]:.2f}%")

# histogram of the fc1 input (flattened conv features) with the chosen ranges
aqs = {k: ActQuant(m, 4, k).calibrate(tr, dev, 512) for k in methods}
x = torch.cat([t.flatten() for t in aqs["minmax"].stats["fc1"]]).cpu()
fig, ax = plt.subplots(1, 3, figsize=(18, 4.3))
ax[0].hist(x.numpy(), bins=200, color="#4C72B0", log=True)
for k, c in zip(methods, ["#C44E52", "#DD8452", "#55A868"]):
    s, z, lo, hi = aqs[k].q["fc1"]; ax[0].axvline(((hi - z) * s).item(), color=c, lw=2, label=f"{k}: top of range {((hi - z) * s).item():.2f}")
ax[0].set_title("Input to fc1 (after ReLU): long tail, most values small", fontsize=10); ax[0].set_xlabel("activation"); ax[0].legend(fontsize=8)
for k, c in zip(methods, ["#C44E52", "#DD8452", "#55A868"]):
    ax[1].plot([8, 6, 5, 4, 3], [R[b][k] for b in [8, 6, 5, 4, 3]], "o-", color=c, label=k)
ax[1].invert_xaxis(); ax[1].set_xlabel("activation bits"); ax[1].set_ylabel("test accuracy (%)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
ax[1].set_title("W8 + activations at b bits: the range choice matters at low bits", fontsize=10)
ax[2].semilogx(ns, C, "o-", color="#55A868"); ax[2].set_xlabel("calibration images"); ax[2].set_ylabel("test accuracy (%)"); ax[2].grid(alpha=.3, which="both")
ax[2].set_ylim(89, 92)
ax[2].set_title("A4 (mse): flat; even 8 unlabelled images are enough here\n(differences ≈ 0.1%, i.e. noise)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "lab2_activations.png"), dpi=130); plt.close(fig)
