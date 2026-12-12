"""Figures used in FAQ.md.

  faq/figures/roofline.png   the roofline model, with the layers of our SmallCNN placed on it

Run from the repo root:  .venv/bin/python faq/make_faq_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def intensity(macs, weights, act_in, act_out, bytes_per=4):
    """Arithmetic intensity = MACs / bytes moved (each tensor read or written once)."""
    return macs / (bytes_per * (weights + act_in + act_out))


def roofline():
    # Example device (illustrative numbers, not a specific chip)
    peak = 100.0          # GMAC/s   (compute roof)
    bw = 10.0             # GB/s     (memory bandwidth)
    ridge = peak / bw     # MACs/byte where the two roofs meet

    I = np.logspace(-2, 3, 400)
    P = np.minimum(peak, bw * I)

    # Our SmallCNN layers (numbers from count_macs / weight shapes), batch 1, fp32
    layers = {
        "fc1 (batch 1)":  intensity(401_408, 401_408, 3136, 128),
        "conv1":          intensity(225_792, 288, 784, 32 * 784),
        "conv2":          intensity(3_612_672, 18_432, 32 * 196, 64 * 196),
    }
    fc1_b64 = intensity(64 * 401_408, 401_408, 64 * 3136, 64 * 128)
    fc1_int8 = intensity(401_408, 401_408, 3136, 128, bytes_per=1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(I, 0.01, P, where=I <= ridge, color="#4C72B0", alpha=0.08)
    ax.fill_between(I, 0.01, P, where=I >= ridge, color="#DD8452", alpha=0.08)
    ax.loglog(I, P, color="black", lw=3)
    ax.axvline(ridge, color="gray", ls=":", lw=1)
    ax.text(ridge * 1.1, 0.1, f"ridge point\nI* = peak / bandwidth\n= {ridge:.0f} MACs/byte", fontsize=9, color="gray")
    ax.text(0.012, 25, "MEMORY-BOUND region\nthe chip waits for data;\nroof rises with slope = bandwidth",
            fontsize=10, color="#4C72B0")
    ax.text(25, 160, "COMPUTE-BOUND region\nflat roof = peak MAC/s", fontsize=10, color="#C44E52")
    ax.text(0.015, 0.22, "bandwidth × intensity", rotation=31, fontsize=9)

    def point(x, label, color, marker, txt):
        y = min(peak, bw * x)
        ax.plot(x, y, marker, color=color, ms=11, mec="black", zorder=5)
        ax.annotate(f"{label}\nI = {x:.2f} → {y:.1f} GMAC/s", (x, y), txt, fontsize=8.5,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.8),
                    bbox=dict(fc="white", ec=color, alpha=0.9))
        return y

    point(layers["fc1 (batch 1)"], "fc1, batch 1, fp32", "#4C72B0", "o", (0.6, 0.25))
    point(layers["conv1"], "conv1", "#55A868", "o", (3.5, 3.0))
    point(layers["conv2"], "conv2", "#C44E52", "o", (60, 30))
    yb = point(fc1_b64, "fc1, batch 64\n(weights reused 64×)", "#8172B2", "s", (12, 6))
    yq = point(fc1_int8, "fc1, int8 weights\n(4× fewer bytes)", "#937860", "D", (0.15, 40))
    y0 = bw * layers["fc1 (batch 1)"]
    for x2, y2 in [(fc1_b64, yb), (fc1_int8, yq)]:
        ax.annotate("", (x2, y2), (layers["fc1 (batch 1)"], y0),
                    arrowprops=dict(arrowstyle="-|>", color="gray", lw=1.3, ls="--"))

    ax.set_xlim(0.01, 1000); ax.set_ylim(0.05, 400)
    ax.set_xlabel("Arithmetic intensity  I = MACs / bytes moved   (log scale)")
    ax.set_ylabel("Attainable performance (GMAC/s, log scale)")
    ax.set_title("The roofline model: performance = min( peak compute ,  bandwidth × intensity )\n"
                 f"example device: peak {peak:.0f} GMAC/s, memory bandwidth {bw:.0f} GB/s  ·  points = our SmallCNN layers",
                 fontsize=11)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "roofline.png"), dpi=130); plt.close(fig)
    print({k: round(v, 2) for k, v in layers.items()}, "fc1 b64", round(fc1_b64, 2), "fc1 int8", round(fc1_int8, 2))


if __name__ == "__main__":
    roofline()
