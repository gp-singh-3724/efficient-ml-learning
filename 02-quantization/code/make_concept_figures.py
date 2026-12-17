"""Concept figures for the quantization chapter (no training). Run:  ../../.venv/bin/python make_concept_figures.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import torch

from qcommon import FIG, fake_quant, qparams

C1, C2, C3, C4 = "#4C72B0", "#DD8452", "#55A868", "#C44E52"


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name), dpi=130); plt.close(fig); print("saved", name)


def c1_staircase():
    x = torch.linspace(-1.2, 1.2, 2000); s, z, lo, hi = qparams(torch.tensor(-1.0), torch.tensor(1.0), 3, True)
    xq = fake_quant(x, s, z, lo, hi)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ax[0].plot(x, x, "--", color="gray", label="exact: x̂ = x"); ax[0].plot(x, xq, color=C1, lw=2, label="3-bit symmetric: x̂ = s·round(x/s)")
    ax[0].axvspan(-1.2, -1, color=C4, alpha=.12); ax[0].axvspan(1, 1.2, color=C4, alpha=.12, label="clipped")
    ax[0].set_xlabel("real value x"); ax[0].set_ylabel("value after quantization x̂"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[0].set_title(f"7 levels, step s = {s.item():.3f}: every x snaps to the nearest level", fontsize=10)
    rng = np.random.default_rng(0); w = torch.tensor(rng.normal(0, 0.3, 200000), dtype=torch.float32).clamp(-1, 1)
    e = (fake_quant(w, s, z, lo, hi) - w).numpy()
    ax[1].hist(e, bins=80, color=C3, density=True)
    ax[1].axhline(1 / s.item(), color="k", ls="--", label=f"uniform on [−s/2, s/2]: height 1/s")
    ax[1].set_title(f"Rounding error is ~uniform: variance {e.var():.5f} vs s²/12 = {s.item() ** 2 / 12:.5f}", fontsize=10)
    ax[1].set_xlabel("error x̂ − x"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    save(fig, "concept_staircase_and_error.png")


def c2_sym_vs_asym():
    rng = np.random.default_rng(1); a = np.maximum(rng.normal(0.3, 0.5, 100000), 0)          # ReLU-like activations
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    for k, (sym, title) in enumerate([(True, "symmetric (z = 0): half the levels are for negatives that never occur"),
                                      (False, "asymmetric (zero-point): every level covers real data")]):
        t = torch.tensor(a); s, z, lo, hi = qparams(t.min(), t.max(), 4, sym)
        levels = ((torch.arange(lo, hi + 1) - z) * s).numpy()
        ax[k].hist(a, bins=120, color=C1, alpha=.6, density=True)
        for L in levels:
            ax[k].axvline(L, color=C4 if L < 0 else C3, lw=1)
        ax[k].set_title(f"4 bits, {title}\n{int(np.sum(levels >= 0))} of {len(levels)} levels usable", fontsize=10)
        ax[k].set_xlabel("activation value (after ReLU)"); ax[k].grid(alpha=.3)
    save(fig, "concept_symmetric_vs_asymmetric.png")


def c3_clipping():
    rng = np.random.default_rng(2); x = np.concatenate([rng.normal(0, 1, 100000), rng.normal(0, 1, 50) * 12])
    t = torch.tensor(x); mx = t.abs().max().item(); fr = np.linspace(0.05, 1, 120); rnd, clp = [], []
    for f in fr:
        c = f * mx; s, z, lo, hi = qparams(torch.tensor(-c), torch.tensor(c), 4, True); xq = fake_quant(t, s, z, lo, hi)
        inside = t.abs() <= c
        rnd.append(((xq - t)[inside] ** 2).sum().item() / len(t)); clp.append(((xq - t)[~inside] ** 2).sum().item() / len(t))
    tot = np.array(rnd) + np.array(clp); b = np.argmin(tot)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.semilogy(fr * mx, rnd, color=C1, lw=2, label="rounding error (inside the range): grows with the range")
    ax.semilogy(fr * mx, clp, color=C4, lw=2, label="clipping error (outside the range): shrinks with the range")
    ax.semilogy(fr * mx, tot, "k--", lw=2, label="total")
    ax.axvline(fr[b] * mx, color=C3, lw=2); ax.text(fr[b] * mx + 0.3, tot[b] * 3, f"best clip ±{fr[b] * mx:.1f}\n(max is ±{mx:.1f})", fontsize=9)
    ax.set_xlabel("clipping range ±c"); ax.set_ylabel("mean squared error"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
    ax.set_title("4-bit quantization of data with a few outliers: min/max is NOT the best range", fontsize=11)
    save(fig, "concept_clipping_vs_rounding.png")


def c4_ste():
    x = np.linspace(-3, 3, 2000)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    ax[0].plot(x, np.round(x), color=C1, lw=2, label="round(x)"); ax[0].plot(x, x, "--", color="gray", label="x")
    ax[0].legend(); ax[0].grid(alpha=.3); ax[0].set_title("forward pass: round(x)", fontsize=10)
    ax[1].plot(x, np.zeros_like(x), color=C4, lw=2, label="true derivative: 0 almost everywhere (no learning!)")
    ax[1].plot(x, np.ones_like(x), color=C3, lw=2, label="straight-through estimator: pretend it is 1")
    ax[1].set_ylim(-0.3, 1.5); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    ax[1].set_title("backward pass: which derivative to use for round()?", fontsize=10)
    save(fig, "concept_ste.png")


def c5_integer_pipeline():
    fig, ax = plt.subplots(figsize=(13, 3.8)); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(-0.2, 3.6)
    boxes = [(0.2, 2.0, "input x: uint8 q_x\nscale s_x", C1), (0.2, 0.3, "weights W: int8 q_W\nscale s_W per channel", C1),
             (3.4, 1.15, "multiply-accumulate\nint8 × int8 → int32\nacc = Σ q_W·q_x + q_b", C2),
             (6.6, 1.15, "requantize\ny = (acc · M₀) >> n\nM = s_x s_W / s_y", C3), (9.8, 1.15, "clamp to 0..255\n(the ReLU, for free)\n→ uint8 q_y, next layer", C1)]
    for x0, y0, t, c in boxes:
        ax.add_patch(FancyBboxPatch((x0, y0), 2.5, 1.3, boxstyle="round,pad=0.05", fc=c, alpha=.25, ec=c))
        ax.text(x0 + 1.25, y0 + 0.65, t, ha="center", va="center", fontsize=9)
    for (x1, y1), (x2, y2) in [((2.75, 2.65), (3.35, 2.0)), ((2.75, 0.95), (3.35, 1.6)), ((5.95, 1.8), (6.55, 1.8)), ((9.15, 1.8), (9.75, 1.8))]:
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.text(6.5, -0.1, "No floating point anywhere: M is stored as an integer M₀ and a shift n (M ≈ M₀ · 2⁻ⁿ). "
            "The bias is pre-scaled to int32 with scale s_x·s_W.", ha="center", fontsize=9)
    ax.set_title("Integer-only inference of one layer (what an int8 microcontroller kernel does)", fontsize=11)
    save(fig, "concept_integer_pipeline.png")


if __name__ == "__main__":
    c1_staircase(); c2_sym_vs_asym(); c3_clipping(); c4_ste(); c5_integer_pipeline()
