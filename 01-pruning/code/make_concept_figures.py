"""Concept diagrams for the pruning chapter (no training needed).

  figures/concept_synapse_vs_neuron.png   pruning connections vs pruning whole neurons
  figures/concept_granularity.png         unstructured / 2:4 / kernel / channel masks on one weight tensor
  figures/concept_gradual_schedule.png    Zhu & Gupta cubic sparsity schedule
  figures/concept_obd.png                 why magnitude can be wrong: curvature matters (OBD)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
rng = np.random.default_rng(0)


def synapse_vs_neuron():
    layers = [4, 5, 3]
    pos = {(l, i): (l, i - (n - 1) / 2) for l, n in enumerate(layers) for i in range(n)}
    edges = [((l, i), (l + 1, j)) for l in range(2) for i in range(layers[l]) for j in range(layers[l + 1])]
    dead_edges = set(rng.choice(len(edges), size=14, replace=False))
    dead_neuron = (1, 2)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    titles = ["Dense network", "Unstructured: prune synapses\n(individual weights)",
              "Structured: prune a neuron/channel\n(its whole row + column)"]
    for k, ax in enumerate(axes):
        for e_i, (a, b) in enumerate(edges):
            gone = (k == 1 and e_i in dead_edges) or (k == 2 and dead_neuron in (a, b))
            ax.plot(*zip(pos[a], pos[b]), color="#dddddd" if gone else "#4C72B0",
                    ls=":" if gone else "-", lw=0.8 if gone else 1.4, zorder=1)
        for node, (x, y) in pos.items():
            gone = k == 2 and node == dead_neuron
            ax.scatter(x, y, s=420, color="white" if gone else "#DD8452",
                       edgecolor="#bbbbbb" if gone else "black", zorder=2, ls="--" if gone else "-")
        ax.set_title(titles[k], fontsize=10); ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "concept_synapse_vs_neuron.png"), dpi=130); plt.close(fig)


def granularity():
    """One conv weight tensor (C_out=8, C_in*K*K flattened to 16 columns = 4 input channels x 2x2 kernel)."""
    W = rng.normal(size=(8, 16))
    A = np.abs(W)
    masks = {}
    t = np.quantile(A, 0.5); masks["Unstructured (50%)\nany weight"] = (A > t)
    g = A.reshape(8, 4, 4); keep = np.argsort(-g, axis=-1)[..., :2]
    m = np.zeros_like(g, dtype=bool); np.put_along_axis(m, keep, True, axis=-1)
    masks["N:M = 2:4 (50%)\n2 of every 4 kept"] = m.reshape(8, 16)
    k = A.reshape(8, 4, 4).sum(-1); t = np.quantile(k, 0.5)
    masks["Kernel-level (50%)\nwhole kernels removed"] = np.repeat(k > t, 4, axis=1)
    c = np.linalg.norm(W, axis=1); t = np.quantile(c, 0.5)
    masks["Channel-level (50%)\nwhole filters removed"] = np.repeat((c > t)[:, None], 16, axis=1)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.3))
    for ax, (title, mk) in zip(axes, masks.items()):
        img = np.where(mk, np.abs(W), np.nan)
        ax.imshow(np.ones_like(W), cmap="Greys", vmin=0, vmax=8)
        ax.imshow(img, cmap="Blues", vmin=0, vmax=A.max())
        for x in range(4, 16, 4):
            ax.axvline(x - 0.5, color="k", lw=1.2)
        ax.set_xticks([1.5, 5.5, 9.5, 13.5]); ax.set_xticklabels([f"in ch {i}" for i in range(4)], fontsize=7)
        ax.set_yticks(range(8)); ax.set_yticklabels([f"out {i}" for i in range(8)], fontsize=7)
        ax.set_title(title, fontsize=10)
    fig.suptitle("Pruning granularity on the same weight tensor (blue = kept, grey = pruned).  "
                 "Left: most flexible.  Right: most hardware-friendly.", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "concept_granularity.png"), dpi=130); plt.close(fig)


def schedule():
    s_i, s_f, n = 0.0, 0.9, 100
    t = np.arange(n + 1)
    s = s_f + (s_i - s_f) * (1 - t / n) ** 3
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(t, 100 * s, lw=2, label=r"$s_t = s_f + (s_i - s_f)(1 - t/n)^3$")
    steps = np.arange(0, n + 1, 10)
    ax.step(steps, 100 * (s_f + (s_i - s_f) * (1 - steps / n) ** 3), where="post", ls="--", alpha=0.6,
            label="what happens in practice: prune every Δt steps")
    ax.set_xlabel("training step (pruning phase)"); ax.set_ylabel("sparsity (%)")
    ax.set_title("Gradual pruning: fast while the network has redundancy, slow near the end")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "concept_gradual_schedule.png"), dpi=130); plt.close(fig)


def obd():
    """Two weights at a minimum. w1 is larger but sits in a flat direction; w2 is smaller but steep."""
    w1, w2 = 1.0, 0.5
    h1, h2 = 0.2, 4.0
    x = np.linspace(-0.5, 1.5, 200); y = np.linspace(-0.6, 1.0, 200)
    X, Y = np.meshgrid(x, y)
    L = 0.5 * h1 * (X - w1) ** 2 + 0.5 * h2 * (Y - w2) ** 2
    fig, ax = plt.subplots(figsize=(6, 4.2))
    cs = ax.contour(X, Y, L, levels=12, cmap="viridis"); ax.clabel(cs, fontsize=6)
    ax.plot(w1, w2, "ko"); ax.annotate("trained weights\n(w1=1.0, w2=0.5)", (w1, w2), (1.05, 0.62), fontsize=8,
                bbox=dict(fc="white", ec="none"))
    ax.plot(0, w2, "s", color="#C44E52"); ax.annotate(f"prune w1: ΔL = ½·h1·w1² = {0.5 * h1 * w1 ** 2:.2f}",
                                                      (0, w2), (-0.45, 0.62), fontsize=8, color="#C44E52",
                                                      bbox=dict(fc="white", ec="none"))
    ax.plot(w1, 0, "s", color="#55A868"); ax.annotate(f"prune w2: ΔL = ½·h2·w2² = {0.5 * h2 * w2 ** 2:.2f}",
                                                      (w1, 0), (0.3, 0.08), fontsize=8, color="#55A868",
                                                      bbox=dict(fc="white", ec="none"))
    ax.set_xlabel("w1  (flat direction, h1 = 0.2)"); ax.set_ylabel("w2  (steep direction, h2 = 4.0)")
    ax.set_title("Magnitude says prune w2 (smaller).\nOBD says prune w1: it costs 5x less loss.", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "concept_obd.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    synapse_vs_neuron(); granularity(); schedule(); obd()
    print("concept figures written to", FIG)
