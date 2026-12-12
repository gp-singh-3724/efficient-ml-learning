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


# ---------------------------------------------------------------------------
# Anatomy of a conv layer: channels, kernels, filters
# ---------------------------------------------------------------------------
from matplotlib.patches import Rectangle, FancyArrowPatch


def _stack(ax, x, y, n, w, h, colors, dx=0.18, dy=0.18, grid=0, alpha=1.0, hatch=None, ls="-"):
    """Draw n stacked squares (back to front). grid>0 draws a grid x grid pattern on each."""
    for i in reversed(range(n)):
        ox, oy = x + i * dx, y + i * dy
        z = 2 * (n - i)                    # front squares (small i) are drawn on top
        ax.add_patch(Rectangle((ox, oy), w, h, fc=colors[i % len(colors)], ec="black", lw=1,
                               alpha=alpha, hatch=hatch, ls=ls, zorder=z))
        if grid:
            for g in range(1, grid):
                ax.plot([ox + g * w / grid] * 2, [oy, oy + h], color="black", lw=0.5, ls=ls, zorder=z + 1)
                ax.plot([ox, ox + w], [oy + g * h / grid] * 2, color="black", lw=0.5, ls=ls, zorder=z + 1)


def conv_anatomy():
    in_cols = ["#F4A6A6", "#A6D8A6", "#A6C8F4"]          # 3 input channels (think R, G, B)
    out_cols = ["#FFD27F", "#C9A6F4", "#7FD8D8", "#F4C6A6"]
    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.set_xlim(0, 15); ax.set_ylim(-0.6, 7.6); ax.axis("off")

    # input tensor
    _stack(ax, 0.3, 2.6, 3, 2.2, 2.2, in_cols)
    ax.text(1.6, 5.6, "INPUT\n$C_{in}$ = 3 channels\n(each = one 2-D map, H×W)", ha="center", fontsize=10)
    ax.text(1.6, 1.35, "channel = one 'slice'\nof the stack\n(e.g. Red, Green, Blue)", ha="center", fontsize=8.5,
            style="italic")

    # filters
    ys = [5.6, 3.9, 2.2, 0.2]
    for k, y in enumerate(ys):
        if k == 2:
            ax.text(5.0, y + 0.5, "⋮", fontsize=22, ha="center"); continue
        label = f"filter {k + 1}" if k < 3 else "filter $C_{out}$"
        _stack(ax, 4.2, y, 3, 0.9, 0.9, in_cols, dx=0.22, dy=0.22, grid=3)
        ax.text(5.95, y + 0.55, label, fontsize=9, va="center")
        ax.add_patch(FancyArrowPatch((2.9, 3.8), (4.15, y + 0.5), arrowstyle="-|>", mutation_scale=10,
                                     color="#888888", lw=0.8))
        # output map
        oy = {0: 5.5, 1: 3.8, 3: 0.1}[k]
        col = out_cols[0 if k == 0 else 1 if k == 1 else 3]
        ax.add_patch(FancyArrowPatch((7.1, y + 0.5), (8.3, oy + 0.6), arrowstyle="-|>", mutation_scale=12, lw=1.2))
        ax.add_patch(Rectangle((8.35, oy), 1.2, 1.2, fc=col, ec="black"))
        ax.text(9.7, oy + 0.6, f"output channel {k + 1 if k < 3 else '$C_{out}$'}\n(feature map)",
                fontsize=8.5, va="center")
    ax.text(5.2, 7.05, "FILTERS (= weights of the layer)\neach filter = $C_{in}$ kernels of size 3×3",
            ha="center", fontsize=10)
    ax.annotate("one KERNEL\n= one 3×3 grid\n(9 weights)", xy=(4.65, 6.05), xytext=(2.6, 6.6), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color="#C44E52"), color="#C44E52")

    # output tensor
    _stack(ax, 12.2, 2.6, 4, 2.0, 2.0, out_cols)
    ax.text(13.5, 5.6, "OUTPUT\n$C_{out}$ channels\n(one per filter)", ha="center", fontsize=10)
    ax.add_patch(FancyArrowPatch((11.4, 3.6), (12.1, 3.6), arrowstyle="-|>", mutation_scale=14, lw=1.5))
    ax.text(13.4, 2.0, "→ becomes the INPUT\nof the next layer", ha="center", fontsize=8.5, style="italic")

    ax.text(7.5, -0.45,
            "weight tensor shape = [$C_{out}$, $C_{in}$, 3, 3]   ·   our conv2 = [64, 32, 3, 3] = 64 filters × 32 kernels"
            " = 2,048 kernels = 18,432 weights\n"
            "How one output pixel is made: put the filter on a 3×3 patch at the same place in ALL input channels, "
            "multiply-and-sum all 3×3×$C_{in}$ numbers (+ bias).", ha="center", fontsize=9,
            bbox=dict(fc="#F5F5F5", ec="#BBBBBB"))
    fig.savefig(os.path.join(FIG, "concept_conv_anatomy.png"), dpi=130, bbox_inches="tight"); plt.close(fig)


def what_pruning_removes():
    """Same layer, three things you can delete: a weight, a kernel, a whole filter/channel."""
    in_cols = ["#F4A6A6", "#A6D8A6", "#A6C8F4"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    titles = ["Prune a WEIGHT (unstructured)\none number inside one kernel = 0",
              "Prune a KERNEL\none 3×3 grid of a filter = 0\n(filter ignores one input channel)",
              "Prune a FILTER = OUTPUT CHANNEL (structured)\nthe whole filter + its feature map disappear,\n"
              "AND the next layer's kernels that read it"]
    for a, t in zip(axes, titles):
        a.set_xlim(0, 6); a.set_ylim(0, 4.6); a.axis("off"); a.set_title(t, fontsize=10)
    for k, a in enumerate(axes):
        for f, y in enumerate([2.8, 1.5, 0.2]):
            dead_filter = (k == 2 and f == 1)
            cols = ["#EEEEEE"] * 3 if dead_filter else list(in_cols)
            if k == 1 and f == 1:
                cols[1] = "#444444"          # the middle (green) kernel of filter 2 is zeroed
            _stack(a, 0.6, y, 3, 0.9, 0.9, cols, dx=0.15, dy=0.15, grid=3,
                   ls="--" if dead_filter else "-", alpha=0.5 if dead_filter else 1)
            a.text(0.1, y + 0.45, f"f{f + 1}", fontsize=9, va="center")
            a.add_patch(Rectangle((3.6, y + 0.05), 0.9, 0.9, fc="#EEEEEE" if dead_filter else "#FFD27F",
                                  ec="black", ls="--" if dead_filter else "-"))
            a.annotate("", (3.55, y + 0.5), (2.2, y + 0.5), arrowprops=dict(arrowstyle="-|>",
                       color="#CCCCCC" if dead_filter else "black"))
        if k == 0:   # one cell in the front kernel of filter 1
            a.add_patch(Rectangle((0.6 + 0.3, 2.8 + 0.3), 0.3, 0.3, fc="black", zorder=20))
            a.annotate("w = 0", (1.05, 3.25), (2.3, 4.1), arrowprops=dict(arrowstyle="->", color="#C44E52"),
                       color="#C44E52")
        if k == 1:   # back kernel of filter 2 (greyed)
            a.annotate("whole 3×3 kernel = 0\n(the green-channel one)", (1.6, 2.5), (2.4, 3.9),
                       arrowprops=dict(arrowstyle="->", color="#C44E52"), color="#C44E52")
        if k == 2:
            a.text(4.6, 1.95, "✗ channel 2\n   gone", color="#C44E52", fontsize=9, va="center")
            a.text(4.6, 1.2, "next layer: every filter\nloses its kernel for\nchannel 2", fontsize=8,
                   color="#C44E52", ha="left", va="top")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "concept_what_pruning_removes.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    conv_anatomy(); what_pruning_removes()
