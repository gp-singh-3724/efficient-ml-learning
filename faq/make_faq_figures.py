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


def lidar():
    """(a) time-of-flight: pulse out, echo back, d = c*t/2   (b) a spinning LiDAR scanning a room, top view."""
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1.15, 1]))

    # (a) pulse timing
    a = ax[0]
    t = np.linspace(0, 1000, 4000)                        # ns
    tof = 667                                              # ns  -> 100 m
    pulse = lambda t0, amp, w=6: amp * np.exp(-((t - t0) / w) ** 2)
    a.plot(t, pulse(50, 1.0) + 2.2, color="#C44E52", lw=2)
    a.plot(t, pulse(50 + tof, 0.35) + np.random.default_rng(1).normal(0, 0.02, t.size), color="#4C72B0", lw=1.5)
    a.text(60, 3.35, "laser pulse sent  (t = 0)", color="#C44E52", fontsize=9)
    a.text(560, 0.55, "weak echo received\n(+ noise)", color="#4C72B0", fontsize=9)
    a.annotate("", (50 + tof, 1.4), (50, 1.4), arrowprops=dict(arrowstyle="<->", lw=1.5))
    a.text(50 + tof / 2, 1.55, f"time of flight  t = {tof} ns", ha="center", fontsize=10)
    a.text(50 + tof / 2, 1.05, r"$d = \frac{c \cdot t}{2} = \frac{3\times10^8 \cdot 667\times10^{-9}}{2} \approx 100$ m",
           ha="center", fontsize=11)
    a.set_yticks([]); a.set_xlabel("time (ns)"); a.set_ylim(-0.3, 3.7)
    a.set_title("(a) Time of flight: measure how long light takes to come back\n"
                "÷2 because light goes there AND back · 1 cm of range = 67 ps of timing", fontsize=10)
    for sp in ["left", "right", "top"]:
        a.spines[sp].set_visible(False)

    # (b) 2-D scan of a room
    b = ax[1]
    walls = [((-5, -3), (5, -3)), ((5, -3), (5, 4)), ((5, 4), (-5, 4)), ((-5, 4), (-5, -3)),
             ((1.5, 0.5), (3, 0.5)), ((3, 0.5), (3, 2)), ((3, 2), (1.5, 2)), ((1.5, 2), (1.5, 0.5)),   # box
             ((-3.5, 1), (-2.5, 1)), ((-2.5, 1), (-2.5, 2.5)), ((-2.5, 2.5), (-3.5, 2.5)), ((-3.5, 2.5), (-3.5, 1))]

    def hit(theta):
        d = np.array([np.cos(theta), np.sin(theta)]); best = np.inf
        for (x1, y1), (x2, y2) in walls:
            e = np.array([x2 - x1, y2 - y1]); m = np.array([[d[0], -e[0]], [d[1], -e[1]]])
            if abs(np.linalg.det(m)) < 1e-9:
                continue
            r, u = np.linalg.solve(m, np.array([x1, y1]))
            if r > 0 and 0 <= u <= 1:
                best = min(best, r)
        return best * d

    for (x1, y1), (x2, y2) in walls:
        b.plot([x1, x2], [y1, y2], color="#BBBBBB", lw=3, zorder=1)
    pts = np.array([hit(th) for th in np.linspace(0, 2 * np.pi, 180, endpoint=False)])
    for p in pts[::6]:
        b.plot([0, p[0]], [0, p[1]], color="#C44E52", lw=0.5, alpha=0.5, zorder=2)
    b.scatter(pts[:, 0], pts[:, 1], s=9, color="#4C72B0", zorder=3, label="measured points (point cloud)")
    b.plot(0, 0, "k^", ms=12, zorder=4); b.text(0.2, -0.5, "spinning\nLiDAR", fontsize=9)
    b.text(1.6, 2.15, "object", fontsize=8, color="gray"); b.text(-3.5, 2.65, "object", fontsize=8, color="gray")
    b.text(-4.85, 2.95, "shadow: no points\nbehind the object", fontsize=8, color="#C44E52")
    b.set_aspect("equal"); b.set_xlim(-5.6, 5.6); b.set_ylim(-3.6, 4.6); b.legend(loc="lower right", fontsize=8)
    b.set_title("(b) Rotate the beam (here 180 angles, top view)\n"
                "each angle + distance = one point; real sensors stack many beams → 3-D", fontsize=10)
    b.set_xticks([]); b.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "lidar.png"), dpi=130); plt.close(fig)


def mac_per_layer():
    """Where the MACs and the weights are in our SmallCNN, plus what one MAC is."""
    layers = ["conv1", "conv2", "fc1", "fc2"]
    macs = np.array([225_792, 3_612_672, 401_408, 1_280]); w = np.array([288, 18_432, 401_408, 1_280])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw=dict(width_ratios=[1, 1.6]))
    a = ax[0]; a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 6)
    a.text(5, 5.4, "One MAC = multiply-accumulate", ha="center", fontsize=12, weight="bold")
    for x, t in [(1, "w"), (1, None)]:
        pass
    a.add_patch(plt.Circle((2.2, 3.6), 0.5, fc="#FFD27F", ec="k")); a.text(2.2, 3.6, "×", ha="center", va="center", fontsize=16)
    a.add_patch(plt.Circle((5.2, 3.6), 0.5, fc="#A6D8A6", ec="k")); a.text(5.2, 3.6, "+", ha="center", va="center", fontsize=16)
    a.text(0.4, 4.3, "w", fontsize=13); a.text(0.4, 2.8, "x", fontsize=13)
    a.annotate("", (1.7, 3.8), (0.7, 4.3), arrowprops=dict(arrowstyle="-|>")); a.annotate("", (1.7, 3.4), (0.7, 2.9), arrowprops=dict(arrowstyle="-|>"))
    a.annotate("", (4.7, 3.6), (2.7, 3.6), arrowprops=dict(arrowstyle="-|>"))
    a.add_patch(plt.Rectangle((7.0, 3.1), 1.6, 1.0, fc="#A6C8F4", ec="k")); a.text(7.8, 3.6, "acc", ha="center", va="center", fontsize=12)
    a.annotate("", (7.0, 3.6), (5.7, 3.6), arrowprops=dict(arrowstyle="-|>"))
    a.annotate("", (5.3, 3.1), (7.6, 3.1), arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-0.5"))
    a.text(5, 1.4, "acc = acc + w · x\n(1 MAC = 2 FLOPs)\na neuron with n inputs costs n MACs", ha="center", fontsize=10)
    b = ax[1]; xx = np.arange(4)
    b.bar(xx - 0.2, 100 * macs / macs.sum(), 0.4, label="% of MACs (compute)", color="#C44E52")
    b.bar(xx + 0.2, 100 * w / w.sum(), 0.4, label="% of weights (memory)", color="#4C72B0")
    for i in range(4):
        b.text(i - 0.2, 100 * macs[i] / macs.sum() + 1.5, f"{100 * macs[i] / macs.sum():.1f}%", ha="center", fontsize=8)
        b.text(i + 0.2, 100 * w[i] / w.sum() + 1.5, f"{100 * w[i] / w.sum():.1f}%", ha="center", fontsize=8)
    b.set_xticks(xx); b.set_xticklabels(layers); b.set_ylabel("%"); b.set_ylim(0, 112); b.legend(loc="upper left")
    b.set_title("Our SmallCNN: conv2 is the COMPUTE, fc1 is the MEMORY\n(conv kernels are reused at every pixel; FC weights are used once)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "mac.png"), dpi=130); plt.close(fig)


def systolic():
    """A 4x4 weight-stationary systolic array: CPU vs accelerator."""
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1, 1.4]))
    a = ax[0]; a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)
    a.set_title("CPU: one ALU, every step is an instruction", fontsize=11)
    steps = ["fetch instruction", "decode", "load w, load x\n(memory)", "multiply-add", "store / next"]
    for i, t in enumerate(steps):
        a.add_patch(plt.Rectangle((2.5, 8.2 - i * 1.8), 5, 1.2, fc="#FFD27F" if i == 3 else "#EEEEEE", ec="k"))
        a.text(5, 8.8 - i * 1.8, t, ha="center", va="center", fontsize=10)
        if i < 4:
            a.annotate("", (5, 8.2 - i * 1.8 - 0.55), (5, 8.2 - i * 1.8), arrowprops=dict(arrowstyle="-|>"))
    a.text(5, 0.2, "only the yellow box is useful arithmetic\n→ most energy goes to overhead", ha="center", fontsize=9, color="#C44E52")
    b = ax[1]; b.axis("off"); b.set_xlim(-1.5, 11); b.set_ylim(-1.5, 10)
    b.set_title("Accelerator (systolic array, as in Google's TPU): 16 MACs every clock", fontsize=11)
    for r in range(4):
        b.text(-1.2, 8 - r * 2.2 + 0.5, f"x{r} →", fontsize=11, va="center")
        for c in range(4):
            x0, y0 = c * 2.4, 8 - r * 2.2
            b.add_patch(plt.Rectangle((x0, y0), 1.4, 1.0, fc="#FFD27F", ec="k"))
            b.text(x0 + 0.7, y0 + 0.5, f"w{r}{c}", ha="center", va="center", fontsize=9)
            if c < 3:
                b.annotate("", (x0 + 2.4, y0 + 0.5), (x0 + 1.4, y0 + 0.5), arrowprops=dict(arrowstyle="-|>", color="#4C72B0"))
            if r < 3:
                b.annotate("", (x0 + 0.7, y0 - 1.2), (x0 + 0.7, y0), arrowprops=dict(arrowstyle="-|>", color="#C44E52"))
    for c in range(4):
        b.text(c * 2.4 + 0.7, -0.9, f"y{c}", ha="center", fontsize=11, color="#C44E52")
    b.text(10.0, 6, "blue: inputs flow right\n(each x reused 4×)\n\nred: partial sums\nflow down\n\nweights stay put\n(loaded once)",
           fontsize=9, va="center")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "accelerator.png"), dpi=130); plt.close(fig)


def weighted_vote():
    """How neuron j of the next layer combines the previous layer."""
    acts = [0.9, 0.1, 0.8, 0.6]; ws = [2.0, 1.5, -2.5, 0.5]; b = -0.5
    z = sum(a * w for a, w in zip(acts, ws)) + b; out = 1 / (1 + np.exp(-z))
    fig, ax = plt.subplots(figsize=(11, 5)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(-0.5, 5.5)
    for i, (a, w) in enumerate(zip(acts, ws)):
        y = 4.5 - i * 1.3
        ax.add_patch(plt.Circle((1.2, y), 0.42, fc=plt.cm.Greys(a), ec="k"))
        ax.text(1.2, y, f"{a}", ha="center", va="center", fontsize=10, color="white" if a > 0.5 else "black")
        ax.text(0.1, y, f"a{i}", fontsize=11, va="center")
        ax.plot([1.62, 6.0], [y, 2.55], color="#4C72B0" if w > 0 else "#C44E52", lw=1 + 2 * abs(w))
        ax.text(3.2, y - 0.05 + (2.55 - y) * 0.35, f"w = {w:+}", fontsize=9, color="#4C72B0" if w > 0 else "#C44E52",
                bbox=dict(fc="white", ec="none"))
    ax.add_patch(plt.Circle((6.5, 2.55), 0.6, fc=plt.cm.Greys(out), ec="k"))
    ax.text(6.5, 2.55, f"{out:.2f}", ha="center", va="center", color="white" if out > 0.5 else "black", fontsize=11)
    ax.text(6.5, 3.4, "neuron j", ha="center", fontsize=10)
    ax.text(7.4, 4.6, "z = Σ wₖ·aₖ + b\n  = 0.9·2 + 0.1·1.5 + 0.8·(−2.5) + 0.6·0.5 + (−0.5)\n"
            f"  = {z:.2f}\n\naⱼ = σ(z) = {out:.2f}", fontsize=10, va="top")
    ax.text(7.4, 1.4, "blue = positive weight: EXCITES\nred = negative weight: INHIBITS\nthickness = strength\n"
            "bias b = −0.5: the threshold", fontsize=9.5, va="top")
    ax.set_title("One layer affects the next by a WEIGHTED VOTE: every neuron of layer l−1 votes for neuron j of layer l")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "weighted_vote.png"), dpi=130); plt.close(fig)


def knobs_gradient():
    """Two knobs (weights) and the cost they produce; gradient descent turns both at once."""
    w1, w2 = np.meshgrid(np.linspace(-3, 3, 300), np.linspace(-3, 3, 300))
    C = (w1 - 1) ** 2 + 2.5 * (w2 + 0.5) ** 2 + 0.6 * np.sin(2 * w1) * np.cos(w2)
    dC = lambda a, b: np.array([2 * (a - 1) + 1.2 * np.cos(2 * a) * np.cos(b), 5 * (b + 0.5) - 0.6 * np.sin(2 * a) * np.sin(b)])
    p = np.array([-2.6, 2.4]); path = [p.copy()]
    for _ in range(40):
        p = p - 0.08 * dC(*p); path.append(p.copy())
    path = np.array(path)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=[1.3, 1]))
    cs = ax[0].contourf(w1, w2, C, levels=30, cmap="viridis"); fig.colorbar(cs, ax=ax[0], label="cost C (how wrong)")
    ax[0].plot(path[:, 0], path[:, 1], "w.-", lw=1.5); ax[0].plot(*path[0], "wo", ms=9); ax[0].plot(*path[-1], "r*", ms=16)
    for k in [0, 3, 8]:
        g = -dC(*path[k]); g = g / np.linalg.norm(g) * 0.7
        ax[0].annotate("", path[k] + g, path[k], arrowprops=dict(arrowstyle="-|>", color="#FFD27F", lw=2))
    ax[0].text(path[0][0] + 0.15, path[0][1] + 0.2, "random start", color="white")
    ax[0].text(path[-1][0] + 0.2, path[-1][1] - 0.4, "tuned", color="red")
    ax[0].set_xlabel("knob 1 = weight w₁"); ax[0].set_ylabel("knob 2 = weight w₂")
    ax[0].set_title("Turning knobs = weights. Yellow arrow = −gradient:\nwhich way to turn BOTH knobs, and how much")
    a = ax[1]; a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10)
    rows = [("", "Radio", "Neural network"), ("knobs", "1", "13,002 (weights + biases)"),
            ("tuned for", "one station", "all 60,000 images at once"), ("how to tune", "listen, adjust", "gradient: all knobs at once"),
            ("brute force", "easy", "10^13002 settings: impossible"), ("the sound", "what you hear", "activations (not knobs!)")]
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            a.text([0.1, 3.0, 5.6][j], 9 - i * 1.4, t, fontsize=10, weight="bold" if i == 0 or j == 0 else "normal")
    a.set_title("Where the radio analogy holds and where it breaks")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "knobs_gradient.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    roofline()
    lidar()
    mac_per_layer()
    systolic()
    weighted_vote()
    knobs_gradient()
