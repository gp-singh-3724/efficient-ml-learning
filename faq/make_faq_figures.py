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


if __name__ == "__main__":
    roofline()
    lidar()
