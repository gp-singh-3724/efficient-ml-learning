"""Figures used in FAQ.md.

  faq/figures/roofline.png   the roofline model, with the layers of our SmallCNN placed on it
  faq/figures/quantum_logreg.png   logistic regression vs a 2-qubit variational classifier (simulated)
  faq/figures/quantum_terms.png    one qubit: rotation, <Z> and the Born rule; shots; the parameter-shift rule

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



# ---------- logistic regression vs a 2-qubit variational classifier (exact state-vector simulation) ----------
def _toy(m=400, seed=0):
    """Same two clouds as deep-learning-foundations/practice/p02c_logistic_regression/datasets.py (standardized)."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal([-1.0, -0.5], 0.8, (m // 2, 2)), rng.normal([1.2, 1.0], 0.8, (m // 2, 2))]).T
    Y = np.hstack([np.zeros(m // 2), np.ones(m // 2)])
    p = rng.permutation(m); X, Y = X[:, p], Y[p]; n = int(0.8 * m)
    mu, sd = X[:, :n].mean(1, keepdims=True), X[:, :n].std(1, keepdims=True)
    X = (X - mu) / sd
    return X[:, :n], Y[:n], X[:, n:], Y[n:]


def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]])


_CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], float)
_Z1 = np.diag([1.0, -1.0, 1.0, -1.0])                     # Pauli-Z on qubit 1


def _expz(x, th):
    """<Z on qubit 1> after  RY(x1)⊗RY(x2) → RY(θ0)⊗RY(θ1) → CNOT → I⊗RY(θ2), starting from |00>."""
    psi = np.zeros(4); psi[0] = 1.0
    psi = np.kron(_ry(x[0]), _ry(x[1])) @ psi             # data encoding: feature = rotation angle
    psi = np.kron(_ry(th[0]), _ry(th[1])) @ psi           # trainable rotations
    psi = _CNOT @ psi                                     # entangle
    psi = np.kron(np.eye(2), _ry(th[2])) @ psi
    return psi @ _Z1 @ psi


def _qprob(X, th):                                        # P(qubit 1 reads 1) = (1 - <Z>)/2  (Born rule)
    E = np.pi / 2 + X * np.pi / 4                         # scale standardized features into angles
    return np.array([(1 - _expz(x, th)) / 2 for x in E.T])


def _qgrad(X, Y, th):
    """BCE gradient; d<Z>/dθk from the PARAMETER-SHIFT rule: (<Z>(θk+π/2) - <Z>(θk-π/2)) / 2."""
    E = np.pi / 2 + X * np.pi / 4; p = _qprob(X, th); dLdp = (p - Y) / (p * (1 - p)) / len(Y); g = np.zeros(3)
    for k in range(3):
        tp, tm = th.copy(), th.copy(); tp[k] += np.pi / 2; tm[k] -= np.pi / 2
        dE = np.array([(_expz(x, tp) - _expz(x, tm)) / 2 for x in E.T])
        g[k] = np.sum(dLdp * (-dE / 2))
    return g


def quantum_logreg():
    Xtr, Ytr, Xte, Yte = _toy()
    w, b = np.zeros(2), 0.0                                # classical logistic regression: 3 parameters
    for _ in range(500):
        a = 1 / (1 + np.exp(-(w @ Xtr + b))); w -= 0.5 * Xtr @ (a - Ytr) / len(Ytr); b -= 0.5 * np.mean(a - Ytr)
    acc_c = 100 * np.mean(((w @ Xte + b) > 0) == Yte)
    th = np.random.default_rng(0).normal(0, 0.1, 3)        # quantum classifier: 3 angles
    for _ in range(300):
        th -= 0.5 * _qgrad(Xtr, Ytr, th)
    pt = _qprob(Xte, th); acc_q = 100 * np.mean((pt > 0.5) == Yte)
    rng = np.random.default_rng(1); shots = [1, 3, 10, 30, 100, 300, 1000, 3000]
    acc_s = [np.mean([100 * np.mean((rng.binomial(s, pt) / s > 0.5) == Yte) for _ in range(200)]) for s in shots]

    g1, g2 = np.meshgrid(np.linspace(-3.7, 3.7, 120), np.linspace(-3.7, 3.7, 120))
    G = np.vstack([g1.ravel(), g2.ravel()])
    Pc = (1 / (1 + np.exp(-(w @ G + b)))).reshape(g1.shape); Pq = _qprob(G, th).reshape(g1.shape)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for a, P, t in [(ax[0], Pc, f"Classical logistic regression\np = σ(w·x + b), 3 parameters: test {acc_c:.1f}%"),
                    (ax[1], Pq, f"2-qubit variational classifier (simulated)\np = (1 − ⟨Z⟩)/2, 3 angles: test {acc_q:.1f}%")]:
        cs = a.contourf(g1, g2, P, levels=20, cmap="RdBu_r", alpha=0.6, vmin=0, vmax=1)
        a.contour(g1, g2, P, levels=[0.5], colors="k", linewidths=2)
        a.scatter(Xtr[0], Xtr[1], c=Ytr, cmap="RdBu_r", edgecolor="k", s=12)
        a.set_title(t, fontsize=10); a.set_xlabel("x1 (standardized)"); a.set_ylabel("x2 (standardized)")
    fig.colorbar(cs, ax=ax[1], label="P(y = 1)")
    ax[1].text(-3.6, -3.55, "RY(x₁)⊗RY(x₂) → RY(θ₀)⊗RY(θ₁) → CNOT → RY(θ₂) → measure", fontsize=8,
               bbox=dict(fc="white", alpha=0.85))
    ax[2].semilogx(shots, acc_s, "o-", label="quantum, finite shots (mean of 200 runs)")
    ax[2].axhline(acc_q, ls="--", color="C0", label=f"quantum, exact probability ({acc_q:.1f}%)")
    ax[2].axhline(acc_c, ls=":", color="k", label=f"classical, one pass ({acc_c:.1f}%)")
    ax[2].set_xlabel("shots (circuit repetitions) per prediction"); ax[2].set_ylabel("test accuracy (%)")
    ax[2].set_title("A quantum prediction is an ESTIMATE:\nnoise in p ~ 1/√shots", fontsize=10); ax[2].legend(fontsize=8)
    fig.suptitle("Same task, same loss (cross-entropy), same 3 parameters: what changes is how p is computed and differentiated")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "quantum_logreg.png"), dpi=130); plt.close(fig)
    print(f"quantum_logreg: classical {acc_c:.2f}%  quantum {acc_q:.2f}%  theta {np.round(th, 3)}  "
          f"shots->acc {dict(zip(shots, np.round(acc_s, 1)))}")



def quantum_terms():
    """One qubit, x = 1.0 (data angle), θ = 0.5 (trainable angle): the words of quantum ML on one picture."""
    x, th = 1.0, 0.5
    ang = x + th                                           # RY angles add up on one qubit
    ez = np.cos(ang); p = (1 - ez) / 2
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    a = ax[0]; t = np.linspace(0, 2 * np.pi, 300)
    a.plot(np.sin(t), np.cos(t), color="0.7")
    a.annotate("", (np.sin(x), np.cos(x)), (0, 0), arrowprops=dict(arrowstyle="-|>", color="C2", lw=1.5, ls="--"))
    a.annotate("", (np.sin(ang), np.cos(ang)), (0, 0), arrowprops=dict(arrowstyle="-|>", color="C3", lw=2.5))
    a.plot([np.sin(ang), 0], [ez, ez], "k:"); a.plot(0, ez, "ko")
    a.text(0.05, 1.08, "|0⟩  (⟨Z⟩ = +1)", fontsize=10); a.text(0.05, -1.17, "|1⟩  (⟨Z⟩ = −1)", fontsize=10)
    a.text(np.sin(x) + 0.03, np.cos(x) + 0.05, "after RY(x = 1.0)\n(data loaded)", color="C2", fontsize=9)
    a.text(np.sin(ang) + 0.05, np.cos(ang) - 0.25, "after RY(θ = 0.5)\n(trainable)", color="C3", fontsize=9)
    a.text(-1.35, -0.8, f"⟨Z⟩ = height of the dot = cos(1.5) = {ez:.3f}\np = (1 − ⟨Z⟩)/2 = {p:.3f}", fontsize=10)
    a.axvline(0, color="0.85", zorder=0); a.set_aspect("equal"); a.set_xlim(-1.4, 1.5); a.set_ylim(-1.3, 1.3)
    a.set_title("Qubit state as an arrow (RY keeps it on this circle).\n⟨Z⟩ = its height; the Born rule turns it into p", fontsize=10)
    a.set_xticks([]); a.set_yticks([])
    rng = np.random.default_rng(0)
    for S, c in [(10, "C0"), (100, "C1"), (1000, "C2")]:
        est = rng.binomial(S, p, 5000) / S
        ax[1].hist(est, bins=np.linspace(0, 1, 81), alpha=0.55, color=c, density=True,
                   label=f"S = {S:>4} shots: spread ±{np.sqrt(p * (1 - p) / S):.3f}")
    ax[1].axvline(p, color="k", ls="--", label=f"true p = {p:.3f}")
    ax[1].set_xlabel("estimated p = (number of 1s) / S"); ax[1].set_ylabel("how often (5,000 repeats)")
    ax[1].set_title("Shots: each run of the circuit gives ONE bit.\np is estimated by counting; error ~ 1/√S", fontsize=10)
    ax[1].legend(fontsize=8)
    T = np.linspace(-np.pi, 2 * np.pi, 400); f = lambda q: np.cos(x + q)
    b = ax[2]; b.plot(T, f(T), color="C0", label="⟨Z⟩ as a function of θ: cos(x + θ)")
    fp, fm = f(th + np.pi / 2), f(th - np.pi / 2); slope = (fp - fm) / 2
    b.plot([th + np.pi / 2, th - np.pi / 2], [fp, fm], "s", color="C1", ms=9, label="the two shifted runs, θ ± π/2")
    b.plot(th, f(th), "o", color="C3", ms=9)
    tt = np.linspace(th - 1, th + 1, 10); b.plot(tt, f(th) + slope * (tt - th), color="C3", lw=2,
                                                  label=f"slope = (f(θ+π/2) − f(θ−π/2))/2 = {slope:.3f}\n(exact: −sin(1.5) = {-np.sin(1.5):.3f})")
    b.axhline(0, color="0.85", zorder=0); b.set_xlabel("trainable angle θ"); b.set_ylabel("⟨Z⟩")
    b.set_title("Parameter shift: the curve is a sine wave, so two runs\nπ/2 either side give the EXACT slope", fontsize=10)
    b.set_ylim(-1.15, 2.0); b.legend(fontsize=8, loc="upper center")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "quantum_terms.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    roofline()
    lidar()
    mac_per_layer()
    systolic()
    quantum_logreg()
    quantum_terms()
