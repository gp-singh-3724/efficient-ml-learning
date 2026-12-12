"""The exact network from 3Blue1Brown's "Neural networks" series, built from scratch in NumPy.

    784 inputs (28x28 pixels) -> 16 -> 16 -> 10 outputs, sigmoid everywhere      = 13,002 parameters

Notation follows the videos:
    z^(L) = W^(L) a^(L-1) + b^(L)        a^(L) = sigma(z^(L))
    cost for one image  C0 = sum_j (a_j^(L) - y_j)^2       total cost C = average of C0 over images

Sections map to chapters:
    Ch 1  forward()                       what the network computes
    Ch 2  train() / sgd step              gradient descent on the cost
    Ch 3  mini-batches                    stochastic gradient descent
    Ch 4  backward()                      backpropagation = the chain rule, layer by layer
          gradient_check()                proof that backward() is correct (compare with finite differences)

Run from the repo root:  .venv/bin/python 00-foundations/01-3b1b-neural-networks/code/nn_from_scratch.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets          # only used to download MNIST; everything else is NumPy

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(HERE, "figures")
DATA = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data")
rng = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# Data: MNIST handwritten digits, as in the videos
# ---------------------------------------------------------------------------
def load_mnist():
    tr = datasets.MNIST(DATA, train=True, download=True)
    te = datasets.MNIST(DATA, train=False, download=True)
    X = tr.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0      # pixel brightness 0..1
    Xt = te.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    Y = np.eye(10, dtype=np.float32)[tr.targets.numpy()]                 # one-hot: digit 3 -> [0,0,0,1,0,...]
    return X, Y, Xt, te.targets.numpy()


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):                     # d sigma / dz = sigma(z) (1 - sigma(z))
    s = sigmoid(z)
    return s * (1 - s)


# ---------------------------------------------------------------------------
# The network
# ---------------------------------------------------------------------------
class Network:
    def __init__(self, sizes=(784, 16, 16, 10)):
        self.sizes = sizes
        # W^(L) has shape (neurons in L, neurons in L-1): row j = the weights INTO neuron j
        self.W = [rng.normal(0, 1, (n, m)) / np.sqrt(m) for m, n in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros((n, 1)) for n in sizes[1:]]

    def n_params(self):
        return sum(w.size for w in self.W) + sum(b.size for b in self.b)

    # ---- Chapter 1: what the network computes -----------------------------
    def forward(self, X):
        """X: (784, batch). Returns all z's and a's (needed later by backprop)."""
        a, zs, activations = X, [], [X]
        for W, b in zip(self.W, self.b):
            z = W @ a + b                  # weighted sum + bias
            a = sigmoid(z)                 # squish into 0..1
            zs.append(z); activations.append(a)
        return zs, activations

    def cost(self, X, Y):
        a = self.forward(X)[1][-1]
        return np.mean(np.sum((a - Y) ** 2, axis=0))        # average over images of C0

    # ---- Chapter 4: backpropagation ----------------------------------------
    def backward(self, X, Y):
        """Gradient of the average cost w.r.t. every weight and bias.

        Output layer:   dC0/da^(L) = 2 (a^(L) - y)
                        delta^(L)  = dC0/dz^(L) = 2 (a^(L) - y) * sigma'(z^(L))
        Earlier layer:  delta^(L-1) = (W^(L))^T delta^(L) * sigma'(z^(L-1))
                        ("add up the chain-rule paths through every neuron of the next layer")
        Then:           dC0/dW^(L) = delta^(L) (a^(L-1))^T      dC0/db^(L) = delta^(L)
        """
        zs, acts = self.forward(X)
        n = X.shape[1]
        dW, db = [None] * len(self.W), [None] * len(self.b)
        delta = 2 * (acts[-1] - Y) * sigmoid_prime(zs[-1])
        for L in range(len(self.W) - 1, -1, -1):
            dW[L] = delta @ acts[L].T / n                  # average over the batch
            db[L] = delta.mean(axis=1, keepdims=True)
            if L > 0:
                delta = (self.W[L].T @ delta) * sigmoid_prime(zs[L - 1])
        return dW, db

    def predict(self, X):
        return self.forward(X)[1][-1].argmax(axis=0)


# ---------------------------------------------------------------------------
# Proof that backprop is right: compare with (C(w+eps) - C(w-eps)) / 2eps
# ---------------------------------------------------------------------------
def gradient_check(net, X, Y, n_checks=8, eps=1e-5):
    dW, _ = net.backward(X, Y)
    print("Gradient check (backprop vs finite differences, 8 random weights):")
    worst = 0.0
    for _ in range(n_checks):
        L = rng.integers(len(net.W)); i = rng.integers(net.W[L].shape[0]); j = rng.integers(net.W[L].shape[1])
        old = net.W[L][i, j]
        net.W[L][i, j] = old + eps; cp = net.cost(X, Y)
        net.W[L][i, j] = old - eps; cm = net.cost(X, Y)
        net.W[L][i, j] = old
        num = (cp - cm) / (2 * eps)
        rel = abs(num - dW[L][i, j]) / max(1e-12, abs(num) + abs(dW[L][i, j]))
        worst = max(worst, rel)
        print(f"  W^({L + 1})[{i:2d},{j:3d}]: backprop {dW[L][i, j]:+.8f}   numerical {num:+.8f}   rel. error {rel:.1e}")
    print(f"  worst relative error {worst:.1e}  ->  {'CORRECT' if worst < 1e-5 else 'BUG!'}")


# ---------------------------------------------------------------------------
# Chapters 2 + 3: gradient descent with mini-batches (stochastic gradient descent)
# ---------------------------------------------------------------------------
def train(net, X, Y, Xt, yt, epochs=10, batch=32, lr=3.0):
    history = []
    for ep in range(epochs):
        order = rng.permutation(X.shape[0])                 # shuffle, then cut into mini-batches
        for k in range(0, len(order), batch):
            idx = order[k:k + batch]
            dW, db = net.backward(X[idx].T, Y[idx].T)
            for L in range(len(net.W)):                     # one step downhill: w <- w - lr * dC/dw
                net.W[L] -= lr * dW[L]
                net.b[L] -= lr * db[L]
        c = net.cost(X[:10000].T, Y[:10000].T)
        acc = 100 * np.mean(net.predict(Xt.T) == yt)
        history.append((c, acc))
        print(f"  epoch {ep + 1:2d}: cost {c:.4f}   test accuracy {acc:.2f}%")
    return history


def main():
    X, Y, Xt, yt = load_mnist()
    net = Network()
    print(f"Network {net.sizes}: {net.n_params():,} weights and biases (3Blue1Brown: 13,002)")
    a_untrained = net.forward(Xt[:1].T)[1][-1].ravel()
    print(f"Untrained output for the first test image (a {yt[0]}): {np.round(a_untrained, 2)}  -> garbage")
    print(f"Untrained cost: {net.cost(X[:10000].T, Y[:10000].T):.3f}   accuracy "
          f"{100 * np.mean(net.predict(Xt.T) == yt):.1f}% (random guessing = 10%)\n")

    gradient_check(net, X[:50].T, Y[:50].T)
    print("\nTraining with mini-batch stochastic gradient descent:")
    hist = train(net, X, Y, Xt, yt)

    # ---- figure 1: learning curve ------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(range(1, len(hist) + 1), [h[0] for h in hist], "o-"); ax[0].set_title("Cost going downhill (Ch 2)")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("average cost C")
    ax[1].plot(range(1, len(hist) + 1), [h[1] for h in hist], "o-", color="#55A868")
    ax[1].set_title("Test accuracy"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("%")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "learning_curve.png"), dpi=130); plt.close(fig)

    # ---- figure 2: what do the 16 first-layer neurons look for? -------------
    fig, axes = plt.subplots(2, 8, figsize=(13, 3.6))
    for k, ax in enumerate(axes.ravel()):
        w = net.W[0][k].reshape(28, 28); m = np.abs(w).max()
        ax.imshow(w, cmap="bwr", vmin=-m, vmax=m); ax.axis("off"); ax.set_title(f"neuron {k}", fontsize=8)
    fig.suptitle("Weights INTO each of the 16 first-hidden-layer neurons, drawn as 28×28 images "
                 "(red = positive, blue = negative).\nThe video hoped for clean edges and loops; "
                 "the reality is blurry blobs: the network found its own solution.", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "first_layer_weights.png"), dpi=130); plt.close(fig)

    # ---- figure 3: predictions, and what happens with pure noise ------------
    noise = rng.random((784, 1))
    a_noise = net.forward(noise)[1][-1].ravel()
    fig, axes = plt.subplots(2, 6, figsize=(13, 4.4))
    for k in range(5):
        a = net.forward(Xt[k:k + 1].T)[1][-1].ravel()
        axes[0, k].imshow(Xt[k].reshape(28, 28), cmap="gray"); axes[0, k].axis("off")
        axes[0, k].set_title(f"true {yt[k]}, predicted {a.argmax()}", fontsize=9)
        axes[1, k].bar(range(10), a, color="#4C72B0"); axes[1, k].set_xticks(range(10)); axes[1, k].set_ylim(0, 1)
    axes[0, 5].imshow(noise.reshape(28, 28), cmap="gray"); axes[0, 5].axis("off")
    axes[0, 5].set_title(f"random noise → says {a_noise.argmax()}!", fontsize=9, color="#C44E52")
    axes[1, 5].bar(range(10), a_noise, color="#C44E52"); axes[1, 5].set_xticks(range(10)); axes[1, 5].set_ylim(0, 1)
    axes[1, 0].set_ylabel("output activations a^(L)")
    fig.suptitle("Output layer = 10 numbers, one per digit; the brightest is the answer.  "
                 "Right: the network was never taught 'I don't know'.", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "predictions.png"), dpi=130); plt.close(fig)
    print(f"\nPure random noise -> output {np.round(a_noise, 2)}: the network still picks a digit.")


if __name__ == "__main__":
    main()
