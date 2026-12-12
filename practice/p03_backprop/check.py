"""Checker for P03. Run from the repo root:  .venv/bin/python practice/p03_backprop/check.py"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exercise as ex  # noqa: E402
from common_data import load_mnist  # noqa: E402

passed, total = 0, 0
state = {}


def test(name, fn, hint):
    global passed, total
    total += 1
    try:
        fn(); passed += 1; print(f"  PASS  {name}")
    except NotImplementedError:
        print(f"  TODO  {name}  (not written yet)")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  {name}\n        {type(e).__name__}: {e}\n        hint: {hint}")


def t_sigprime():
    z = np.array([-2.0, 0.0, 3.0]); eps = 1e-6
    num = (ex.sigmoid(z + eps) - ex.sigmoid(z - eps)) / (2 * eps)
    assert np.allclose(ex.sigmoid_prime(z), num, atol=1e-8), f"got {ex.sigmoid_prime(z)}, expected {num}"
    assert abs(ex.sigmoid_prime(0.0) - 0.25) < 1e-12, "sigma'(0) must be 0.25 (its maximum)"


def t_forward():
    Ws, bs = ex.init_params([784, 16, 16, 10])
    X = np.random.default_rng(1).random((784, 5))
    zs, acts = ex.forward(X, Ws, bs)
    assert len(zs) == 3 and len(acts) == 4, f"expected 3 z's and 4 activations (incl. X), got {len(zs)}, {len(acts)}"
    assert acts[0] is X or np.array_equal(acts[0], X), "activations[0] must be the input X"
    assert [a.shape for a in acts] == [(784, 5), (16, 5), (16, 5), (10, 5)], f"shapes {[a.shape for a in acts]}"
    assert np.allclose(acts[1], ex.sigmoid(Ws[0] @ X + bs[0])), "a1 should be sigmoid(W1 @ X + b1)"


def t_backward():
    rng = np.random.default_rng(3)
    Ws, bs = ex.init_params([20, 7, 5, 4], seed=3)
    bs = [rng.normal(size=b.shape) for b in bs]
    X = rng.random((20, 6)); Y = np.eye(4)[rng.integers(0, 4, 6)].T
    dWs, dbs = ex.backward(X, Y, Ws, bs)
    assert [d.shape for d in dWs] == [W.shape for W in Ws], "dWs shapes must match Ws"
    assert [d.shape for d in dbs] == [b.shape for b in bs], "dbs shapes must match bs (column vectors!)"
    eps, worst = 1e-6, 0.0
    for params, grads in [(Ws, dWs), (bs, dbs)]:
        for P, G in zip(params, grads):
            for _ in range(5):
                idx = tuple(rng.integers(0, s) for s in P.shape)
                old = P[idx]
                P[idx] = old + eps; cp = ex.cost(X, Y, Ws, bs)
                P[idx] = old - eps; cm = ex.cost(X, Y, Ws, bs)
                P[idx] = old
                num = (cp - cm) / (2 * eps)
                worst = max(worst, abs(num - G[idx]) / max(1e-10, abs(num) + abs(G[idx])))
    assert worst < 1e-5, f"backprop disagrees with finite differences: worst relative error {worst:.1e}"
    print(f"        worst relative error vs finite differences: {worst:.1e}")


def t_train():
    X, Y, y, Xt, Yt, yt = load_mnist()
    Ws, bs = ex.init_params([784, 16, 16, 10])
    t = time.perf_counter()
    Ws, bs = ex.sgd_train(X, Y, Ws, bs, epochs=3)
    acc = 100 * np.mean(ex.forward(Xt, Ws, bs)[1][-1].argmax(0) == yt)
    print(f"        trained 3 epochs in {time.perf_counter() - t:.0f} s -> test accuracy {acc:.2f}%")
    assert acc >= 90, f"test accuracy {acc:.2f}% is below 90%: check the update sign, the learning rate and shuffling"
    np.savez(os.path.join(HERE, "my_network.npz"), *Ws, *bs)
    print("        saved practice/p03_backprop/my_network.npz  -> ready for P04 (inference in C)")


print("P03 - backpropagation")
test("sigmoid_prime", t_sigprime, "sigmoid(z) * (1 - sigmoid(z))")
test("forward (batch)", t_forward, "loop over layers; z = W @ a + b (b broadcasts over the columns); keep both lists")
test("backward vs finite differences", t_backward, "follow the four equations in the docstring; loop layers from last to first")
test("SGD training on MNIST (>= 90%)", t_train, "rng.permutation for shuffling; X[:, idx] picks a mini-batch")
print(f"\n{passed}/{total} passed" + ("  -> P03 complete! Move on to P04 (C)." if passed == total else ""))
