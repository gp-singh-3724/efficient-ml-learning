"""Checker for P01. Run from the repo root:  .venv/bin/python practice/p01_neuron_and_layer/check.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exercise as ex  # noqa: E402

passed, total = 0, 0


def test(name, fn, hint):
    global passed, total
    total += 1
    try:
        fn()
        passed += 1
        print(f"  PASS  {name}")
    except NotImplementedError:
        print(f"  TODO  {name}  (not written yet)")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  {name}\n        {type(e).__name__}: {e}\n        hint: {hint}")


def t_sigmoid():
    assert abs(ex.sigmoid(0) - 0.5) < 1e-9, f"sigmoid(0) should be 0.5, got {ex.sigmoid(0)}"
    assert abs(ex.sigmoid(2.0) - 0.8807970779778823) < 1e-9, "sigmoid(2) should be 0.8808"
    out = ex.sigmoid(np.array([-100.0, 0.0, 100.0]))
    assert out.shape == (3,), "must work element-wise on arrays"
    assert out[0] < 1e-6 and out[2] > 1 - 1e-6, "sigmoid(-100) ~ 0 and sigmoid(100) ~ 1"


def t_neuron():
    # the "weighted vote" example from the FAQ diagram: answer 0.44
    a = np.array([0.9, 0.1, 0.8, 0.6]); w = np.array([2.0, 1.5, -2.5, 0.5])
    out = ex.neuron(a, w, -0.5)
    assert abs(out - 0.4378234991142019) < 1e-9, f"expected 0.4378 (z = -0.25), got {out}"


def t_layer():
    rng = np.random.default_rng(1)
    a = rng.random(5); W = rng.normal(size=(3, 5)); b = rng.normal(size=3)
    out = ex.layer(a, W, b)
    assert np.shape(out) == (3,), f"output shape should be (3,), got {np.shape(out)}"
    for j in range(3):
        assert abs(out[j] - ex.neuron(a, W[j], b[j])) < 1e-12, f"neuron {j} of the layer disagrees with neuron()"


def t_count():
    assert ex.count_params([784, 16, 16, 10]) == 13002, f"got {ex.count_params([784, 16, 16, 10])}"
    assert ex.count_params([2, 3, 1]) == 13, "2*3+3 + 3*1+1 = 13"


def t_init():
    Ws, bs = ex.init_params([784, 16, 16, 10])
    assert [W.shape for W in Ws] == [(16, 784), (16, 16), (10, 16)], f"shapes {[W.shape for W in Ws]}"
    assert [b.shape for b in bs] == [(16,), (16,), (10,)], f"bias shapes {[b.shape for b in bs]}"
    assert all(np.all(b == 0) for b in bs), "biases should start at 0"
    s = Ws[0].std()
    assert 0.8 / 28 < s < 1.2 / 28, f"layer-1 weight std should be ~1/sqrt(784) = 0.0357, got {s:.4f}"
    assert not np.allclose(Ws[0][0], Ws[0][1]), "neurons must start DIFFERENT (symmetry breaking)"


def t_forward():
    Ws, bs = ex.init_params([784, 16, 16, 10])
    x = np.random.default_rng(2).random(784)
    out = ex.forward(x, Ws, bs)
    assert np.shape(out) == (10,), f"output should have 10 numbers, got shape {np.shape(out)}"
    assert np.all((out > 0) & (out < 1)), "sigmoid outputs must be between 0 and 1"
    h = x
    for W, b in zip(Ws, bs):
        h = ex.layer(h, W, b)
    assert np.allclose(out, h), "forward() should equal applying layer() three times"


print("P01 - neuron and layer")
test("sigmoid", t_sigmoid, "1 / (1 + np.exp(-z)) works for numbers and arrays")
test("neuron", t_neuron, "np.dot(w, a) + b, then sigmoid")
test("layer", t_layer, "W @ a + b, then sigmoid: one line, no loop")
test("count_params", t_count, "for each pair of consecutive sizes (m, n): m*n weights + n biases")
test("init_params", t_init, "rng.normal(0, 1, (n, m)) / np.sqrt(m)")
test("forward", t_forward, "loop over zip(Ws, bs), h = layer(h, W, b)")
print(f"\n{passed}/{total} passed" + ("  -> P01 complete! Move on to P02." if passed == total else ""))
