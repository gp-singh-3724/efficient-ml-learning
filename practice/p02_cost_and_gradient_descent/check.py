"""Checker for P02. Run from the repo root:  .venv/bin/python practice/p02_cost_and_gradient_descent/check.py"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exercise as ex  # noqa: E402

passed, total = 0, 0


def test(name, fn, hint):
    global passed, total
    total += 1
    try:
        fn(); passed += 1; print(f"  PASS  {name}")
    except NotImplementedError:
        print(f"  TODO  {name}  (not written yet)")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL  {name}\n        {type(e).__name__}: {e}\n        hint: {hint}")


def bowl(w):            # the "two knobs" landscape from the FAQ: minimum at (1, -0.5)
    return (w[0] - 1) ** 2 + 2.5 * (w[1] + 0.5) ** 2


def t_onehot():
    Y = ex.one_hot(np.array([3, 0, 9]))
    assert Y.shape == (10, 3), f"shape should be (10, 3), got {Y.shape}"
    assert Y[3, 0] == 1 and Y[0, 1] == 1 and Y[9, 2] == 1 and Y.sum() == 3


def t_cost():
    out = np.zeros((10, 2)); out[0, 0] = 1.0; Y = np.zeros((10, 2)); Y[0, 0] = 1.0; Y[1, 1] = 1.0
    c = ex.cost(out, Y)        # image 0 perfect (0), image 1 wrong by 1 in one place (1) -> mean 0.5
    assert abs(c - 0.5) < 1e-12, f"expected 0.5, got {c}"


def t_numgrad():
    w = np.array([3.0, 1.0]); w_copy = w.copy()
    g = ex.numerical_gradient(bowl, w)
    assert np.allclose(g, [4.0, 7.5], atol=1e-5), f"gradient at (3, 1) should be [4, 7.5], got {g}"
    assert np.array_equal(w, w_copy), "numerical_gradient must not change w"


def t_descent():
    path = ex.gradient_descent(bowl, np.array([-2.6, 2.4]), lr=0.1, steps=60)
    assert path.shape == (61, 2), f"path shape should be (61, 2), got {path.shape}"
    assert np.allclose(path[-1], [1, -0.5], atol=1e-3), f"should end near (1, -0.5), ended at {path[-1]}"
    big = ex.gradient_descent(bowl, np.array([-2.6, 2.4]), lr=0.45, steps=30)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a, b = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for axx, p, t in [(ax[0], path, "lr = 0.1: smooth descent"), (ax[1], big, "lr = 0.45 > 2/5: zig-zags and DIVERGES")]:
        axx.contourf(a, b, (a - 1) ** 2 + 2.5 * (b + 0.5) ** 2, levels=30, cmap="viridis")
        axx.plot(p[:, 0], p[:, 1], "w.-"); axx.plot(1, -0.5, "r*", ms=14); axx.set_title(t)
        axx.set_xlim(-3, 3); axx.set_ylim(-3, 3); axx.set_xlabel("w1"); axx.set_ylabel("w2")
    fig.suptitle("YOUR gradient descent on the two-knob cost", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "my_descent.png"), dpi=120); plt.close(fig)
    print("        -> drew practice/p02_cost_and_gradient_descent/my_descent.png  (open it!)")


print("P02 - cost and gradient descent")
test("one_hot", t_onehot, "np.eye(n_classes)[labels].T")
test("cost", t_cost, "np.mean(np.sum((outputs - Y) ** 2, axis=0))")
test("numerical_gradient", t_numgrad, "loop over i; copy w, add/subtract eps at index i; central difference")
test("gradient_descent", t_descent, "store w in a list each step; w = w - lr * numerical_gradient(f, w)")
print(f"\n{passed}/{total} passed" + ("  -> P02 complete! Now run feel_the_slowness.py, then P03." if passed == total else ""))
