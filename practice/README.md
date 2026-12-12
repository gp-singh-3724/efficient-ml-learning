# Practice: write it yourself

Reading and watching is not enough; these exercises make me **write** every piece. Each one is a file with
`# TODO` gaps and a checker that tests my code and gives a hint when something is wrong.

**Rules**
1. Don't look at the reference code in `00-foundations/` until the checker passes.
2. Run every checker from the repo root.
3. When stuck, re-watch the chapter or ask; then write the answers in my own words.

| # | Exercise | Goes with | I write | Checker proves |
|---|---|---|---|---|
| P01 | [Neuron and layer](p01_neuron_and_layer/exercise.py) | 3B1B Ch 1 | sigmoid, one neuron, one layer as a matrix product, the full forward pass, parameter count, Xavier init | the FAQ's weighted-vote example gives 0.4378; 13,002 parameters; neurons start different |
| P02 | [Cost and gradient descent](p02_cost_and_gradient_descent/exercise.py) | 3B1B Ch 2 | one-hot targets, the cost function, a numerical gradient, gradient descent | descent reaches the minimum; draws **my** descent path for a good and a too-large learning rate |
| P02b | [Feel the slowness](p02_cost_and_gradient_descent/feel_the_slowness.py) | 3B1B Ch 2→3 | (given) uses my P02 code on the real network | one numerical gradient ≈ 28 s, so training would take ~38 h |
| P03 | [Backpropagation](p03_backprop/exercise.py) | 3B1B Ch 3–4 | batch forward, **backprop**, mini-batch SGD | gradients match finite differences; **≥ 90% on MNIST**; saves my network |
| P04 | [Inference in C](p04_inference_in_c/README.md) | embedded | the network in C: no malloc, fixed buffers | C output = Python output (to 1e-4); reports µs per inference, Flash and RAM |

```bash
.venv/bin/python practice/p01_neuron_and_layer/check.py
.venv/bin/python practice/p02_cost_and_gradient_descent/check.py
.venv/bin/python practice/p02_cost_and_gradient_descent/feel_the_slowness.py
.venv/bin/python practice/p03_backprop/check.py
.venv/bin/python practice/p04_inference_in_c/export_weights.py && make -C practice/p04_inference_in_c run
```

**Coming next** (added as I reach those chapters): P05 my own controlled experiments (learning rate, width,
initialisation: one change at a time); P06 prune my own network and run the sparse version in C; P07 int8
quantization in C.

## My progress
- [ ] P01
- [ ] P02 (+ P02b)
- [ ] P03
- [ ] P04
