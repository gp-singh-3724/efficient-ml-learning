# 00 · Foundations 1: 3Blue1Brown "Neural networks"

> **Goal:** understand what a neural network computes, how it learns (gradient descent) and the exact mathematics of
> backpropagation. Then prove it by running the same network, written from scratch in NumPy.

**Series:** [3Blue1Brown, "Neural networks" playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
(each lesson also has a written version on [3blue1brown.com](https://www.3blue1brown.com/lessons/gradient-descent/)).

**Companion code:** [`code/nn_from_scratch.py`](code/nn_from_scratch.py). It builds the exact network from the videos
(784 → 16 → 16 → 10, sigmoid, squared-error cost) in NumPy, with **no** deep-learning library. Run it from the repo root:

```bash
.venv/bin/python 00-foundations/01-3b1b-neural-networks/code/nn_from_scratch.py     # ~1 min
```

## How to study each chapter
1. Watch the video once without stopping.
2. Re-watch with this page open; copy the key equations by hand on paper.
3. Read the matching function in the code and run it.
4. Answer the check questions in your own words. We discuss them, then I write up the notes and push.

---

## Chapter 1: But what is a neural network?
**Video:** https://www.youtube.com/watch?v=aircAruvnKk (~19 min)

**Focus on:**
- A neuron holds **a number between 0 and 1** (its *activation*). Input layer: 784 neurons = 28×28 pixel brightness values.
- Each neuron in the next layer computes a **weighted sum** of the previous layer, adds a **bias**, and squashes the result:

$$
a^{(1)} = \sigma\!\left(W^{(1)} a^{(0)} + b^{(1)}\right), \qquad \sigma(z) = \frac{1}{1+e^{-z}}
$$

- Row $j$ of $W$ = the weights *into* neuron $j$. One matrix-vector product computes a whole layer at once.
  (Each weight times input is one [MAC](../../FAQ.md#q-what-is-a-mac-is-it-a-good-metric-to-measure).)
- **The whole network is just a function** with 13,002 knobs (weights + biases): 784 numbers in, 10 numbers out.
- The *hope*: layer 1 detects edges, layer 2 detects loops and lines, and the output layer detects digits.

**Code:** `Network.__init__`, `Network.forward`. Check that the program prints **13,002** parameters.

**Check questions:**
1. Count the 13,002 parameters yourself: how many weights and biases between each pair of layers?
2. What is the bias *for*? What would a neuron with a large negative bias do?
3. Why squash with a sigmoid? What would the network be if there were **no** squashing function at all? (hint: compose linear functions)
4. Modern networks use ReLU, $\max(0, z)$, instead of the sigmoid. The video mentions why. What is the reason?

---

## Chapter 2: Gradient descent, how neural networks learn
**Video / lesson:** https://www.3blue1brown.com/lessons/gradient-descent/

**Focus on:**
- The **cost** of one image = how wrong the 10 outputs are: $C_0 = \sum_{j=0}^{9}\left(a^{(L)}_j - y_j\right)^2$.
  The total cost $C$ = the average over all training images.
- $C$ is a function of all 13,002 parameters. Learning means **finding parameters that make $C$ small**.
- The gradient $\nabla C$ points uphill; step the other way:

$$
w \leftarrow w - \eta\, \frac{\partial C}{\partial w} \qquad (\eta = \text{learning rate})
$$

- Each component of $-\nabla C$ tells you **how sensitive** the cost is to that knob: which changes give the most bang for the buck.
- **Look at the analysis part** (the hidden neurons do *not* actually learn neat edges). Compare with our figure below.

**Code:** `Network.cost`, the update line inside `train()`.

**Check questions:**
5. Why do we square the differences instead of just adding them?
6. What happens if the learning rate $\eta$ is too large? Too small?
7. Why is it important that the cost function is *smooth* (and the activations continuous rather than on/off)?

---

## Chapter 3: Backpropagation, intuitively
**Video / lesson:** https://www.3blue1brown.com/lessons/backpropagation/

**Focus on:**
- For one training image, ask: "how should *each* output neuron change?" Then push those wishes **backwards**:
  every output neuron requests changes to the weights and activations of the layer before it.
- There are three ways to raise a neuron's activation: increase its **bias**, increase its **weights** (most effective from the
  brightest inputs: *"neurons that fire together wire together"*), or change the **previous activations**.
- Average the requested changes over all images to get the gradient.
- **Stochastic gradient descent:** use a random **mini-batch** (e.g. 32 images) per step instead of all 60,000. It is a
  noisier but far cheaper estimate of the gradient, "a drunk man stumbling quickly downhill instead of a careful
  hiker".

**Code:** the mini-batch loop in `train()` (`batch=32`).

**Check questions:**
8. Why is the change to a weight proportional to the activation of the neuron it comes from?
9. Why use mini-batches instead of the full gradient? What do we lose?

---

## Chapter 4: Backpropagation calculus (the core maths)
**Video:** https://www.youtube.com/watch?v=tIeHLnjs5U8 (~10 min)

**Focus on:** the chain rule along one chain of single neurons, then generalised with indices.
For the last layer, with $z^{(L)} = w^{(L)}a^{(L-1)} + b^{(L)}$, $a^{(L)} = \sigma(z^{(L)})$ and $C_0 = (a^{(L)} - y)^2$:

$$
\frac{\partial C_0}{\partial w^{(L)}}
= \underbrace{\frac{\partial z^{(L)}}{\partial w^{(L)}}}_{a^{(L-1)}}
\;\underbrace{\frac{\partial a^{(L)}}{\partial z^{(L)}}}_{\sigma'(z^{(L)})}
\;\underbrace{\frac{\partial C_0}{\partial a^{(L)}}}_{2(a^{(L)} - y)}
$$

Bias: the same, but $\partial z / \partial b = 1$. **Previous activation:** the same, but $\partial z / \partial a^{(L-1)} = w^{(L)}$.
This is the term that lets the error flow *backwards* into the earlier layers. With many neurons, a neuron in layer
$L{-}1$ influences the cost through *every* neuron of layer $L$, so **sum over the paths**:

$$
\frac{\partial C_0}{\partial a^{(L-1)}_k} = \sum_{j} w^{(L)}_{jk}\,\sigma'\!\left(z^{(L)}_j\right) 2\left(a^{(L)}_j - y_j\right)
$$

In matrix form (exactly what `backward()` implements), define $\delta^{(L)} = \partial C_0 / \partial z^{(L)}$:

$$
\delta^{(L)} = 2(a^{(L)} - y)\odot\sigma'(z^{(L)}),\qquad
\delta^{(l)} = \left(W^{(l+1)}\right)^{\!\top}\delta^{(l+1)}\odot\sigma'(z^{(l)}),\qquad
\frac{\partial C_0}{\partial W^{(l)}} = \delta^{(l)}\left(a^{(l-1)}\right)^{\!\top}
$$

**Code:** `Network.backward`, then `gradient_check()`, which **proves** the formulas. It nudges a weight by
$\pm\varepsilon$, measures how the cost changes, and compares with backprop.

**Check questions:**
10. Derive $\partial C_0 / \partial b^{(L)}$ yourself.
11. Why does $\partial C_0/\partial a^{(L-1)}$ need a **sum**, while $\partial C_0/\partial w^{(L)}_{jk}$ does not?
12. $\sigma'(z) = \sigma(z)(1-\sigma(z)) \le 0.25$. What happens to $\delta$ after passing back through 20 sigmoid layers?
    (This is the *vanishing gradient* problem.)
13. Why is backprop *efficient*? Compare with computing all 13,002 derivatives by nudging each weight one at a time.

---

## Results from the companion code (measured)

| | Value |
|---|---|
| Parameters | **13,002** (matches the video) |
| Untrained network | cost 3.05, accuracy 9.7% (= random guessing) |
| Gradient check, backprop vs finite differences | worst relative error **2.1 × 10⁻⁸**: backprop is correct |
| After 10 epochs of SGD (batch 32, $\eta = 3$) | **94.4% test accuracy** (the video quotes ~96% after tweaks) |

![learning curve](figures/learning_curve.png)

**What the first-layer neurons actually look for.** The video *hoped* for edges and loops. The reality matches the
video's own analysis: mostly blurry blobs. The network found a solution that works, not one that is human-readable.

![first layer weights](figures/first_layer_weights.png)

**Outputs**, and the surprise from Chapter 2: pure random noise is classified as "8" with 95% confidence, because the
network was only ever trained to choose between 10 digits.

![predictions](figures/predictions.png)

---

## My notes (written after we discuss each chapter)
- Chapter 1: *pending*
- Chapter 2: *pending*
- Chapter 3: *pending*
- Chapter 4: *pending*

**Next in the series** (same playlist): Chapters 5–7 on transformers and attention, the maths behind LLMs.
