# 02 · Quantization

> **One line:** store and compute a network's numbers with fewer bits: int8 instead of float32 (4× smaller,
> integer arithmetic ~20× cheaper in energy), or fewer still. Every number snaps to the nearest point of a small
> grid; the craft is choosing that grid so the network barely notices, and retraining when it does.

**Before this chapter:** [deep-learning-foundations 00d · Number representation](https://github.com/gp-singh-3724/deep-learning-foundations/tree/main/00d-number-representation)
(two's complement, fixed point, floats, bit flips). Quantization is fixed point with a scale you choose.

**Contents**
1. [Intuition](#1-intuition)
2. [The maths: uniform quantization and its error](#2-the-maths-uniform-quantization-and-its-error)
3. [Design choices: symmetric or asymmetric, per-tensor or per-channel](#3-design-choices)
4. [Calibration: choosing the range (clipping vs rounding)](#4-calibration-choosing-the-range)
5. [Integer-only inference: no floats at run time](#5-integer-only-inference)
6. [PTQ vs QAT, and the straight-through estimator](#6-ptq-vs-qat-and-the-straight-through-estimator)
7. [Mixed precision](#7-mixed-precision)
8. [The wider family (k-means, binary, LLM quantization)](#8-the-wider-family)
9. [Labs: code and results](#9-labs-code-and-results)
10. [Link to my research](#10-link-to-my-research)
11. [Questions to test myself](#11-questions-to-test-myself)
12. [References](#12-references)

```mermaid
flowchart LR
    T["trained float32<br/>model"] --> F["fold BatchNorm<br/>into convs"]
    F --> W["quantize weights<br/>(per-channel, symmetric)"]
    F --> C["calibrate activation ranges<br/>(a few hundred images)"]
    W --> PTQ{"accuracy<br/>OK?"}
    C --> PTQ
    PTQ -- yes --> D["deploy: integer-only kernels<br/>int8 × int8 → int32 → requantize"]
    PTQ -- "no (≤ 4 bits)" --> QAT["QAT: train with fake quantization<br/>+ straight-through estimator"]
    QAT --> D
    PTQ -- "some layers fragile" --> MP["mixed precision:<br/>more bits where needed"]
    MP --> D
```

---

## 1. Intuition

A trained network does not need 7 significant digits per weight. Its weights cluster around zero with a spread of
maybe ±0.5, and nudging each by a small random amount changes the output only slightly, the same way
[pruning](../01-pruning/) showed most weights can be removed entirely. So we give each weight one of only $2^b$
allowed values (256 for 8 bits), evenly spaced:

![staircase](figures/concept_staircase_and_error.png)

**What you gain:**

| | float32 | int8 | int4 |
|---|---|---|---|
| bytes per weight | 4 | 1 (**4×** smaller) | ½ (**8×**) |
| energy per multiply (45 nm, Horowitz 2014) | 3.7 pJ | 0.2 pJ (**18×** less) | less still |
| works on an MCU without an FPU (Cortex-M0+/M4 class) | emulated, slow | native, SIMD (4 per instruction with CMSIS-NN) | packed |

And less memory **traffic**, which is the bigger cost: reading from DRAM costs far more than the arithmetic itself.

## 2. The maths: uniform quantization and its error

**Quantize** a real number $x$ with scale $s > 0$ and zero-point $z$ (an integer), to $b$ bits:

$$q = \mathrm{clamp}\big(\mathrm{round}(x/s) + z,\; q_{\min},\; q_{\max}\big) \qquad\qquad \hat x = s\,(q - z)$$

$q$ is what is stored; $\hat x$ is the value it stands for. With range $[\alpha, \beta]$ mapped onto $[q_{\min}, q_{\max}]$:
$s = (\beta - \alpha)/(q_{\max} - q_{\min})$.

**Two kinds of error:**
- **Rounding** (inside the range): $|\hat x - x| \le s/2$. If $x$ is spread over many steps, the error is roughly
  uniform on $[-s/2, s/2]$, so its variance is
  $$\mathbb E[e^2] = \frac1s\int_{-s/2}^{s/2} e^2\,de = \frac{s^2}{12}$$
  Checked: on real conv2 weights at 8 bits, the error variance is $7.887\times10^{-7}$ vs $s^2/12 = 7.902\times10^{-7}$.
- **Clipping** (outside the range): $x$ is replaced by the range end; the error can be large.

**Each extra bit is worth ~6 dB.** The signal-to-quantization-noise ratio is
$\mathrm{SQNR} = 10\log_{10}\big(\mathbb E[x^2]/\mathbb E[e^2]\big)$. One more bit halves $s$, so the error power
falls 4× and $\mathrm{SQNR}$ rises by $10\log_{10}4 = 6.02$ dB. Measured on conv2: **6.29 dB per bit** (Lab 1).

**Why the network tolerates it:** a neuron computes $\sum_i w_i x_i$. With independent errors $e_i$, the output error
$\sum_i e_i x_i$ has variance $\frac{s^2}{12}\sum_i x_i^2$. It grows only like $\sqrt n$ while the signal grows like
$n$ (00c: variance of sums), and the nonlinearities and the final argmax tolerate small perturbations.

## 3. Design choices

**Symmetric or asymmetric.**
- *Symmetric* ($z = 0$, range $[-\beta, \beta]$, levels $-127 \dots 127$): simplest arithmetic. Right for **weights**,
  which are roughly symmetric around 0.
- *Asymmetric* ($z \ne 0$): the grid can sit anywhere. Right for **activations after ReLU**, which are never negative:
  a symmetric grid would waste half its levels:

![symmetric vs asymmetric](figures/concept_symmetric_vs_asymmetric.png)

(The zero-point is chosen so that real 0 is exactly representable, which matters for zero-padding and ReLU.)

**Per-tensor or per-channel.** One scale for a whole layer, or one per output channel (filter). Channels can have
very different ranges, especially after **folding BatchNorm** into the conv weights:

$$W' = W \cdot \frac{\gamma}{\sigma}, \qquad b' = (b - \mu)\frac{\gamma}{\sigma} + \beta$$

(This is exact: 91.19% before and after. BN then costs nothing at inference.) In our model, folding widened the
spread of conv1's channel ranges from **2× to 10×**. With one shared scale, the small channels get only a few levels.
Per-channel scales cost almost nothing (one float per output channel) and the arithmetic stays simple, because each
output channel's scale is applied once, after its dot product. At 3 bits: **84.28% per-tensor vs 88.99% per-channel**.

## 4. Calibration: choosing the range

Weights are known, so their range is known. **Activations depend on the input**, so we run a few hundred
**unlabelled** images through the network (**calibration**) and record each layer's inputs. Then choose the range:

| Method | Range | Behaviour |
|---|---|---|
| min/max | exact data range | no clipping, but one outlier stretches the grid for everyone |
| percentile | e.g. 99.99th percentile | ignores the rarest values |
| MSE | the range minimising $\lVert\hat x - x\rVert^2$ on the calibration data | balances the two errors |

The trade-off is the heart of it: a **wider range** means less clipping but coarser rounding; a **narrower range** means
finer rounding but more clipping:

![clipping vs rounding](figures/concept_clipping_vs_rounding.png)

At 4 bits, data with a few outliers at ±33 is best clipped at **±3.0**. On our model the fc1 input has a long tail
(max 11.2); the MSE method clips it at 5.0. Measured (Lab 2, weights 8-bit): at 8 bits all methods are equal
(~91.2%). At **3-bit activations: min/max 87.95%, percentile 89.53%, MSE 90.78%**.

## 5. Integer-only inference

This is what actually runs on a microcontroller (TFLite Micro, CMSIS-NN). Take one layer $y = Wx + b$ with $x$ and $y$
quantized asymmetrically (here $z = 0$ because inputs are pixels ≥ 0 and outputs come after ReLU) and $W$ symmetric:

$$s_y\,q_y = \sum_j s_W q_{W,j}\; s_x q_{x,j} + b \quad\Longrightarrow\quad
q_y = \underbrace{\frac{s_x s_W}{s_y}}_{M}\Big(\underbrace{\sum_j q_{W,j}\,q_{x,j}}_{\text{int8}\times\text{int8, int32 accumulate}} + q_b\Big), \qquad q_b = \mathrm{round}\Big(\frac{b}{s_x s_W}\Big)$$

- The sum is pure integer arithmetic. It needs **int32** accumulators: 784 products of up to 255 × 127 do not fit in
  16 bits (Lab 3: the largest accumulator was 2,951,628, about 21.5 bits).
- $M$ is a real number, but it is a **constant** per output channel, known before deployment. Store it as an integer
  multiplier and a shift: $M \approx M_0 \cdot 2^{-n}$ with $M_0$ a 31-bit integer.
  Example from Lab 3: $M = 2.153001\times10^{-4} \approx 1893799596 \cdot 2^{-43}$.
- The ReLU is free: it is just the clamp to $[0, 255]$.

![integer pipeline](figures/concept_integer_pipeline.png)

**A bug I wrote (and you will too):** with per-channel weight scales, each class's logit in the last layer has its
own scale $s_x s_{W,c}$. Taking the argmax of the raw int32 logits compares numbers in different units: 86.19%
instead of 87.26%. Rescaling them to one common scale (again with $M_0$ and a shift) fixed it: the integer-only
network then made **the same prediction as the float simulation on 100.00% of test images**.

## 6. PTQ vs QAT, and the straight-through estimator

**Post-training quantization (PTQ):** quantize a trained model; needs only a few unlabelled images; minutes.
Excellent at 8 bits, usually fine at 4–5, breaks around 2–3.

**Quantization-aware training (QAT):** keep float "shadow" weights, but run the forward pass with fake-quantized
weights and activations, so training *sees* the rounding and moves weights to where rounding hurts least.

The problem: $\frac{d}{dx}\mathrm{round}(x) = 0$ almost everywhere, so no gradient would flow. The
**straight-through estimator (STE)** (Bengio et al. 2013) uses round in the forward pass and pretends its derivative
is 1 in the backward pass (0 outside the clipping range):

![STE](figures/concept_ste.png)

It is a deliberate lie, and it works: the float weights accumulate small updates until one crosses a rounding
boundary. Results (Lab 4, activations 8-bit, 2 epochs of QAT), with a **control** that trains the float model for the
same 2 extra epochs and then applies PTQ, so that "more training" is not mistaken for "quantization-awareness":

| Weights | PTQ | control: +2 float epochs, then PTQ | **QAT** (2 epochs) | effect of QAT itself |
|---|---|---|---|---|
| 8-bit | 91.18% | 92.09% | (not needed) | |
| 4-bit | 90.92% | 91.90% | **92.10%** | +0.2 (small) |
| 3-bit | 89.01% | 88.61% | **91.73%** | **+3.1** |
| 2-bit | 27.20% | 25.69% | **89.34%** | **+63.7** |

![PTQ vs QAT](figures/lab4_ptq_vs_qat.png)

**Lesson:** at 4 bits, most of QAT's apparent gain was just extra training. Without the control I would have
claimed it all for QAT. At 2–3 bits QAT is essential. (One seed; differences under ~0.3% are noise.)

## 7. Mixed precision

Layers are not equally sensitive, and not equally big. In our CNN:

| Layer | weights | share | accuracy with only this layer at 2 bits |
|---|---|---|---|
| conv1 | 288 | 0.1% | 81.09% |
| conv2 | 18,432 | 4.4% | 86.75% |
| fc1 | 401,408 | **95.3%** | 74.32% |
| fc2 | 1,280 | 0.3% | **73.65%** |

The first and last layers are tiny but fragile, so keep them at 8 bits for almost no memory, a standard practice.
Searching all 162 combinations (scored on 5,000 **training** images, never the test set) and keeping the
Pareto frontier:

| Configuration | weight storage | test accuracy |
|---|---|---|
| uniform 3-bit | 155.2 KiB | 88.99% |
| **mixed: conv1 4, conv2 3, fc1 3, fc2 8** | **156.1 KiB** | **91.03%** |
| uniform 5-bit | 258.1 KiB | 91.12% |

![mixed precision](figures/lab5_mixed_precision.png)

**+2 points for +0.6% memory**, or the accuracy of uniform 5-bit at 60% of its size.

**A failure worth remembering:** my first version used a greedy rule ("upgrade the layer with the best accuracy gain
per extra byte"). It spent the budget on cheap upgrades of the tiny layers, could then no longer afford fc1, and
ended at 74.32%, **worse than uniform 3-bit**. Greedy per-byte rules fail when one item is huge. Research methods
(HAQ uses reinforcement learning with hardware feedback, HAWQ uses Hessian sensitivity) exist because this search
grows exponentially with the number of layers.

## 8. The wider family

| Method | Idea | Where |
|---|---|---|
| **k-means / weight sharing** | the $2^b$ levels are learned cluster centres, not evenly spaced; store an index + a small codebook | Deep Compression (Han 2016); my [e01](../experiments/README.md) |
| **power-of-two / logarithmic** | levels $\pm2^k$: multiply becomes a shift | cheap hardware |
| **binary / ternary** | weights in $\{-1, +1\}$ (or $\{-1, 0, +1\}$): multiply becomes sign flip / XNOR + popcount | BinaryConnect, XNOR-Net; extreme MCU and FPGA work |
| **learned step size (LSQ)** | learn $s$ itself by gradient descent during QAT | state of the art 2–4 bit QAT |
| **LLM weight-only (GPTQ, AWQ)** | quantize weights to 3–4 bits layer by layer, correcting the error with second-order information / protecting salient channels | running 70B models on one GPU |
| **SmoothQuant** | move activation outliers into the weights with a per-channel rescale, so both quantize well | LLM int8 |
| **FP8 / FP4 (E4M3, E5M2)** | tiny floats instead of integers | training and inference on recent GPUs |

## 9. Labs: code and results

All code is in [`code/`](code/), written from scratch (no `torch.ao.quantization`), reusing the pruning chapter's
`SmallCNN` on Fashion-MNIST (421,408 weights, **91.19%**). From the repo root:

```bash
cd 02-quantization/code
../../.venv/bin/python make_concept_figures.py   # diagrams, no training
../../.venv/bin/python lab1_weight_ptq.py        # ~30 s: error theory, per-tensor vs per-channel, accuracy vs bits
../../.venv/bin/python lab2_activations.py       # ~2 min: calibration methods, number of calibration images
../../.venv/bin/python lab3_integer_inference.py # ~30 s: integer-only MLP in NumPy, bit-exact check
../../.venv/bin/python lab4_qat.py               # ~5 min: PTQ vs QAT with a fair control
../../.venv/bin/python lab5_mixed_precision.py   # ~2 min: sensitivity + Pareto search
```

`qcommon.py` has every primitive: `qparams`, `fake_quant`, `quant_weight`, `RoundSTE` / `fake_quant_ste`, `fold_bn`,
`quantize_weights`, `ActQuant` (calibration via forward pre-hooks), `weight_bytes`.

### Lab 1: weights only (`lab1_weight_ptq.py`)

![lab 1](figures/lab1_weight_ptq.png)

| Bits | per-tensor | per-channel | weight storage |
|---|---|---|---|
| 32 (float) | 91.19% | 91.19% | 1646 KiB |
| 8 | 91.29% | 91.25% | 412 KiB |
| 6 | 91.30% | 91.31% | 310 KiB |
| 5 | 91.25% | 91.12% | 258 KiB |
| 4 | 90.68% | 90.89% | 207 KiB |
| 3 | 84.28% | **88.99%** | 155 KiB |
| 2 | 10.01% | 27.13% | 104 KiB |

Down to 5 bits, quantization is free: the differences (±0.1%) are noise, sometimes even positive. The collapse
between 3 and 2 bits is sharp, as with pruning beyond 95%.

### Lab 2: activations (`lab2_activations.py`)

![lab 2](figures/lab2_activations.png)

| Activation bits | min/max | percentile 99.99 | MSE |
|---|---|---|---|
| 8 | 91.23% | 91.23% | 91.19% |
| 6 | 91.27% | 91.32% | 91.36% |
| 5 | 91.29% | 91.12% | 91.20% |
| 4 | 90.73% | 91.06% | **91.22%** |
| 3 | 87.95% | 89.53% | **90.78%** |

Calibration set size barely matters here: 8 to 2,048 images all give 91.0–91.3% at A4 (noise level). A small model
with a well-behaved input distribution; large models and real sensors need more care.

### Lab 3: integer-only inference (`lab3_integer_inference.py`)
MLP 784 → 256 → 128 → 10 on Fashion-MNIST, trained in float, then run with **uint8 activations, int8 weights, int32
accumulators, integer multiply-and-shift requantization**, and no floating point at all:

| | accuracy |
|---|---|
| float32 | 87.27% |
| fake quantization (int8 simulated in float) | 87.26% |
| **integer-only** | **87.26%** (same prediction as fake-quant on 100.00% of images; layer-1 outputs bit-identical) |
| my first integer version (argmax of mixed-scale logits) | 86.19% |

Weights: 917 KiB → 229 KiB. This is the blueprint for the C version (practice P08 in deep-learning-foundations).

### Lab 4: PTQ vs QAT ([table in §6](#6-ptq-vs-qat-and-the-straight-through-estimator))
### Lab 5: mixed precision ([tables in §7](#7-mixed-precision))

## 10. Link to my research

- **Bit flips.** The 00d pilot showed int8 weights survive 1,000 random bit flips (95.9%) where float32 falls to
  13%. The scale bounds every int8 error. Open questions for the bit-flip project ([idea I9](../IDEAS.md)): which
  bits of a *quantized, pruned* model matter most; does QAT or mixed precision change fragility; and what does the
  most-significant-bit protection cost on a real MCU?
- **On-device learning.** Training needs gradients, which have a far wider dynamic range than weights. Quantized
  training (int8 / FP8 gradients, as in MIT's "On-Device Training Under 256KB Memory") is chapter 06.
- **Pruning + quantization together.** e01 already combined them (90% pruned + 3-bit + QAT → 92.04% at 24× smaller).
  Order matters: prune first, then quantize, then fine-tune with both.
- **Quantum link (speculative).** Classical quantization rounds a value to $2^b$ levels; parameterized quantum circuits
  are controlled by rotation angles that real hardware sets with finite precision. How coarse can those angles be?
  This is the same question in a different medium (noted, not studied).

## 11. Questions to test myself

1. Weights in $[-0.8, 0.6]$, 4-bit symmetric. What are $s$ and the 15 levels? Why is the range $\pm0.8$, not $[-0.8, 0.6]$?
2. Derive $s^2/12$. When does the uniform-error assumption fail?
3. Why does one more bit give ~6 dB? How many dB does 8-bit give over 4-bit?
4. Why are activations after ReLU quantized asymmetrically, but weights symmetrically?
5. Why did folding BatchNorm make per-tensor quantization worse?
6. Write $q_y$ for one integer layer. Why is an int32 accumulator needed? Why can $M$ be precomputed?
7. In Lab 3, why was taking the argmax of the raw int32 logits wrong?
8. What does the STE assume? Why does training still work?
9. In Lab 4, why was the control experiment necessary? What would I have wrongly concluded without it?
10. Why did the greedy mixed-precision allocator fail? Propose a better cheap rule.
11. A model has 1 M weights. How much flash at float32, int8, int4, and int4 with 90% pruning (bitmap storage, see the pruning chapter)?

## 12. References

- Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018 (the integer pipeline of §5).
- Krishnamoorthi, *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper*, 2018.
- Nagel et al., *A White Paper on Neural Network Quantization*, 2021 (the best practical overview).
- Gholami et al., *A Survey of Quantization Methods for Efficient Neural Network Inference*, 2021.
- Bengio, Léonard, Courville, *Estimating or Propagating Gradients Through Stochastic Neurons*, 2013 (STE).
- Esser et al., *Learned Step Size Quantization*, ICLR 2020.
- Banner, Nahshan, Soudry, *Post-Training 4-bit Quantization of Convolutional Networks for Rapid Deployment* (ACIQ), NeurIPS 2019 (optimal clipping).
- Wang et al., *HAQ: Hardware-Aware Automated Quantization with Mixed Precision*, CVPR 2019; Dong et al., *HAWQ*, ICCV 2019.
- Han, Mao, Dally, *Deep Compression*, ICLR 2016.
- Courbariaux et al., *BinaryConnect*, NeurIPS 2015; Rastegari et al., *XNOR-Net*, ECCV 2016.
- Frantar et al., *GPTQ*, ICLR 2023; Lin et al., *AWQ*, MLSys 2024; Xiao et al., *SmoothQuant*, ICML 2023.
- Horowitz, *Computing's Energy Problem (and what we can do about it)*, ISSCC 2014.
- Lin et al., *On-Device Training Under 256KB Memory*, NeurIPS 2022.
- MIT 6.5940 (Song Han), lectures 5–6: Quantization: https://efficientml.ai
