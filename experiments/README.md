# Experiments: my own ideas, tested

Ideas that came up while learning, each tested on a real network with measured numbers.

| # | Idea | Script | Takes |
|---|---|---|---|
| e01 | Prune → retrain → quantize; then train a new model on the compressed network's quantized features | [`e01_prune_quantize_features.py`](e01_prune_quantize_features.py) | ~25 min |

---

## e01 · Prune, retrain, quantize; then reuse the quantized features

**Setup:** the pruning chapter's SmallCNN on Fashion-MNIST: 421,408 weights, 1,646 KiB at fp32, **91.19%**.

![e01](figures/e01_prune_quantize_features.png)

### Idea 1: train → prune + retrain (repeat) → quantize

This is essentially **Deep Compression** (Han, Mao & Dally, ICLR 2016): prune, quantize by weight sharing, then
Huffman-code. It shrank AlexNet 35× and VGG-16 49× with no accuracy loss.

**Step 1: iterative magnitude pruning, with 2 epochs of retraining after each step**

| Pruned | Right after cutting | After retraining |
|---|---|---|
| 50% | 91.41% | 91.62% |
| 75% | 90.37% | 92.06% |
| 90% | 84.47% | 92.07% |
| 95% | 54.57% | **91.75%** |

Cutting 95% at once would leave 54.6%; the retraining is what makes it work. *Caveat:* the pruned models end slightly
**above** the baseline, but each step also added 2 more epochs of training, so part of the gain is just extra training.

**Step 2: quantize the remaining weights (no retraining).** Two methods:
- **uniform:** evenly spaced levels, one scale per output channel;
- **k-means (weight sharing):** each layer gets $2^b$ shared values placed where the weights actually are, and every
  weight stores only a $b$-bit index.

| 90% pruned | fp32 | 8 bit | 4 bit | 3 bit | 2 bit |
|---|---|---|---|---|---|
| uniform | 92.07% | 92.12% | 91.78% | 89.54% | **23.33%** |
| k-means | 92.07% | 92.09% | **92.15%** | 90.50% | **87.10%** |
| size (k-means) | 216 KiB | 97 KiB | **72 KiB (23×)** | 67 KiB | 62 KiB |

- **8 bits is free** everywhere, and 4 bits nearly free.
- At 2 bits, uniform levels collapse (23%) but k-means keeps 87%. Weights are bell-shaped, so evenly spaced levels
  waste most of their codes on values that hardly occur.

**Step 3: retrain with the quantization in the loop** (quantization-aware training, 1 epoch, straight-through estimator):

| Setting | Before | After QAT | Size | vs fp32 dense |
|---|---|---|---|---|
| 90% pruned, uniform 3-bit | 89.54% | **92.04%** | 67.7 KiB | 24× smaller |
| 90% pruned, uniform 2-bit | 23.33% | 88.56% | 55.6 KiB | 30× |
| 90% pruned, k-means 2-bit | 87.10% | **90.88%** | 61.7 KiB | 27× |
| 95% pruned, k-means 3-bit | 90.63% | 91.37% | 59.3 KiB | 28× |
| *quantize only (dense, 4-bit)* | | 90.89% | 206 KiB | 8× |

**Findings:**
1. **The pipeline works.** At 90% pruned + 3 bits + QAT: **92.04% at 24× smaller**, no loss at all. Pruning and
   quantization multiply: quantizing alone gives 8×.
2. **Retrain after every lossy step.** Both pruning and quantization recover most of their damage with a little
   retraining (2-bit uniform: 23% → 89%).
3. **The compression hits a wall at ~30×, and it is not the weights. It is the *index*.** To store a sparse matrix
   you must also store *where* the nonzeros are. My 1-bit-per-weight bitmap costs 421,408 bits = **51 KiB**, which is
   almost the whole final size (the 2-bit values of a 95%-sparse model are only ~5 KiB). Deep Compression attacks
   exactly this with relative indices and **Huffman coding**. Structured pruning (whole channels) needs no index.
4. **Size is not speed.** This model is 24× smaller on disk, but a sparse, 3-bit model runs *faster* only on hardware
   or kernels built for sparsity and low-bit arithmetic. Otherwise it is decompressed back to dense fp32 to run (see
   [pruning §9, latency results](../01-pruning/README.md#9-labs-code-and-results)).

### Idea 2: write the hidden layers as matrices, quantize them, train a new model on them

Backbone: the 90%-pruned, 4-bit k-means network (91.34%). Push all 60,000 training images through it and record two
hidden layers as matrices (one row per image):
- **conv features**: the output of the convolution blocks, $64\times7\times7$ = 3,136 numbers per image;
- **fc1 features**: the 128 outputs of the first fully connected layer.

Quantize these matrices to 8, 4, 2 or 1 bits, then train a **new** model (a linear classifier, or a small MLP) on them.

| New model trained on... | fp32 | 8 bit | 4 bit | 2 bit | 1 bit | bytes / image (4-bit) |
|---|---|---|---|---|---|---|
| **same task** (Fashion-MNIST), raw pixels | 84.17% | | | | | 784 (8-bit pixels) |
| fc1 features (128) | 91.96% | 91.97% | **91.87%** | 91.07% | 76.46% | **64** |
| conv features (3,136) | 91.22% | 91.18% | 90.92% | 89.72% | 83.88% | 1,568 |
| **new task** (MNIST digits), raw pixels | 92.49% | | | | | 784 |
| fc1 features (128) | 93.20% | 93.23% | 92.86% | 87.39% | 75.00% | 64 |
| conv features (3,136) | **98.33%** | 98.33% | **98.37%** | 98.24% | **97.51%** | 1,568 |

A small MLP instead of a linear model: 91.86% (same task, fc1) and **98.74%** (MNIST, conv features).

**Findings:**
1. **The features survive heavy quantization.** 4-bit features lose almost nothing. On the new task, even **1-bit**
   conv features give 97.5%: each feature becomes just "on or off", and that is enough.
2. **On the same task, the new model cannot beat the network it came from** (91.96% vs 91.34–92%). The features
   are a function of the image, so they can never contain *more* information about the label than the image itself
   (the data-processing inequality). What you gain is a **small, cheap representation**: 64 bytes per image instead
   of 784, 12× smaller than the raw image, with a linear model on top.
3. **Early layers transfer; late layers specialise.** The backbone never saw a digit, yet its *conv* features let a
   linear model reach 98.3% on MNIST, vs 92.5% from raw pixels. Its *fc1* features, already specialised for
   clothing, give only 93.2%. Same finding as Yosinski et al. (2014): early layers learn general edges and strokes,
   late layers learn the task.
4. **Early features can be bigger than the input.** The conv features are 1,568 bytes at 4 bits, twice the raw image.
   Where you cut matters.

**This idea already has names, and each is an active research area:**

| Name | What it is | Why it matters for edge AI |
|---|---|---|
| **transfer learning / linear probing** | train only a new head on a frozen backbone's features | cheap training: no backprop through the backbone |
| **on-device training** (TinyTL, Cai et al. 2020; Lin et al. 2022) | freeze the (quantized) backbone, update only a little | training memory is dominated by stored activations; a frozen backbone does not need them, which is how training fits on microcontrollers |
| **split computing** (edge–cloud) | the device runs the first layers and sends *quantized features* instead of the raw input | 64 bytes per image instead of 784: less bandwidth and better privacy |
| **feature distillation** (FitNets, Romero et al. 2015) | a small student learns to reproduce the teacher's hidden features | builds a small model that copies the big one's representation |
| **embedding quantization** (product quantization, binary codes) | store features in a few bits for search | vector databases, retrieval |
