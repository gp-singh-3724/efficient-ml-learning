# 01 · Pruning

> **One line:** trained neural networks are over-parameterised; pruning removes the weights (or whole
> neurons / channels) that matter least, then fine-tunes so the rest compensate. The result needs less
> memory, compute and energy, which is what makes a model fit on an edge device.

**Contents**
0. [Background: channels, filters, kernels](#0-background-channels-filters-kernels)
1. [Intuition](#1-intuition)
2. [The mathematical problem](#2-the-mathematical-problem)
3. [The pipeline: train → prune → fine-tune](#3-the-pipeline-train--prune--fine-tune)
4. [Granularity: *what* to prune](#4-granularity-what-to-prune)
5. [Criteria: *which* weights to prune (the maths)](#5-criteria-which-weights-to-prune)
6. [How much to prune per layer](#6-how-much-to-prune-per-layer)
7. [Structured pruning and layer dependencies](#7-structured-pruning-and-layer-dependencies)
8. [The Lottery Ticket Hypothesis](#8-the-lottery-ticket-hypothesis)
8b. [Is pruning just trial and error?](#8b-is-pruning-just-trial-and-error)
9. [Labs: code and results](#9-labs-code-and-results)
10. [Link to my research: on-device learning](#10-link-to-my-research-on-device-learning)
11. [Questions to test myself](#11-questions-to-test-myself)
12. [References](#12-references)

---

## 0. Background: channels, filters, kernels

A conv layer works on a **stack of 2-D maps**. Each map in the stack is a **channel**:
- an RGB photo has 3 input channels (Red, Green, Blue); our grayscale Fashion-MNIST has 1
- every conv layer *outputs* a new stack, one channel (a "feature map") per filter

![conv anatomy](figures/concept_conv_anatomy.png)

| Word | What it is | In our `conv2` |
|---|---|---|
| **Channel** | one 2-D map in a stack (input or output) | input: 32 channels of 14×14; output: 64 channels of 14×14 |
| **Kernel** | one small 2-D grid of weights (3×3) that looks at **one** input channel | 32 × 64 = 2,048 kernels |
| **Filter** | the set of $C_{in}$ kernels that together produce **one** output channel | 64 filters, each `[32, 3, 3]` |
| **Weight tensor** | all filters stacked: `[C_out, C_in, K, K]` | `[64, 32, 3, 3]` = 18,432 weights |

How **one output pixel** of output channel $o$ at position $(i, j)$ is computed:

$$
y_{o}(i,j) = b_o + \sum_{c=1}^{C_{in}} \;\sum_{u=-1}^{1}\sum_{v=-1}^{1} W_{o,c,u,v}\; x_c(i+u,\, j+v)
$$

Kernel $W_{o,c}$ looks at input channel $c$. Filter $o$ sums the results of all its kernels into one number per
position. Sliding over every position gives the whole output channel $y_o$.

**Real kernels and channels from our trained model** (`lab0_see_channels.py`). Because the input has 1 channel,
each conv1 filter is a single 3×3 kernel, and each produces one channel. Some detect edges, some the background,
some the sole of the shoe:

![real kernels and channels](figures/lab0_conv1_kernels_and_maps.png)

**What each pruning granularity deletes**, in these terms:

![what pruning removes](figures/concept_what_pruning_removes.png)

Removing a filter of layer $k$ removes output channel $c$, so **every** filter of layer $k{+}1$ loses its kernel
for channel $c$. That is why channel pruning shrinks *two* weight tensors and gives real speed-ups (§4.2, §7).

The conv2 channels whose filters have the largest and smallest norms, for the same image:

![strong vs weak channels](figures/lab0_strong_vs_weak_channels.png)

---

## 1. Intuition

A brain does this too: a 2-year-old has far more synapses than an adult, and the unused ones are removed
("synaptic pruning"). A network trained with plenty of parameters ends up with many weights close to zero
that barely change the output.

![synapse vs neuron pruning](figures/concept_synapse_vs_neuron.png)

There are two fundamentally different things to remove:
- **synapses** (individual weights): *unstructured* pruning. Very flexible, but the matrices keep their shape.
- **neurons / channels** (a whole row of one weight matrix plus the matching column of the next): *structured*
  pruning. The matrices actually get smaller.

Why it matters on the edge: reading a 32-bit value from DRAM costs roughly **hundreds of times** more energy than
a 32-bit multiply-add (Horowitz, ISSCC 2014). Fewer weights mean less memory traffic, and so less energy.

The weight histogram of our trained model (Lab 1) shows the redundancy: a huge spike around 0.

![weight histogram](figures/lab1_histogram.png)

---

## 2. The mathematical problem

Let $W$ be all weights and $\mathcal{L}(W)$ the training loss. Pruning asks:

$$
\min_{W} \; \mathcal{L}(W) \quad \text{subject to} \quad \|W\|_0 \le k
$$

where $\|W\|_0$ = number of non-zero weights (the "L0 norm") and $k$ is the weight budget.

**Why it is hard:** choosing which $k$ of $N$ weights survive is a combinatorial problem with
$\binom{N}{k}$ options (NP-hard in general). Every pruning method is a cheap *approximation* to it.

### 2.1 The mask formulation (how it is implemented)

Introduce a binary mask $M \in \{0,1\}^{N}$ and use $W' = M \odot W$ ($\odot$ = element-wise product) in the
forward pass. For magnitude pruning at sparsity $s$:

$$
M_{ij} = \mathbb{1}\left[\,|W_{ij}| > \tau\,\right], \qquad \tau = \text{the } \lfloor sN \rfloor\text{-th smallest } |w|
$$

During fine-tuning the chain rule gives

$$
\frac{\partial \mathcal{L}}{\partial W} = M \odot \frac{\partial \mathcal{L}}{\partial W'}
$$

so a pruned weight receives **zero gradient** and stays dead. In code (`common.py → train`) we multiply the
gradient by the mask, and re-apply the mask after the optimizer step, because Adam's momentum could otherwise
push a zero weight away from zero.

### 2.2 The L1 relaxation (sparsity through training)

Instead of the hard L0 constraint, add a penalty that *encourages* zeros:

$$
\min_W \; \mathcal{L}(W) + \lambda \|W\|_1
$$

The proximal-gradient step for this objective is **soft-thresholding**:

$$
w \leftarrow \operatorname{sign}(w)\,\max\big(|w| - \eta\lambda,\; 0\big)
$$

Every step shrinks all weights towards 0 by $\eta\lambda$ and snaps the small ones to exactly 0. Network Slimming
(§5.5) applies this same idea to BatchNorm scales to kill whole channels.

---

## 3. The pipeline: train → prune → fine-tune

```mermaid
flowchart LR
    A[Train dense model<br/>to convergence] --> B[Score every weight /<br/>channel: importance]
    B --> C[Remove lowest-scoring<br/>until target sparsity]
    C --> D[Fine-tune with mask<br/>fixed: recover accuracy]
    D --> E{Target sparsity<br/>reached?}
    E -- no: prune a bit more --> B
    E -- yes --> F[Export: sparse format<br/>or physically smaller model]
```

| Strategy | How | Cost | Accuracy at high sparsity |
|---|---|---|---|
| One-shot, no fine-tune | prune once, done | free | collapses (see Lab 1: 44.7% at 98%) |
| One-shot + fine-tune | prune once, retrain | 1 retraining | good |
| Iterative | prune ~20% → fine-tune → repeat | several retrainings | best |
| Gradual (during training) | raise sparsity every Δt steps | ≈ one training run | best, cheapest overall |

### 3.1 Gradual pruning schedule (Zhu & Gupta, 2017)

Sparsity grows from $s_i$ to $s_f$ over $n$ pruning steps:

$$
s_t = s_f + (s_i - s_f)\left(1 - \frac{t - t_0}{n\,\Delta t}\right)^{3}
$$

The cube makes it prune **fast early** (the network still has lots of redundancy) and **slowly at the end**
(every remaining weight matters, so give it time to recover).

![gradual schedule](figures/concept_gradual_schedule.png)

---

## 4. Granularity: *what* to prune

This is the most important design decision, because it decides whether pruning gives a **real speed-up on real
hardware**.

![granularity](figures/concept_granularity.png)

| Granularity | Removes | Accuracy at same sparsity | Real speed-up |
|---|---|---|---|
| **Unstructured** | any single weight | best | ≈ none on CPU / MCU / GPU without sparse kernels |
| **N:M (e.g. 2:4)** | 2 of every 4 consecutive weights | very good | ~2× matmul on NVIDIA Ampere+ sparse tensor cores |
| **Kernel / vector** | whole 3×3 kernels or rows | medium | some (needs custom kernels) |
| **Channel / filter** | whole output channels | lowest | **yes, everywhere**: it is just a smaller dense model |

```mermaid
flowchart TD
    Q{What is my target hardware?} -->|MCU / CPU, dense kernels<br/>e.g. Cortex-M + CMSIS-NN| S[Channel pruning:<br/>smaller dense model]
    Q -->|NVIDIA Ampere+ GPU| NM[2:4 semi-structured]
    Q -->|Custom accelerator / FPGA<br/>with sparse support| U[Unstructured or block]
    Q -->|Goal is only smaller storage<br/>e.g. OTA update size| U2[Unstructured + sparse<br/>encoding + quantization]
```

### 4.1 Why unstructured sparsity is not faster: the maths of storage

A dense matrix with $N$ weights of $b_w$ bits costs $N b_w$ bits. In **CSR** (compressed sparse row) format you
store each non-zero value *and its column index*, plus one pointer per row:

$$
\text{CSR bits} = \text{nnz}\,(b_w + b_{idx}) + (R+1)\,b_{ptr}
$$

Ignoring the small pointer term, CSR is smaller only when

$$
\text{nnz}\,(b_w + b_{idx}) < N\,b_w \;\;\Longleftrightarrow\;\; s > 1 - \frac{b_w}{b_w + b_{idx}}
$$

| Format | Break-even sparsity |
|---|---|
| fp32 weights + 32-bit index | 50% |
| int8 weights + 16-bit index | **67%** (quantised models need *more* sparsity to benefit) |
| int8 + 4-bit *relative* index (Deep Compression trick) | 33% |

![storage break-even](figures/lab3_storage_breakeven.png)

On top of storage, sparse compute does irregular memory access (gather by index), which breaks SIMD and caches.
On a Cortex-M with CMSIS-NN the kernels are dense, so **it still multiplies every zero**. Lab 1 measures this:
90% sparse, same latency.

### 4.2 Why structured pruning saves *more* than you expect

A conv layer costs

$$
\text{MACs} = C_{out}\cdot C_{in}\cdot K_h \cdot K_w \cdot H_{out}\cdot W_{out}
$$

If you remove a fraction $p$ of channels in **every** layer, a middle layer loses both inputs and outputs:

$$
\text{MACs}' = (1-p)\,C_{out}\cdot(1-p)\,C_{in}\cdots = (1-p)^2\cdot \text{MACs}
$$

50% of channels removed leaves only **25% of the MACs**. Activations shrink too, and on an MCU the **peak
activation memory in SRAM** is often the real limit (weights sit in Flash).

---

## 5. Criteria: *which* weights to prune

All the classic criteria come from **one Taylor expansion**. Perturb the weights by $\delta w$:

$$
\delta\mathcal{L} = \underbrace{g^\top \delta w}_{\text{1st order}} + \underbrace{\tfrac12\,\delta w^\top H\,\delta w}_{\text{2nd order}} + O(\|\delta w\|^3),
\qquad g = \nabla\mathcal{L},\; H = \nabla^2\mathcal{L}
$$

Pruning weight $q$ means $\delta w_q = -w_q$. The methods differ in which terms they keep and how they approximate $H$.

```mermaid
flowchart TD
    T["Taylor expansion of loss<br/>δL = gᵀδw + ½ δwᵀHδw"] --> F1["Keep 1st order<br/>(not at convergence)"]
    T --> F2["At convergence g ≈ 0<br/>keep 2nd order"]
    F1 --> TY["Taylor / Molchanov:<br/>s = |g · w|"]
    F2 --> OBS["OBS: full Hessian<br/>s = w² / 2[H⁻¹]_qq"]
    OBS -->|"assume H diagonal"| OBD["OBD: s = ½ h_qq w²"]
    OBD -->|"assume H = c·I"| MAG["Magnitude: s = |w|"]
    MAG -->|"weight by input size"| WANDA["Wanda: s = |w| · ‖X‖"]
```

### 5.1 Magnitude: $s_i = |w_i|$
The simplest and still a very strong baseline. From the tree above it is OBD with the assumption $H = c\,I$
(every direction equally curved). Cheap: no data needed.

### 5.2 Optimal Brain Damage (LeCun et al., 1990): diagonal Hessian
At a trained minimum $g \approx 0$, so the loss increase from removing $w_q$ (ignoring off-diagonal terms) is

$$
s_q = \delta\mathcal{L}_q \approx \tfrac12\, h_{qq}\, w_q^2
$$

A **large** weight in a **flat** direction can be cheaper to remove than a small weight in a **steep** one:

![OBD vs magnitude](figures/concept_obd.png)

### 5.3 Optimal Brain Surgeon (Hassibi & Stork, 1993): full Hessian, with compensation
Remove $w_q$ **and** adjust all the other weights to compensate. Solve

$$
\min_{\delta w}\; \tfrac12\,\delta w^\top H\,\delta w \quad \text{s.t.}\quad e_q^\top \delta w + w_q = 0
$$

Lagrangian: $\;\tfrac12\,\delta w^\top H \delta w + \lambda(e_q^\top \delta w + w_q)$. Setting the derivative to zero
gives $\delta w = -\lambda H^{-1} e_q$. Substituting into the constraint gives $\lambda = w_q / [H^{-1}]_{qq}$. Therefore

$$
\boxed{\;\delta w = -\frac{w_q}{[H^{-1}]_{qq}}\,H^{-1} e_q, \qquad s_q = \delta\mathcal{L}_q = \frac{w_q^2}{2\,[H^{-1}]_{qq}}\;}
$$

If $H$ is diagonal then $[H^{-1}]_{qq} = 1/h_{qq}$ and this reduces exactly to OBD. The catch: $H$ is $N\times N$
(for 1M weights, $10^{12}$ entries). Modern LLM pruning (**SparseGPT**, 2023) makes OBS feasible by doing it
layer-by-layer with the layer-wise Hessian $H = XX^\top$.

### 5.4 First-order Taylor (Molchanov et al., 2017/2019)
When the network is *not* at a minimum (e.g. pruning during training), the first-order term dominates:

$$
s_q \approx |g_q\, w_q| \quad\text{(for a channel: } \big|\textstyle\sum_{i \in c} g_i w_i\big| \text{)}
$$

It needs only gradients, which backprop already computes.

### 5.5 BatchNorm scaling factor: Network Slimming (Liu et al., 2017)
A BN layer computes $y_c = \gamma_c\,\hat{x}_c + \beta_c$ for each channel $c$. If $\gamma_c \approx 0$, channel $c$
contributes almost nothing. Train with

$$
\mathcal{L}_{total} = \mathcal{L} + \lambda \sum_c |\gamma_c|
$$

(the L1 trick from §2.2), then prune the channels with the smallest $|\gamma_c|$. Lab 2 shows that $|\gamma|$ beats
the filter L2 norm *before* fine-tuning (74.5% vs 60.0%).

### 5.6 Wanda (Sun et al., 2023): magnitude × activation
For a linear layer $y_i = \sum_j W_{ij} x_j$, removing $W_{ij}$ changes the output by $W_{ij}x_j$. Its expected
squared effect over the data is $W_{ij}^2\,\mathbb{E}[x_j^2]$, so

$$
s_{ij} = |W_{ij}|\cdot\|X_j\|_2
$$

Plain magnitude silently assumes every input feature has the same scale. In LLMs a few input features have
huge activations ("outliers"), so this matters a lot. Wanda prunes LLMs in one shot with **no retraining**.

### 5.7 Channel criteria summary
| Criterion | Score for channel $c$ | Needs data? |
|---|---|---|
| L1 / L2 norm | $\|W_c\|_1$, $\|W_c\|_2$ (meaningless if BatchNorm follows: §8b) | no |
| BN gamma | $|\gamma_c|$ | no (but best with L1 training) |
| APoZ | % of zero activations after ReLU | yes |
| Taylor | $\left|\sum_{i\in c} g_i w_i\right|$ | yes (gradients) |
| Reconstruction (ThiNet, He 2017) | choose channels that minimise $\|Y - \hat{Y}\|^2$ of the next layer | yes |

---

## 6. How much to prune per layer

Layers are **not equally sensitive**. Lab 1 prunes one layer at a time with no fine-tuning:

![sensitivity](figures/lab1_sensitivity.png)

| Layer | Weights | Accuracy when this layer alone is 90% pruned |
|---|---|---|
| conv1 | 288 | **18.4%** (first layer: tiny and critical) |
| conv2 | 18,432 | 77.2% |
| fc1 | 401,408 (95% of the model) | **89.4%** (huge and redundant) |
| fc2 | 1,280 | 70.3% (classifier: small and sensitive) |

Three ways to pick per-layer ratios:
1. **Sensitivity analysis** (above): choose for each layer the largest sparsity that stays within a tolerated drop.
2. **Global threshold**: one $\tau$ for the whole network, and each layer finds its own sparsity. At 70% global
   our model ends up with conv1 7%, conv2 32%, fc1 72%, fc2 18% sparse: it automatically protects small layers.
3. **AutoML (AMC, He et al. 2018)**: a reinforcement-learning agent picks the ratios, with the *measured latency* on
   the target device in the reward.

---

## 7. Structured pruning and layer dependencies

Removing output channel $c$ of `conv1` is **not** a local edit. Every tensor that touches channel $c$ must change:

```mermaid
flowchart LR
    subgraph L1[conv1]
      W1["weight [C1, 1, 3, 3]<br/>delete ROW c"]
    end
    subgraph B1[bn1]
      G1["γ, β, mean, var [C1]<br/>delete entry c"]
    end
    subgraph L2[conv2]
      W2["weight [C2, C1, 3, 3]<br/>delete COLUMN c (dim 1)"]
    end
    W1 --> G1 --> W2
    subgraph FC[fc1 after flatten]
      W3["weight [128, C2·7·7]<br/>delete 49 columns per conv2 channel"]
    end
    W2 -. "pruning conv2's own outputs" .-> W3
```

`lab2_structured.py → prune_channels()` does exactly these coupled slices by hand. In real networks
(residual connections, concatenations, attention heads) the dependency graph gets complicated. The
**Torch-Pruning / DepGraph** library builds this graph automatically.

---

## 8. The Lottery Ticket Hypothesis

Frankle & Carbin (ICLR 2019). Let $f(x;\theta)$ be a network with random initialisation $\theta_0$.
1. Train it to $\theta_T$.
2. Prune by magnitude, giving a mask $m$.
3. **Reset the survivors to their original initial values**: $m \odot \theta_0$.
4. Train only that subnetwork.

> **Claim:** the sparse subnetwork $f(x; m\odot\theta_0)$ reaches the accuracy of the full network in the same or
> fewer iterations. With a *random* re-initialisation $m \odot \theta_0'$ it does **not**.

Interpretation: a big dense network is like buying many lottery tickets. Training finds the winning sparse
sub-structure, and the specific initial values matter. For large networks you have to "rewind" to the weights from
early in training ($\theta_k$, small $k$) rather than $\theta_0$ (Frankle et al. 2020). This motivated
**pruning at initialisation** (SNIP, GraSP, SynFlow), which tries to find the ticket *before* training.

---

## 8b. Is pruning just trial and error?

Short answer: **the algorithms are fully deterministic, and the damage of a *small* change is predictable,
often almost exactly. What we cannot do is predict the effect of a *large* combined removal, or what fine-tuning
will repair.** So in practice it is *estimate → remove → measure*, the same loop as tuning embedded firmware.

`lab4_predictability.py` tests this on the 64 output channels of conv2 (loss measured on 2,000 images).

### Part A: remove one channel. Can we predict the damage?

![predicted vs actual](figures/lab4_predicted_vs_actual.png)

| Predictor (computed *before* removing anything) | Rank correlation with actual damage |
|---|---|
| L2 norm of the filter | **−0.10** (useless here, see below) |
| BN \|γ\| | +0.16 |
| 1st-order Taylor $g^\top\delta$ | +0.89 |
| 2nd-order Taylor $g^\top\delta + \tfrac12\delta^\top H\delta$ (exact Hessian) | **+0.998** (mean error 0.00007) |

- For **one** channel, the second-order formula from §5 predicts the real loss change almost perfectly. Nothing
  random: it is calculus.
- **12 of the 64 channels *reduce* the loss when removed** (they were slightly harmful). A magnitude score can
  never say that, because it is always ≥ 0; the gradient term can.
- **Why the filter norm fails here:** conv2 is followed by BatchNorm, which divides by the channel's standard
  deviation. Scaling a filter by 10 gives *exactly* the same output after BN, so $\|W_c\|$ carries **no**
  information about importance. Lesson: a criterion is only meaningful if it is consistent with the architecture.

### Part B: remove many channels. Does damage add up?

![interactions](figures/lab4_interactions.png)

| Channels removed together | Actual ΔL | Sum of one-at-a-time ΔL | 2nd-order with cross terms | Accuracy |
|---|---|---|---|---|
| 1 | −0.0020 | −0.0020 | −0.0020 | 94.15% |
| 8 | +0.0041 | −0.0099 | 0.0000 | 94.35% |
| 16 | +0.0578 | −0.0103 | +0.0263 | 93.65% |
| 32 | +0.2711 | +0.0070 | +0.0663 | 87.70% |
| 56 | +1.2813 | +0.0852 | +0.1347 | 51.35% |

Three reasons prediction breaks down for big removals:
1. **Interactions.** Two channels can be redundant copies: remove either alone and nothing happens, remove both and
   the feature is gone. The sum of individual damages misses this. Mathematically these are the off-diagonal
   Hessian terms $H_{ij}$, and the "with cross terms" curve is better precisely because it includes them.
2. **Taylor is local.** It approximates the loss by a quadratic bowl around the trained weights. Removing 32
   channels is a big jump, far outside where the bowl is accurate (the loss surface is non-convex).
3. **Combinatorics.** Even if every single prediction were exact, the best *set* to remove is a search over
   $2^{64} \approx 1.8\times10^{19}$ subsets for this one small layer. Hence greedy or iterative methods: remove a
   little, re-measure, repeat (§3).

### Part C: but one layer on its own *is* exactly predictable

If you judge a **linear layer** by its own output instead of the final loss, the damage is a closed-form quadratic.
For $Z = WH$ and a weight change $\delta_i$ in row $i$:

$$
\|\Delta Z\|^2 = \sum_i \delta_i^\top \,(H H^\top)\, \delta_i
$$

Lab 4 prunes a random 50% of fc2 and gets predicted $160485.647$ vs measured $160485.672$ (relative difference
$1.6\times10^{-7}$, just float rounding). **This is the trick behind OBS-style methods for LLMs (SparseGPT):** solve
pruning exactly *per layer*, where the maths is exact, and accept a small error in how layers combine.

### And then fine-tuning changes the answer again
After pruning, fine-tuning lets the remaining weights take over the removed ones' job (Lab 2: L2, γ and *random*
channel choice all ended within 0.4% after one epoch). Which specific neuron "matters" is not even unique: train the
same network with another random seed and the same feature appears in a different channel (networks are symmetric
under permuting their channels). What is reliable is **how much** capacity a layer needs, not **which** neuron.

| Question | Can we know it beforehand? |
|---|---|
| Damage of removing one weight / channel | **Yes**: 2nd-order Taylor, almost exact (Lab 4A) |
| Damage to one layer's output | **Yes, exactly**: quadratic form (Lab 4C) |
| Damage of removing many at once | Only roughly: interactions + non-locality (Lab 4B) |
| The best subset to remove | No: combinatorial, solved greedily / iteratively |
| Accuracy after fine-tuning | No: must be measured |
| Latency on the real device | No: must be measured (Lab 2, batch 1 vs 64) |

---

## 9. Labs: code and results

All code is in [`code/`](code/). Setup (once, from the repo root):

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
cd 01-pruning/code
../../.venv/bin/python make_concept_figures.py   # diagrams, no training
../../.venv/bin/python lab0_see_channels.py      # real kernels and channels of the trained model
../../.venv/bin/python lab1_unstructured.py      # ~3 min on an M-series Mac (downloads Fashion-MNIST once)
../../.venv/bin/python lab2_structured.py        # ~2 min
../../.venv/bin/python lab3_nm_and_storage.py    # ~1 min
../../.venv/bin/python lab4_predictability.py    # ~30 s: predicted vs actual damage, exact Hessian
```

**Model:** `SmallCNN` on Fashion-MNIST: conv(32) → conv(64) → fc(128) → fc(10), with **421,408 weights**,
**4.24 M MACs** per image, trained for 4 epochs to **91.19%** test accuracy (`common.py`).

### Lab 1: unstructured magnitude pruning from scratch (`lab1_unstructured.py`)
The whole algorithm is about 10 lines (`magnitude_masks`): concatenate all $|w|$, find the threshold with `kthvalue`,
mask = $|w| > \tau$.

![accuracy vs sparsity](figures/lab1_accuracy_vs_sparsity.png)

| Global sparsity | One-shot, no FT | One-shot + 1 epoch FT | Iterative (+1 epoch FT per step) |
|---|---|---|---|
| 50% | 91.41% | 91.63% | 91.66% |
| 70% | 91.27% | 91.11% | 92.14% |
| 80% | 90.69% | 91.83% | 92.22% |
| 90% | 85.00% | 91.45% | 92.02% |
| 95% | 66.22% | 90.60% | 91.53% |
| 98% | 44.70% | 87.81% | 88.87% |

*(No-FT numbers are deterministic. Fine-tuned numbers vary by about ±0.3% between runs because of data shuffling on the GPU.)*

**What it shows:**
- Up to ~80% sparsity you can prune with almost no loss even *without* fine-tuning: the redundancy is real.
- Fine-tuning rescues high sparsity (90%: 85.0% → 91.5%). Iterative pruning is the best at the extreme (98%: 88.9% vs 87.8% one-shot, with only **~8,400 weights** left).
- Honest caveat: some pruned models beat the baseline because fine-tuning adds **extra training epochs** to a baseline trained for only 4. It does *not* mean pruning improves the model; a fair comparison would train the dense model for the same total number of epochs.
- **The catch, measured.** Dense: 0.235 ms (batch 1) / 4.48 ms (batch 64). 90% sparse: 0.235 ms / 4.46 ms. **No speed-up at all.**
- `torch.nn.utils.prune` does the same thing using `weight_orig` + `weight_mask` re-parametrisation, and gives exactly our 42,141 non-zeros and 85.00%.

### Lab 2: channel pruning, physically shrinking the model (`lab2_structured.py`)

![channel importance](figures/lab2_channel_importance.png)

| Channels removed | conv1/conv2 | Weights | MACs | CPU ms (b=1) | CPU ms (b=64) | Acc, no FT | Acc, 2 epochs FT |
|---|---|---|---|---|---|---|---|
| 0% | 32/64 | 421,408 | 4,241,152 | 0.234 | 4.50 | 91.19% | n/a |
| 25% | 24/48 | 312,920 | 2,503,808 | 0.233 | 3.33 | 83.21% | 91.41% |
| 50% | 16/32 | 206,736 | 1,218,048 | 0.196 | 2.20 | 59.97% | 90.41% |
| 75% | 8/16 | 102,856 | 383,872 | 0.173 | 1.16 | 38.41% | 89.32% |

![trade-off](figures/lab2_tradeoff.png)

**What it shows:**
- 50% of channels gives **3.5× fewer MACs** (the $(1-p)^2$ effect from §4.2) and **2× faster** at batch 64.
- At **batch 1** latency barely moves: for a model this small, PyTorch's per-layer Python/dispatch overhead
  dominates, not arithmetic. **Lesson: always benchmark on the real target.** On an MCU there is no framework
  overhead, so latency follows MACs much more closely.
- Latency falls less than MACs (75% pruned: MACs 9% of dense, latency 26%): memory movement and fixed costs remain.
- Structured pruning hurts more before fine-tuning (59.97% at 50%) but recovers to within ~1%.
- Criterion comparison at 50%:

| Criterion | Before FT | After 1 epoch FT |
|---|---|---|
| L2 norm | 59.97% | 90.30% |
| BN gamma | 74.45% | 90.74% |
| random | 48.52% | 90.36% |

  The criterion matters a lot *before* fine-tuning and much less *after*. This matches the finding of
  Liu et al. 2019 ("Rethinking the Value of Network Pruning") that for structured pruning the resulting
  **architecture** matters more than the inherited weights.

### Lab 3: 2:4 sparsity and storage (`lab3_nm_and_storage.py`)

| Pattern (conv2 + fc1 + fc2) | No FT | 1 epoch FT |
|---|---|---|
| Unstructured 50% | 88.82% | 91.63% |
| 2:4 semi-structured | 85.28% | 91.66% |

The 2:4 constraint costs accuracy before fine-tuning but nothing after, and in exchange the hardware gets a
regular pattern it can accelerate. Example mask (each group of 4 keeps exactly 2): `1 0 0 1 | 1 0 0 1`.

---

## 10. Link to my research: on-device learning

My main interest is **learning on the microcontroller** itself. Pruning ideas show up there directly:
- **Sparse update** (Lin et al., *On-Device Training Under 256KB Memory*, NeurIPS 2022): you cannot afford to
  update every weight on an MCU (no memory for all the gradients and optimizer state), so you update only the most
  important layers / channels and freeze the rest. This is pruning applied to **the backward pass**.
- **Channel pruning before deployment** shrinks the peak activation memory, which is also the memory needed to
  store activations for backprop during on-device training.
- **Pruning + quantization + Huffman coding** = Deep Compression (Han et al., 2016): AlexNet 240 MB → 6.9 MB (35×).
  This is the topic of the next chapter (02 · Quantization).

---

## 11. Questions to test myself

1. Why does a 90%-sparse model run at the same speed as the dense one on a Cortex-M4 with CMSIS-NN? (§4.1, Lab 1)
2. With int8 weights and 16-bit indices, what sparsity do you need before CSR saves any memory? Derive it.
3. You remove 50% of channels from every conv layer. Why do the MACs drop to ~25% and not 50%?
4. Derive the OBS saliency $w_q^2 / 2[H^{-1}]_{qq}$ from the constrained problem. What does it reduce to when $H$ is diagonal? And when $H = I$?
5. In Lab 1, why does the global threshold leave conv1 only 7% sparse but fc1 72% sparse?
6. Why do we re-apply the mask after `optimizer.step()` and not only mask the gradient? (hint: Adam)
7. Lab 2: the pruning criterion mattered before fine-tuning but hardly after. What does that suggest?
8. What exactly is reset in the Lottery Ticket experiment, and why does random re-initialisation fail?
9. Why does Wanda multiply by $\|X_j\|$? When would plain magnitude pruning go badly wrong?
10. Draw a conv layer with $C_{in}=3$, $C_{out}=4$, $K=3$. How many kernels, filters and weights does it have? What disappears when you prune output channel 2? (§0)
11. Why is a conv filter's L2 norm useless as an importance score when BatchNorm comes right after it? (§8b)
12. Removing one channel is predictable to 0.998 rank correlation, yet removing 32 is not. Give the three reasons. (§8b)
13. Your target is an STM32 with 256 KB SRAM. Which granularity would you choose, and what would you measure?

**Exercises (code):**
- [ ] Change `magnitude_masks(..., scope="layerwise")` in Lab 1 and compare it with global at 90%.
- [ ] Implement the Zhu & Gupta cubic schedule as a training loop (prune every 100 steps from 0% → 90%).
- [ ] Add the Taylor criterion $|\sum g\,w|$ to `channel_scores` in Lab 2.
- [ ] Train with $\lambda\sum|\gamma|$ (Network Slimming), then prune by γ, and compare with Lab 2's numbers.
- [ ] Lottery ticket: save $\theta_0$, prune at 90%, rewind, retrain; compare with a random re-init.
- [ ] Export the 50%-channel-pruned model to TFLite Micro / ONNX and measure it on a real MCU.

---

## 12. References

- Han, Pool, Tran, Dally. *Learning both Weights and Connections for Efficient Neural Networks.* NeurIPS 2015.
- Han, Mao, Dally. *Deep Compression.* ICLR 2016.
- LeCun, Denker, Solla. *Optimal Brain Damage.* NeurIPS 1990.
- Hassibi, Stork. *Second Order Derivatives for Network Pruning: Optimal Brain Surgeon.* NeurIPS 1993.
- Zhu, Gupta. *To prune, or not to prune.* 2017 (gradual schedule).
- Liu et al. *Learning Efficient Convolutional Networks through Network Slimming.* ICCV 2017.
- Molchanov et al. *Importance Estimation for Neural Network Pruning.* CVPR 2019.
- He, Zhang, Sun. *Channel Pruning for Accelerating Very Deep Neural Networks.* ICCV 2017.
- He et al. *AMC: AutoML for Model Compression and Acceleration on Mobile Devices.* ECCV 2018.
- Frankle, Carbin. *The Lottery Ticket Hypothesis.* ICLR 2019.
- Liu et al. *Rethinking the Value of Network Pruning.* ICLR 2019.
- Frantar, Alistarh. *SparseGPT.* ICML 2023.  ·  Sun et al. *Wanda: A Simple and Effective Pruning Approach for LLMs.* ICLR 2024.
- Fang et al. *DepGraph: Towards Any Structural Pruning.* CVPR 2023 (Torch-Pruning library).
- Lin et al. *On-Device Training Under 256KB Memory.* NeurIPS 2022.
- Course: MIT 6.5940 EfficientML.ai, Lectures 3–4 (Pruning and Sparsity), https://efficientml.ai
