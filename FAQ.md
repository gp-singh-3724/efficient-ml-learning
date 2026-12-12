# FAQ

Questions I asked while learning, with the answers. Grouped by topic, newest at the bottom of each topic.
Each answer links to the chapter section that covers it in depth.

**Topics:** [Resources](#resources) · [Pruning](#pruning) · [Hardware](#hardware) · [Sensors](#sensors) · [Neural network basics](#neural-network-basics) · [Learning and gradient descent](#learning-and-gradient-descent)

---

## Resources

### Q: Which MIT lectures cover quantization (and the rest of efficient ML)?
*Asked 12 Dec 2026*

```mermaid
flowchart LR
    A["L3–4 Pruning<br/>(01-pruning)"] --> B["L5–6 Quantization<br/>(next chapter)"]
    B --> C[L7–8 NAS]
    C --> D[L9 Distillation]
    D --> E["L10–11 TinyML on MCUs<br/>MCUNet"]
```

**MIT 6.5940 "TinyML and Efficient Deep Learning" (EfficientML.ai)** by Prof. Song Han. It is the standard course
for this whole repo. Quantization is lectures 5 and 6; pruning is lectures 3 and 4.

| Lecture | Link |
|---|---|
| Full course playlist | https://www.youtube.com/playlist?list=PL80kAHvQbh-pT4lCkDT53zT8DKmhE0idB |
| Lecture 5: Quantization Part I (Fall 2024) | https://www.youtube.com/watch?v=ymAzUz3qlIA |
| Lecture 5: Quantization Part I (Fall 2023) | https://www.youtube.com/watch?v=TSc_BibWRhM |
| Lecture 6: Quantization Part II (Fall 2023, Zoom) | https://www.youtube.com/watch?v=n72ndSimkB8 |
| Slides and labs | https://efficientml.ai |
| Newer recordings | https://www.youtube.com/@MITHANLab/videos |

Note: **quantization** (storing weights in fewer bits, e.g. int8) is different from **quantum computing**.


### Q: Which playlist is good for deep learning, including the mathematics?
*Asked 12 Dec 2026*

```mermaid
flowchart LR
    S["1. SEE IT<br/>3Blue1Brown<br/>~3 h"] --> B["2. BUILD IT<br/>Karpathy Zero to Hero<br/>~15 h"]
    B --> P["3. PROVE IT<br/>Prince UDL book +<br/>Strang 18.065 + MML book"]
    P --> A["4. APPLY IT<br/>Stanford CS231n"]
    A --> E["Then: MIT 6.5940<br/>EfficientML.ai"]
    M["Core maths: linear algebra · vector calculus ·<br/>probability · optimisation"] -.-> B
    M -.-> P
```

There is no single playlist that is best at both intuition and mathematics, so combine them in this order:
**see it → build it → prove it → apply it.**

| Step | Resource | Why | Length |
|---|---|---|---|
| 1. See it | **3Blue1Brown, "Neural networks"**: [playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) | Visual intuition for neurons, gradient descent and backprop. Chapter 4 is the **backpropagation calculus**. | ~3 h |
| 2. Build it | **Andrej Karpathy, "Neural Networks: Zero to Hero"**: [playlist](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) · [code](https://github.com/karpathy/nn-zero-to-hero) | Builds an autograd engine (micrograd) from scratch, then up to a GPT. You derive every gradient by hand in code. **The single best course here.** | ~15 h |
| 3. Prove it (book) | **Simon Prince, *Understanding Deep Learning*** (MIT Press 2023, free): [udlbook.com](https://udlbook.com) · [GitHub](https://github.com/udlbook/udlbook) | The clearest *mathematical* DL textbook: loss functions from maximum likelihood, backprop with matrices, initialisation, why deep networks generalise. Has Python notebooks. | per chapter |
| 3. Prove it (maths base) | **MIT 18.065, Gilbert Strang, *Matrix Methods in Data Analysis, Signal Processing, and Machine Learning***: [playlist](https://www.youtube.com/playlist?list=PLUl4u3cNGP63oMNUHXqIUcrkS2PivhN3k) | Linear algebra *for* ML: SVD, low-rank approximation (a compression method!), gradient descent, SGD, backprop and CNN lectures. | 34 lectures |
| 3. Reference | **Deisenroth, Faisal, Ong, *Mathematics for Machine Learning*** (free PDF): [mml-book.com](https://mml-book.com) | Fill gaps: Ch. 2–4 linear algebra, **Ch. 5 vector calculus** (the maths of backprop), Ch. 6 probability, Ch. 7 optimisation. | as needed |
| 4. Apply it | **Stanford CS231n, *Deep Learning for Computer Vision*** (2025): [playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) · [course site](https://cs231n.stanford.edu) | CNNs in depth, the models we prune and quantize. Its assignments (backprop through conv and BatchNorm by hand) are excellent maths practice. | ~18 lectures |
| Then | **MIT 6.5940 EfficientML.ai** (see the first question above) | Making those networks small and fast: pruning, quantization, TinyML. | |

**The core maths to master** (in order):
1. Linear algebra: matrix multiply as a linear map, rank, eigen-decomposition, SVD.
2. Multivariable calculus: gradients, the Jacobian, the **chain rule for vectors**. Backprop is the chain rule applied efficiently.
3. Probability: likelihood. Cross-entropy loss *is* negative log-likelihood.
4. Optimisation: gradient descent, SGD, momentum, Adam; the Hessian and curvature (used in [pruning §5](01-pruning/README.md#5-criteria-which-weights-to-prune)).

**Suggested pace** at ~6 h/week: 3Blue1Brown (1 week) → Karpathy (6–8 weeks), reading Prince chapters 1–7 and 18.065
alongside → CS231n.


### Q: What about MIT 6.191? (and 6.S191?)
*Asked 12 Dec 2026*

```mermaid
flowchart TB
    subgraph SW["Software track: deep learning"]
      direction LR
      s1["6.S191 Intro to DL<br/>(overview bootcamp)"] --> s2[Karpathy / Prince / CS231n] --> s3[6.5940 EfficientML.ai]
    end
    subgraph HW["Hardware track: chips"]
      direction LR
      h1["6.191 Computation Structures<br/>(gates → RISC-V CPU → caches)"] --> h2["6.5930 Hardware for<br/>Deep Learning"] --> h3[accelerator / co-design]
    end
    s3 -.-> X(("Efficient / edge AI<br/>research"))
    h3 -.-> X
```

The two numbers look alike but are completely different courses.

**MIT 6.S191: *Introduction to Deep Learning*** ([introtodeeplearning.com](https://introtodeeplearning.com), with lecture videos on its YouTube channel)
- A fast, broad **bootcamp**: about 10 lectures plus coding labs. It covers foundations, sequence models and transformers, CNNs,
  generative models, reinforcement learning, and guest talks. It is refreshed every year (2025 edition: March–May).
- **Good for:** a quick map of the whole field and hands-on labs.
- **Not good for:** mathematics. It shows the equations but does not derive them.
- **Where it fits:** watch it *before* Karpathy as a 1–2 week overview, or skip it. It does **not** replace Karpathy +
  Prince + Strang for the maths.

**MIT 6.191 (formerly 6.004): *Computation Structures*** ([6191.mit.edu](https://6191.mit.edu) · free videos of the
2017 version on [MIT OCW](https://ocw.mit.edu/courses/6-004-computation-structures-spring-2017/))
- **Not deep learning: computer architecture from the bottom up.** It starts at transistors, then logic gates,
  combinational and sequential circuits, finite-state machines, RISC-V assembly, a processor you design yourself,
  pipelining, caches, virtual memory and the OS.
- **Very relevant for the hardware side of efficient ML.** It is the foundation for understanding
  [accelerators](#q-what-is-an-accelerator-i-hear-the-word-a-lot), the
  [memory hierarchy and roofline](#q-explain-the-roofline-model-with-a-diagram), and why data movement costs more than compute.
- **Where it fits:** the first step of a hardware track: 6.191 → MIT 6.5930 *Hardware Architecture for Deep
  Learning* (Sze & Emer) → MIT 6.5940 EfficientML.ai.

| | 6.S191 | 6.191 |
|---|---|---|
| Topic | deep learning (software) | computer architecture (hardware) |
| Depth of maths | light | digital logic, not calculus |
| Use it for | an overview of DL | understanding chips, accelerators, memory |

---

## Pruning

### Q: What is pruning, how does it happen, and what is everything related to it?
*Asked 12 Dec 2026* · Full answer: [01-pruning](01-pruning/README.md)

![granularity](01-pruning/figures/concept_granularity.png)

Trained networks are over-parameterised: many weights barely affect the output. Pruning removes the least important
ones, then **fine-tunes** so the remaining weights compensate.

- **Pipeline:** train → score importance → remove the lowest → fine-tune → repeat ([§3](01-pruning/README.md#3-the-pipeline-train--prune--fine-tune))
- **Granularity** (the key decision): unstructured (single weights) → N:M such as 2:4 → kernel → channel. Only
  coarse, structured pruning gives a real speed-up on ordinary hardware such as MCUs and CPUs ([§4](01-pruning/README.md#4-granularity-what-to-prune))
- **Criteria:** all come from one Taylor expansion of the loss: magnitude, Optimal Brain Damage, Optimal Brain Surgeon, first-order Taylor, BN-γ, Wanda ([§5](01-pruning/README.md#5-criteria-which-weights-to-prune))
- **Per-layer ratios:** layers differ in sensitivity: first layer fragile, big FC layers very redundant ([§6](01-pruning/README.md#6-how-much-to-prune-per-layer))
- **Measured in our labs:** 90% of weights removed with accuracy kept after fine-tuning, but **no speed-up** for unstructured sparsity (4.48 → 4.46 ms); 50% channel pruning gives 3.5× fewer MACs and 2× real speed-up

---

### Q: What are channels and kernels? Explain with a picture.
*Asked 12 Dec 2026* · Full answer with diagrams: [§0](01-pruning/README.md#0-background-channels-filters-kernels)

```
 INPUT (C_in = 3 channels)      FILTER 1 = 3 kernels (one per input channel)    OUTPUT
 ┌────────┐ Red   ──────────►   [3×3 kernel] ┐                                  ┌──────┐ channel 1
 │┌────────┐ Green ─────────►   [3×3 kernel] ├─ multiply, add everything ──►  │┌──────┐ channel 2
 └│┌────────┐ Blue ─────────►   [3×3 kernel] ┘   = 1 output pixel            └│┌──────┐ ...
  └│        │                   FILTER 2 → output channel 2                    └│      │ channel C_out
   └────────┘                   ... one filter per output channel               └──────┘
```

| Word | Meaning |
|---|---|
| **Channel** | one 2-D map in a stack. A colour image has 3 (R, G, B); each conv layer outputs one channel per filter |
| **Kernel** | a small 3×3 grid of weights that looks at **one** input channel |
| **Filter** | the set of $C_{in}$ kernels that together produce **one** output channel |
| **Weight tensor** | `[C_out, C_in, K, K]`; our conv2 is `[64, 32, 3, 3]` = 64 filters × 32 kernels = 18,432 weights |

Pruning a **weight** zeros one number; pruning a **kernel** zeros one 3×3 grid; pruning a **channel** deletes a
whole filter, its output map, **and** the matching kernel in every filter of the next layer. That last one is why
channel pruning gives real speed-ups.

![conv anatomy](01-pruning/figures/concept_conv_anatomy.png)

---

### Q: Isn't pruning just "hit and trial"? Can't we determine beforehand which synapse or neuron to remove, and what effect it will have?
*Asked 12 Dec 2026* · Full answer and experiment: [§8b](01-pruning/README.md#8b-is-pruning-just-trial-and-error)

![predicted vs actual](01-pruning/figures/lab4_predicted_vs_actual.png)

**Partly, but much less than it looks.** The algorithms are deterministic, and the effect of a *small* removal can be
calculated in advance. What cannot be predicted is a *large combined* removal, or what fine-tuning will repair.
Measured on our model's 64 conv2 channels (`lab4_predictability.py`):

| Question | Predictable beforehand? | Evidence |
|---|---|---|
| Damage of removing **one** channel | **Yes, almost exactly** | 2nd-order Taylor ranks the real damage with correlation 0.998 |
| Damage to **one layer's** output | **Yes, exactly** | closed-form quadratic: predicted 160485.647 vs measured 160485.672 |
| Damage of removing **many** together | Only roughly | 32 channels: actual ΔL 0.27 vs 0.007 from adding single damages |
| The best **set** to remove | No | 2⁶⁴ ≈ 1.8×10¹⁹ subsets for one small layer |
| Accuracy after fine-tuning, latency on device | No | must be measured |

Why big removals are hard to predict:
1. **Interactions:** redundant channels look harmless alone, but removing both kills the feature (off-diagonal Hessian terms).
2. **Taylor is local:** the quadratic approximation is only valid for small changes.
3. **Combinatorics:** too many subsets, so methods remove a little, re-measure and repeat.

Two extra lessons from the experiment:
- The filter L2 norm was **useless** (−0.10) because BatchNorm follows the conv and cancels out the filter's scale.
- 12 of 64 channels **reduced** the loss when removed, which magnitude scores can never detect.

In practice pruning is **estimate with maths → remove a little → measure → repeat**, like tuning embedded firmware.

---

## Hardware

### Q: What is an accelerator? I hear the word a lot.
*Asked 12 Dec 2026*

![accelerator](faq/figures/accelerator.png)

An **accelerator** is hardware built to do **one kind of computation** much faster and with much less energy than a
general-purpose CPU. You trade flexibility for efficiency.

Embedded engineers already use small ones: the **AES/crypto engine**, **CRC unit** or **DMA controller** in a
microcontroller. The CPU *could* do that work in software, but dedicated hardware does it faster and cheaper.
An **AI accelerator** is the same idea for neural networks.

**Why neural networks suit accelerators so well**
- ~90%+ of the work is one operation: **multiply-accumulate (MAC)**, `acc += w * x`, inside matrix multiplies and convolutions.
- The work is **regular and predictable**: no data-dependent branches, so it is easy to parallelise.
- A CPU spends most of its energy on *overhead*: fetching and decoding instructions, caches, branch prediction.
  The arithmetic itself is tiny.

**Energy per operation** (45 nm, Horowitz ISSCC 2014). Moving data costs far more than computing:

| Operation | Energy |
|---|---|
| 8-bit integer add | 0.03 pJ |
| 32-bit float multiply | 3.7 pJ |
| 32-bit read from small on-chip SRAM (8 KB) | 5 pJ |
| 32-bit read from off-chip DRAM | **640 pJ** (~170× a multiply) |

So an accelerator has two jobs:
1. Put **many MAC units side by side**.
2. Keep data in **small local memories and reuse it**, so it rarely touches DRAM.

**Classic design: the systolic array** (Google TPU)

```
 weights are loaded into the grid once and stay there ("weight stationary")

  x0 ─►[MAC]─►[MAC]─►[MAC]─►[MAC]─►      each [MAC]: acc += w * x
         │      │      │      │          then passes x to the right
  x1 ─►[MAC]─►[MAC]─►[MAC]─►[MAC]─►      and the partial sum down
         │      │      │      │
  x2 ─►[MAC]─►[MAC]─►[MAC]─►[MAC]─►      every value read from memory
         │      │      │      │          is reused by a whole row/column
         ▼      ▼      ▼      ▼
       outputs (partial sums flow down)
```

A 4×4 grid does 16 MACs per clock cycle with no instruction fetching. The TPU v1 had a 256×256 grid: 65,536 MACs per cycle.

**Examples, from big to tiny**

| Type | Examples | Where |
|---|---|---|
| GPU (general parallel processor) | NVIDIA A100/H100, with *tensor cores* for matrix maths | data centres |
| ASIC for AI (fixed-function chip) | Google TPU, AWS Inferentia | data centres |
| NPU in phones / SoCs | Apple Neural Engine, Qualcomm Hexagon | phones, laptops |
| Edge accelerators | Google Coral Edge TPU, NVIDIA Jetson | cameras, robots |
| **microNPU next to an MCU** | **Arm Ethos-U55/U65** (with Cortex-M55/M85), **STM32N6** Neural-ART | **TinyML: the target of this repo** |
| FPGA (reconfigurable logic) | AMD/Xilinx, Intel/Altera | prototypes, custom pipelines |

**Numbers people quote**
- **TOPS:** tera (10¹²) operations per second.
- **TOPS/W:** efficiency, which matters most on the edge.
- **Utilisation:** the fraction of the MAC units actually busy. A big TOPS number is useless if memory cannot feed the units.

**Link to pruning** ([01-pruning §4](01-pruning/README.md#4-granularity-what-to-prune))
- Our 90%-sparse model was not faster because ordinary hardware still multiplies the zeros. Speed from sparsity
  needs an accelerator that can **skip zeros**: e.g. EIE (Han et al., 2016), or NVIDIA's **2:4 sparse tensor cores**.
- Designing the model and the hardware together is called **hardware–software co-design**, a major research area
  (MIT HAN Lab, Song Han; Eyeriss, Vivienne Sze).

**Learn more**
- Sze, Chen, Yang, Emer. *Efficient Processing of Deep Neural Networks* (book, 2020), and the tutorial paper of the same name (Proc. IEEE 2017).
- MIT 6.5930/6.5931 *Hardware Architecture for Deep Learning* (Sze and Emer).

---

### Q: What is a MAC? Is it a good metric to measure?
*Asked 12 Dec 2026*

![MAC](faq/figures/mac.png)

**MAC = multiply-accumulate**: one multiplication added into a running sum.

```
acc = acc + w * x        ← 1 MAC  (= 2 FLOPs: one multiply + one add)
```

A neuron's output $y = \sum_{j=1}^{n} w_j x_j$ costs $n$ MACs. Almost all neural-network compute is MACs.
Watch out: some papers say "FLOPs" when they mean MACs, so check whether a number has been multiplied by 2.

**How to count them** (implemented in `01-pruning/code/common.py → count_macs`):

$$
\text{Conv: } C_{out}\cdot C_{in}\cdot K_h\cdot K_w\cdot H_{out}\cdot W_{out} \qquad\quad
\text{Linear: } n_{in}\cdot n_{out}
$$

A conv kernel is reused at every output position, so convs have **few weights but many MACs**. A linear layer uses each
weight exactly once, so it has **many weights but few MACs**. Our SmallCNN shows this dramatically:

| Layer | MACs | % of MACs | Weights | % of weights | MACs per byte moved |
|---|---|---|---|---|---|
| conv1 | 225,792 | 5.3% | 288 | 0.1% | 2.2 |
| conv2 | 3,612,672 | **85.2%** | 18,432 | 4.4% | **24.2** |
| fc1 | 401,408 | 9.5% | 401,408 | **95.3%** | 0.2 |
| fc2 | 1,280 | 0.0% | 1,280 | 0.3% | 0.2 |
| **Total** | **4,241,152** | | **421,408** | | |

So **pruning fc1 makes the model smaller** (Flash/storage), while **pruning conv2 makes it faster** (compute).
These are different goals, and "parameters" and "MACs" measure different things.

**Is MAC count a good metric? Useful, but only a proxy.**

Good:
- Hardware-independent and exact: you can compute it on paper, before building anything.
- Good for comparing architectures, and a fair proxy for compute on simple hardware (e.g. a Cortex-M MCU with no big caches).

Misleading, because it ignores:
1. **Memory traffic.** A DRAM read costs ~170× a multiply. fc1 does only **0.2 MACs per byte** it moves (memory-bound), while
   conv2 does 24 (compute-bound). Equal MACs can take very different time and energy. The **roofline model** uses exactly
   this ratio ("arithmetic intensity") to tell which limit you hit.
2. **Parallelism and utilisation.** Depthwise convs (MobileNet) have very few MACs but little data reuse, so they often run
   far below the hardware's peak. MobileNetV2 has ~14× fewer MACs than ResNet-50 but is nowhere near 14× faster on a GPU.
3. **Non-MAC operations:** BatchNorm, activations, pooling, data layout changes and framework overhead count as 0 MACs, but cost time.
4. **Sparsity.** Zeros still count as executed MACs unless the hardware skips them.

Our own labs show the gap ([01-pruning §9](01-pruning/README.md#9-labs-code-and-results)):

| Change | Effect on MACs | Effect on measured CPU latency |
|---|---|---|
| 90% unstructured pruning | 90% fewer *useful* MACs | **0% faster** (zeros still multiplied) |
| 75% channel pruning, batch 64 | MACs down to 9% | latency down to 26% |
| 75% channel pruning, batch 1 | MACs down to 9% | latency down to only 74% (framework overhead dominates) |

**What to report instead:** MACs **and** parameters **and** peak memory (on an MCU, peak SRAM for activations) **and** the
latency and energy **measured on the target device**. MCU work such as MCUNet (MIT HAN Lab) optimises MACs together
with peak SRAM for exactly this reason.

---

### Q: Explain the roofline model with a diagram.
*Asked 12 Dec 2026* · Figure code: [`faq/make_faq_figures.py`](faq/make_faq_figures.py)

The roofline model answers: **"How fast *can* this layer run on this chip, and what is holding it back:
compute or memory?"** (Williams, Waterman, Patterson, 2009).

Every chip has two limits:
- **Peak compute** $\pi$: the most MACs per second its arithmetic units can do.
- **Memory bandwidth** $\beta$: the most bytes per second it can move from memory.

Every layer has one number, its **arithmetic intensity**: how much work it does per byte it moves.

$$
I = \frac{\text{MACs}}{\text{bytes moved}}
\qquad\qquad
\boxed{\;P_{\text{attainable}} = \min\left(\pi,\; \beta \cdot I\right)\;}
$$

If a layer does $I$ MACs per byte and memory delivers $\beta$ bytes/s, memory can feed at most $\beta I$ MACs/s.
Whichever limit is lower wins. Plotted on log-log axes this is a sloped line followed by a flat roof:

![roofline](faq/figures/roofline.png)

*(Example device with peak 100 GMAC/s and bandwidth 10 GB/s; illustrative numbers, not a specific chip. The points are
our SmallCNN layers, fp32, with each tensor moved once.)*

**How to read it**
- **Ridge point** $I^* = \pi / \beta$ (here 10 MACs/byte): the intensity needed to keep the compute units busy.
- **Left of the ridge: memory-bound.** The arithmetic units sit idle waiting for data. A faster processor does **not**
  help; only fewer bytes or more reuse do.
- **Right of the ridge: compute-bound.** Data arrives fast enough; only fewer MACs or more MAC units help.

**Our layers on it**

| Layer | Intensity (MACs/byte) | Bound | What would help |
|---|---|---|---|
| fc1, batch 1, fp32 | 0.25 | memory (2.5% of peak) | fewer bytes: quantization, pruning *with* sparse storage, batching |
| conv1 | 2.2 | memory | more reuse (bigger tiles, fused layers) |
| conv2 | 24.2 | compute | fewer MACs: channel pruning |
| fc1, **batch 64** | 10.5 | at the ridge | each weight is loaded once and used 64 times |
| fc1, **int8 weights** | 1.0 | memory, but 4× faster | 4× fewer bytes per MAC |

**This explains our earlier results**
- A fully-connected layer at batch 1 reads each weight for just one MAC. It is always memory-bound, which is why
  Flash/SRAM bandwidth, not the CPU, limits MCU inference of FC-heavy models.
- **Batching** moves fc1 from 0.25 to 10.5 MACs/byte, which is why batch 64 behaved so differently from batch 1 in Lab 2.
- **Quantization** (next chapter) moves points to the right by cutting bytes: fp32 → int8 is 4× more intensity.
- **Unstructured pruning without sparse support** changes nothing: the zeros are still loaded and multiplied, so the point does not move.
- **Pruning a compute-bound layer (conv2)** cuts MACs and directly lowers time. Pruning a memory-bound layer only helps if it also cuts the bytes moved.

**Limits of the model:** it is an *upper bound*. Real code sits below the roof (cache misses, poor tiling, framework
overhead). There are several roofs at once: DRAM, then L2/SRAM, then registers. Each memory level has its own sloped line.

---

## Sensors

### Q: What is a LiDAR sensor?
*Asked 12 Dec 2026* · Figure code: [`faq/make_faq_figures.py`](faq/make_faq_figures.py)

**LiDAR = Light Detection And Ranging.** It measures distance with laser light: fire a short laser pulse, time how
long the echo takes to come back, and turn that time into a distance. Sweep the beam in many directions and you get
a **3-D point cloud** of the surroundings. It is like radar, but with light instead of radio waves.

![lidar](faq/figures/lidar.png)

**1. Time of flight (ToF), the basic principle**

$$
d = \frac{c\,t}{2} \qquad (c = 3\times10^8 \text{ m/s};\ \div 2 \text{ because the light goes there and back})
$$

- An object 100 m away gives an echo after **667 ns**.
- **1 cm** of range resolution needs about **67 ps** of timing precision. That is why LiDAR needs very fast detectors
  (APDs, avalanche photodiodes, or SPADs, single-photon avalanche diodes) and precise timing circuits (TDCs, time-to-digital converters).

**2. From distances to a point cloud**

Each measurement is (distance $r$, horizontal angle $\alpha$, vertical angle $\omega$). Converting to x, y, z:

$$
x = r\cos\omega\cos\alpha,\qquad y = r\cos\omega\sin\alpha,\qquad z = r\sin\omega
$$

A spinning automotive LiDAR with 64–128 stacked laser beams produces on the order of **a million points per second**.
Each point is (x, y, z, intensity of the echo).

**3. Main types**

| Type | How the beam is steered | Notes |
|---|---|---|
| Mechanical spinning | the whole laser/detector head rotates | 360° view; the classic self-driving "bucket" on the roof |
| MEMS mirror | a tiny vibrating mirror scans the beam | solid-state-ish, cheaper, limited field of view |
| Flash | one wide pulse lights the whole scene; a detector array images it | no moving parts; short range (e.g. phones) |
| FMCW | continuous laser with a frequency sweep instead of pulses | measures distance **and** speed directly (Doppler) |

In FMCW the echo is mixed with the outgoing light. Distance appears as a beat frequency, and motion as a Doppler shift:
$f_b = \frac{2d}{c}\cdot\frac{B}{T}$ (sweep bandwidth $B$ over time $T$) and $f_D = \frac{2v}{\lambda}$.

**Wavelength:** 905 nm (cheap silicon detectors, but power is limited by eye safety) or 1550 nm (eye-safe at higher
power, so longer range, but needs costlier InGaAs detectors).

**4. Compared with other sensors**

| | Camera | Radar | LiDAR |
|---|---|---|---|
| Measures | colour, texture | distance + speed | precise 3-D shape |
| Depth accuracy | poor (must be inferred) | ~decimetres | **~centimetres** |
| Darkness | struggles | fine | fine (it brings its own light) |
| Fog, rain, dust | poor | **best** | degraded |
| Cost | lowest | low | highest (falling) |

That is why self-driving cars combine all three (**sensor fusion**).

**5. Where it is used**
Self-driving cars and robots (obstacle detection, mapping and localisation), drones, surveying and forestry,
the iPhone/iPad Pro "LiDAR Scanner" (a small ToF array for AR and autofocus), and robot vacuums.

**6. Why it matters for edge AI (the link to this repo)**
- **Huge data, tight latency.** A million points per second must be processed on the vehicle or robot, in
  milliseconds, within a power budget: a classic edge-AI problem.
- **Point clouds are naturally sparse.** Divide space into voxels (3-D pixels) and most of them, often over 90%, are
  empty. Networks use **sparse convolution**, which computes only where points exist. This is the sparsity idea from
  [pruning](01-pruning/README.md), now in the *data* instead of the weights, and it again needs hardware that skips
  zeros ([accelerators](#q-what-is-an-accelerator-i-hear-the-word-a-lot)). MIT HAN Lab's TorchSparse library and
  PointAcc accelerator are built for this.
- **Typical networks:** PointNet / PointNet++ (directly on points), voxel-based detectors (VoxelNet, SECOND),
  PointPillars (turns the cloud into a 2-D "pseudo-image" so ordinary fast 2-D convs can be used).
- **Try it on a microcontroller:** small ToF sensors such as ST's **VL53L5CX** (8×8 multi-zone ranging over I²C, a
  few metres of range) are a cheap way to experiment with depth data and TinyML on an MCU.

---

## Neural network basics

*Questions after 3Blue1Brown Chapter 1. Full answers with maths, figures and the experiment code are in the
[study guide discussion](00-foundations/01-3b1b-neural-networks/README.md#discussion-my-questions-after-chapter-1). Numbers below are measured on MNIST.*

### Q: How do we decide the number of neurons and layers? Is accuracy related to it?
*Asked 12 Dec 2026*

![width and depth](00-foundations/01-3b1b-neural-networks/figures/q1_width_depth.png)

There is no formula. Theory says *one* wide-enough hidden layer can approximate any function (universal approximation),
and depth makes some functions exponentially cheaper. In practice the size is set by task complexity, the amount of data
(too many parameters → overfitting), the budget (memory, latency, energy: decisive on an MCU), proven starting
architectures, and search (grid / random search, NAS). Measured: 1 hidden layer with 2 → 16 → 128 → 512 neurons gives
56.7% → 92.7% → 96.4% → 97.5% (diminishing returns). Going from 2 to 6 layers of 16 gave *no* gain (92.4% → 89.6%) on this easy task.

### Q: What do layers and neurons represent? What does an activation value mean?
*Asked 12 Dec 2026*

![representations](00-foundations/01-3b1b-neural-networks/figures/q2_representations.png)

A **neuron is a feature detector**: its weights define a pattern, and its **activation (0–1) is how strongly that pattern
is present in the current input**. A **layer is a new description of the input**: 784 pixel values → 16 feature
strengths → 10 digit scores. Activations are **computed, never chosen**: they change with every input. What training
chooses are the weights and biases.

### Q: How does one layer affect the next?
*Asked 12 Dec 2026*

![weighted vote](faq/figures/weighted_vote.png)

Each neuron takes a **weighted vote** of all neurons in the previous layer: $a_j = \sigma(\sum_k w_{jk} a_k + b_j)$.
A positive weight excites, a negative weight inhibits, and the size is the strength. Features flow forward; during
training the blame for errors flows backward. Across layers the sensitivities multiply, which is why gradients can vanish.

### Q: Are weights like radio knobs we tune to find the station?
*Asked 12 Dec 2026*

![knobs and gradient](faq/figures/knobs_gradient.png)

Yes for **weights and biases** (13,002 knobs); no for **activations**, which are the *sound*, produced by the knobs plus the
input. The differences: all knobs are tuned together, one setting must work for all 60,000 images, and trying settings
is impossible ($10^{13002}$ combinations). The **gradient** tells every knob at once which way to turn, for the cost of
about one forward plus one backward pass.

### Q: How do we choose the weights? Are they random?
*Asked 12 Dec 2026*

![initialisation](00-foundations/01-3b1b-neural-networks/figures/q5_initialisation.png)

They **start random, at a carefully derived scale**, then training sets them. All-zero start: the neurons stay identical
forever (symmetry), giving 24.2%. Tiny start: 20.9%. Too large: 89.2%. **Scaled $\mathcal{N}(0, 1/n_{in})$ (Xavier): 93.7%.**
The scale comes from $\operatorname{Var}(z) = n\operatorname{Var}(w)\,\mathbb{E}[a^2]$, chosen so signals keep the same size in
every layer ($2/n_{in}$, called He initialisation, for ReLU).

### Q: Why sigmoid, and why did we move to ReLU? Is it hit and trial?
*Asked 12 Dec 2026*

![vanishing gradient](00-foundations/01-3b1b-neural-networks/figures/q6_vanishing_gradient.png)

Some nonlinearity is required: without it the layers collapse into one linear map (measured 92.1% ≈ linear 91.8%).
The sigmoid was chosen for reasons: it is a smooth version of the on/off step (so it is differentiable), it saturates like
a neuron's firing rate, and it can be read as a probability. But its slope is at most 0.25, and backprop multiplies
slopes layer by layer. In a 10-layer net the first layer's gradient was **10⁸× smaller** than the last, and it learned
nothing (11.3%). ReLU's slope is exactly 1 when active, so the same network reaches 95.5%. It is also cheaper (a single
comparison, no $e^x$) and int8-friendly. This was analysed mathematically, then confirmed by experiment: not trial and error.

### Q: Why do we need a bias? Is it the same for every neuron?
*Asked 12 Dec 2026*

![bias](00-foundations/01-3b1b-neural-networks/figures/q7_bias.png)

The bias is the neuron's **threshold**: it fires when $\sum w a > -b$, so the bias shifts the decision boundary away from
the origin. A single neuron cannot learn "fire when x > 3" without one. **Every neuron has its own learned bias** (42 in
the video's network). On MNIST, removing them barely mattered (90.46% vs 90.41%) because other neurons compensate, but
they cost almost nothing, so they are kept. They are dropped only when BatchNorm follows, because its shift does the same job.

### Q: Is deep learning just hit and trial?
*Asked 12 Dec 2026*

```mermaid
flowchart LR
    T["THEORY<br/>chain rule, variance,<br/>approximation theorems"] --> H["HYPOTHESIS<br/>e.g. 'sigmoid gradients<br/>vanish in deep nets'"]
    H --> E["CONTROLLED EXPERIMENT<br/>change ONE thing"]
    E --> M["MEASURE<br/>accuracy, gradients,<br/>latency"]
    M -->|explains / confirms| T
    M -->|surprise: new open question| H
```

No. It is an **experimental science guided by mathematics**, like embedded engineering (datasheet theory plus bench
measurement). Backprop, weight-init scaling, the need for nonlinearity and ReLU's advantage are **derived**. Universal
approximation is **proved**. Architecture size, learning rates and why huge networks generalise are still mostly
**empirical**, but studied systematically (controlled experiments, hyperparameter search, scaling laws that predicted
GPT-4's loss from models trained with 10,000× less compute).

---

## Learning and gradient descent

*Questions after 3Blue1Brown Chapter 2. Full answers with derivations and experiment code: [study guide](00-foundations/01-3b1b-neural-networks/README.md#discussion-my-questions-after-chapter-2).*

### Q: Is minimising the cost the final goal? Do we need the global minimum? How does gradient descent work in n dimensions? How are overfitting and underfitting handled?
*Asked 13 Dec 2026*

![saddle](00-foundations/01-3b1b-neural-networks/figures/q2a_saddle.png)

- **The cost is a stand-in.** The real goal is doing well on *unseen* data. The lowest training cost can even be the worst
  answer (memorising).
- **The global minimum is not needed.** In $n$ dimensions a flat point is a minimum only if the cost curves up in *all* $n$
  directions (probability about $2^{-n}$, i.e. 1 in $10^{3914}$ for 13,002 knobs). Most flat points are **saddles**, which
  descent can leave; SGD's noise helps (149 → 55 steps to escape in our test). Training the same network from 8 random
  starts gave 8 *different* weight vectors (far apart, with a hill between them) but **93.20% ± 0.24%**, practically identical.
- **n dimensions:** the same rule with vectors, $w \leftarrow w - \eta\nabla C$. $-\nabla C$ is the steepest way down (Cauchy–Schwarz).
  Each step lowers the cost if $\eta < 2/\lambda_{max}$, where $\lambda_{max}$ is the steepest curvature (measured: 0.39
  converges, 0.41 diverges when the limit is 0.4).
- **Underfitting** (training and test error both high) → bigger model, train longer. **Overfitting** (training ≪ test
  error) → more data, augmentation, weight decay, dropout, early stopping on a validation set. Measured: without
  regularisation the test cost rose 0.42 → 0.72 while the training cost hit 0.00003; with weight decay it stayed at 0.40.

![overfitting](00-foundations/01-3b1b-neural-networks/figures/q2d_polynomial.png)

### Q: What does gradient descent correspond to in the brain? Does the brain minimise a cost?
*Asked 13 Dec 2026*

![feedback alignment](00-foundations/01-3b1b-neural-networks/figures/q2e_feedback_alignment.png)

Weights correspond to **synapse strengths**, and learning to **synaptic plasticity**. Whether the brain does backprop is
**an open question**: backprop needs errors sent back through the *same* weights (the "weight transport problem"), a
non-local error signal and separate forward/backward phases. The brain does show error-driven learning: dopamine signals
*reward prediction error* (Schultz 1997), and **predictive coding** theories say the brain minimises prediction error.
Our test of **feedback alignment** (errors sent back through *random* fixed wiring, which is more brain-like) reached
**92.5%** vs backprop's 97.2%; with no error reaching the hidden layers, only 62.1%. So exact backprop is not required.
In artificial networks we need gradient descent because nothing else can tune 13,002+ knobs efficiently.

### Q: Is this cost minimisation what we call "learning"?
*Asked 13 Dec 2026*

```mermaid
flowchart LR
    D["training data"] --> O["OPTIMISATION<br/>small training cost"]
    O --> G{"small cost on NEW data too?"}
    G -- yes --> L["LEARNING ✓"]
    G -- no --> M["MEMORISING ✗"]
```

Almost: **learning = optimisation + generalisation.** Training minimises the average cost on the training set (empirical
risk $\hat R$). Learning means the cost on *all possible* data (true risk $R$) is also small. Our experiments split the two
apart: with **random labels** the training cost went to ~0 while test accuracy stayed at 10.6% (minimisation *without*
learning), and when overfitting, the training cost fell while the test cost rose. Cost minimisation is the *mechanism*;
learning is confirmed only on data the model never saw.
