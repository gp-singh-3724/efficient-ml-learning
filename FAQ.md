# FAQ

Questions I asked while learning, with the answers. Grouped by topic, newest at the bottom of each topic.
Each answer links to the chapter section that covers it in depth.

**Topics:** [Resources](#resources) · [Pruning](#pruning) · [Hardware](#hardware) · [Sensors](#sensors) · [Compression pipelines](#compression-pipelines) · [Brain and efficiency](#brain-and-efficiency) · [Quantum](#quantum)

> Deep-learning fundamentals (neural networks, gradient descent, backprop, DL learning resources) have their own FAQ in
> the sister repo **[deep-learning-foundations](https://github.com/gp-singh-3724/deep-learning-foundations/blob/main/FAQ.md)**.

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


### Q: Give me a framework to read a research paper and understand it as well as possible.
*Asked 21 Dec 2026. Full method and a note template: [papers/](papers/README.md)*

```mermaid
flowchart LR
    P1["Pass 1 · 10 min<br/>abstract, intro, headings,<br/>conclusion → five Cs"] --> P2["Pass 2 · 1 h<br/>figures first, method<br/>as a pipeline → 3 sentences"]
    P2 --> M["Maths pass<br/>derive the key equation,<br/>every symbol with its shape"]
    M --> P3["Pass 3 · rebuild<br/>reproduce ONE number<br/>in my own code"]
    P3 --> O["3 open questions<br/>+ 1 idea → IDEAS.md"]
```

**Keshav's three-pass method** (*How to Read a Paper*, 2007), plus two passes for depth:

| Pass | Time | Read | Leaves me with |
|---|---|---|---|
| 1. Bird's-eye | 5–10 min | title, abstract, intro, headings, conclusion | the five Cs: Category, Context, Correctness, Contributions, Clarity; read on or stop |
| 2. Content | ~1 h | **figures and tables first**, then the method as a pipeline; skip proofs | a 3-sentence summary in my own words: problem, key idea, evidence |
| Maths | 30–60 min | the ONE key equation | a derivation on paper with every symbol's shape, checked numerically |
| 3. Rebuild | hours | everything, as if re-implementing | one reproduced number or figure, and the hidden assumptions it exposed |

**Test of understanding:** if I can't write the 3-sentence summary without looking, or can't say what the main
figure compares, I haven't understood the paper yet.

**Read critically** (efficient ML especially): Is the comparison at equal accuracy and budget, with tuned baselines?
Is latency *measured on hardware* or only counted in FLOPs / MACs? Several seeds? An ablation showing which part
causes the gain? Only small datasets? What did they not report?

**What every paper leaves behind:** a note from the [template](papers/TEMPLATE.md), **three questions it does
not answer** (the seeds of research), and **one extension idea** logged with a prediction in [IDEAS.md](IDEAS.md).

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

### Q: What is ESP-IDF?
*Asked 19 Dec 2026, while setting up an ESP32-S3-N16R8 board*

```mermaid
flowchart LR
    subgraph MAC["on the Mac: ESP-IDF"]
        C["my C code<br/>main.c with app_main()"] --> B["idf.py build<br/>CMake + Ninja"]
        K["IDF components<br/>FreeRTOS, drivers (GPIO, UART, SPI, I2C),<br/>Wi-Fi/BLE, esp_timer, heap"] --> B
        CFG["sdkconfig<br/>(menuconfig: flash size,<br/>PSRAM, CPU MHz)"] --> B
        B --> X["xtensa-esp32s3-elf-gcc<br/>cross-compiler"]
        X --> BIN["bootloader.bin<br/>partition-table.bin<br/>app.bin"]
    end
    BIN -->|"idf.py flash<br/>(esptool over USB)"| F["board flash<br/>16 MB"]
    subgraph CHIP["on the ESP32-S3"]
        F --> R["ROM boot → 2nd-stage bootloader<br/>→ start FreeRTOS → app_main() in a task"]
    end
    R -->|"printf over USB"| M["idf.py monitor<br/>(serial terminal)"]
```

**ESP-IDF** = *Espressif IoT Development Framework*: the **official SDK** from Espressif, the company that makes the
ESP32 chips. It is everything needed to turn C code into a program running on the chip:

| Part | What it does | Equivalent in the STM32 world |
|---|---|---|
| **Cross-compiler** (`xtensa-esp32s3-elf-gcc`) | compiles C for the chip's Xtensa LX7 CPU, not for the Mac's ARM CPU | `arm-none-eabi-gcc` |
| **Components** | FreeRTOS, drivers for GPIO / UART / SPI / I2C / ADC, Wi-Fi, Bluetooth, timers, memory allocators, ESP-NN (fast NN kernels) | STM32Cube HAL + middleware |
| **Build system** (`idf.py`, CMake) | builds your code together with the components it needs | CubeIDE / Makefile |
| **Configuration** (`menuconfig` → `sdkconfig`) | chip options: flash size, PSRAM, CPU frequency, log level | CubeMX `.ioc` |
| **Flasher** (`esptool`, via `idf.py flash`) | writes bootloader + partition table + app into the board's flash over USB | ST-Link utility |
| **Monitor** (`idf.py monitor`) | serial terminal showing your `printf`s, decodes crash addresses | a serial terminal |

**Two differences from bare-metal C:**
1. **There is no `main()` to write.** IDF's start-up code runs first: it sets up clocks, memory (including PSRAM), and
   starts the **FreeRTOS** scheduler. It then calls your `app_main()` inside a FreeRTOS task. So you always have an
   RTOS: use `vTaskDelay()` to wait, not a busy loop. (The watchdog resets the chip if a task never yields.)
2. **Everything is a component.** Your `main/` folder is itself a component that lists what it needs
   (`PRIV_REQUIRES esp_timer ...`) in its `CMakeLists.txt`.

**ESP-IDF vs Arduino:** the Arduino core for ESP32 is a simpler layer **built on top of** ESP-IDF (`setup()` / `loop()`
run inside an IDF task). Arduino is quicker to start with; ESP-IDF gives full control over memory, both cores,
configuration and timing, which is what edge-AI work needs. TensorFlow Lite Micro and ESP-DL for running neural networks on
the ESP32 are both ESP-IDF components.

**The daily loop:**
```bash
. ~/esp/esp-idf/export.sh        # once per terminal: puts idf.py and the compiler on PATH
idf.py set-target esp32s3        # once per project
idf.py build                     # compile
idf.py -p /dev/cu.usbmodem1234561 flash monitor   # write to the board, then watch its output (exit: Ctrl+])
```

### Q: The board has no screen. Where does the output of `printf` appear?
*Asked 19 Dec 2026*

```mermaid
flowchart LR
    P["printf() on the ESP32-S3"] --> U["USB Serial/JTAG unit<br/>inside the chip"]
    U -->|"USB-C cable"| D["Mac: /dev/cu.usbmodem…<br/>(a virtual serial port)"]
    D --> M["a serial terminal reads it<br/>idf.py monitor · screen · Python pyserial"]
    M --> T["text in my Terminal window"]
```

On the **Mac, in a terminal**. `printf` on the chip sends text out over the USB cable. The S3 has a USB-serial unit
built in, so the board shows up on the Mac as a serial port, `/dev/cu.usbmodem1234561`. Nothing appears until
a program on the Mac **opens that port and reads it**:
- `idf.py -p /dev/cu.usbmodem1234561 monitor`: the usual way (interactive; exit with `Ctrl+]`). It can also reset
  the board and decode crash backtraces into file:line;
- `screen /dev/cu.usbmodem1234561 115200`: any plain serial terminal works (exit: `Ctrl+A`, then `K`);
- a short Python script with `pyserial`, to capture output non-interactively.

Output printed **before** the terminal opened the port is lost (no one was listening), which is why test programs
wait ~1 s at start or are reset right after the monitor opens. Only **one** program can hold the port at a time:
close the monitor before flashing again (`idf.py flash monitor` does both in order).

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

## Compression pipelines

### Q: What happens if we train a network, prune it, retrain until we reach the target compression, and then quantize?
*Asked 15 Dec 2026. Full results: [experiments/README.md](experiments/README.md#e01--prune-retrain-quantize-then-reuse-the-quantized-features)*

```mermaid
flowchart LR
    T["train<br/>91.19% · 1,646 KiB"] --> P["prune + retrain<br/>50 → 75 → 90%"]
    P --> Q["quantize<br/>k-means 3-bit"]
    Q --> R["retrain with quantization<br/>(QAT)"]
    R --> F["92.04% · 68 KiB<br/>24× smaller"]
```

It works, and it is essentially **Deep Compression** (Han et al. 2016: 35–49× on AlexNet/VGG). Measured on the
pruning chapter's CNN: pruning to 90% with retraining kept 92.07%. Quantizing to 8 bits is free and 4 bits nearly so.
At 2 bits, **k-means weight sharing** (87.1%) beats evenly spaced levels (23.3%) by far, and one epoch of
**quantization-aware retraining** brings 3-bit to **92.04% at 24× smaller** (quantizing alone gives 8×). Two lessons:
the compression stalls at ~30× because the **index** saying where the nonzeros are (1 bit per weight = 51 KiB)
becomes most of the size; and smaller is not faster unless the hardware supports sparse, low-bit arithmetic.

![prune quantize](experiments/figures/e01_prune_quantize_features.png)

### Q: What if we take the compressed network's hidden layers as a matrix of extracted features, quantize them, and train a new model on those features?
*Asked 15 Dec 2026*

```mermaid
flowchart LR
    X["image<br/>784 B"] --> B["compressed backbone<br/>(frozen)"]
    B --> FM["feature matrix<br/>one row per image"]
    FM --> QF["quantize features<br/>4 bit → 64 B / image"]
    QF --> N["NEW small model<br/>(linear or MLP)"]
```

Measured (backbone: 90% pruned, 4-bit network trained on clothing images):
- **Features survive heavy quantization:** 4-bit features lose almost nothing, and 64 bytes per image is 12× smaller
  than the raw image.
- **On the same task**, the new model matches but cannot beat the original (91.96%): features never hold more
  information than the input.
- **On a new task (digits)** the backbone never saw, early *conv* features give **98.3%** with just a linear model,
  and 97.5% even at 1 bit, vs 92.5% from raw pixels. The late *fc1* features give only 93.2%, because they are
  specialised for clothing.

This idea is **transfer learning / linear probing**. In edge AI it becomes **on-device training** (TinyTL: freeze the
quantized backbone and train only a small head, so no activations need storing), **split computing** (send
quantized features instead of images), and **feature distillation**.

### Q: I meant transfer learning where the new model takes the learned features as new features and then keeps learning itself. How do the options compare?
*Asked 15 Dec 2026. Full results: [experiments/README.md](experiments/README.md#e02--three-ways-for-a-new-model-to-use-the-learned-features-and-keep-learning)*

```mermaid
flowchart LR
    T["compressed teacher<br/>(clothing)"] --> A["A · tiny model learns to<br/>MAKE the features (distillation)"]
    T --> B["B · features as EXTRA input<br/>next to its own"]
    T --> C["C · START from them,<br/>keep training (fine-tune)"]
    A --> RA["4.6 KiB, no teacher<br/>wins only with very few labels"]
    B --> RB["25.7 KiB, needs both<br/>small gain"]
    C --> RC["21.1 KiB<br/>best everywhere: 96.23% @ 1k labels"]
```

Tested on digits, a task the clothing teacher never saw, with 100, 1,000 or 60,000 labels (all 4-bit):
- **C, fine-tuning** (start from the teacher's layers and keep training them), was best at every label count:
  96.23% vs 95.43% from scratch at 1,000 labels.
- **A, distillation**, gave a tiny model (1/5 the size, 1/13 the compute, no teacher needed) that helped with
  100 labels but fell slightly behind scratch with more. The teacher's clothing features are not ideal for
  digits, so copying them limits the student.
- **B, extra input**, gave only a small gain for the largest deployed cost.

Overall: transfer helps most when labels are scarce, and features should be allowed to keep learning, not frozen.

![three ways](experiments/figures/e02_three_ways.png)

### Q: What if a parent model transfers its learning to several children, each child keeps learning on its own, and then all the children transfer to one grandchild? Does this lead to something new?
*Asked 15 Dec 2026*

```mermaid
flowchart TB
    P["parent<br/>(general knowledge)"] --> C1["child 1<br/>learns task / data 1"]
    P --> C2["child 2<br/>learns task / data 2"]
    P --> C3["child 3<br/>learns task / data 3"]
    C1 --> G["grandchild"]
    C2 --> G
    C3 --> G
    G -. "repeat: grandchild becomes the next parent" .-> P
```

**Only if the children see something different.** The grandchild can never know more than the parent plus whatever
the children learned from their own data. If every child trains on the parent's data, the grandchild gains little
(born-again networks, Furlanello et al. 2018, report only small gains across generations of the same data).
The value comes when each child learns a different task, dataset or device's data.

**Two ways to make the grandchild:**
1. **Merge weights** (average the children, or add up their changes from the parent). This only works *because*
   the children share a parent: starting from the same weights keeps them in the same "valley", so their average
   is still a good model. Two independently trained networks usually average into garbage. Names: model soups
   (Wortsman et al. 2022), task arithmetic (Ilharco et al. 2023), TIES-merging (Yadav et al. 2023).
2. **Distil**: the grandchild learns to reproduce all the children's outputs or features. Name: multi-teacher
   distillation / knowledge amalgamation (Shen et al. 2019). It works even if the children have different shapes.

**Repeat the loop and it is federated learning** (FedAvg, McMahan et al. 2017): the server's model is the parent,
phones are the children training on private data, the average is the grandchild, which becomes the next parent.

**Known problems:** children that drift too far apart *interfere* when merged; a child forgets parts of the parent
(catastrophic forgetting); and children with very different data (non-IID) pull the merge in conflicting directions.

**Where it gets new for edge AI:** children that are compressed **differently** for different hardware (one 90%
pruned at 4 bits for a microcontroller, one 50% pruned at 8 bits for a phone). Their pruning masks and quantization
grids don't line up, so simple averaging breaks. Merging heterogeneous compressed children into one grandchild is an
active, far-from-solved problem (HeteroFL, Diao et al. 2021, is one starting point), and a plausible PhD-sized
direction.

### Q: Is parent → children → grandchild an area of research? What is the research doing, and what are the pain points?
*Asked 15 Dec 2026*

```mermaid
flowchart TB
    Q["combine what several models learned<br/>into one model"] --> MM["Model merging<br/>(combine weights)"]
    Q --> FL["Federated learning<br/>(repeat the loop on devices)"]
    Q --> KD["Multi-teacher distillation<br/>(copy their outputs)"]
    MM --> P1["interference · needs a shared parent ·<br/>BN/heads mismatch · tuning needs data"]
    FL --> P2["non-IID data · communication ·<br/>weak/heterogeneous devices · privacy & poisoning"]
    KD --> P3["needs a transfer dataset · compute ·<br/>student capacity gap"]
    P1 & P2 & P3 --> E["edge gap: children compressed differently<br/>(masks, bit-widths, architectures)"]
```

Yes, three active fields:

**1. Model merging** (very active since 2022, driven by LLMs: merged models have topped open leaderboards).
Why it works: networks fine-tuned from a shared parent stay *linearly mode-connected* (Frankle et al. 2020), so
their average is still good. Methods: model soups (2022), Fisher merging (2022), task arithmetic (2023),
TIES-merging (2023, resolves sign conflicts), DARE (2024, drop most of the change first), AdaMerging (2024, learns
the merge weights), evolutionary merging (Sakana AI, 2024). Without a shared parent: Git Re-Basin (2023, permute
neurons to align them) and ZipIt! (2024).

**2. Federated learning** (since FedAvg, 2017): the loop repeated on phones or sensors with private data.
FedProx and SCAFFOLD (2020) fight drift between children; HeteroFL (2021) and FjORD (2021) let weak devices train
smaller sub-networks; FedDF (2020) merges by distillation instead of averaging.

**3. Multi-teacher distillation / knowledge amalgamation**: the grandchild copies several teachers' outputs, so the
models may differ in shape.

**Pain points:**
- **Interference:** the more children (tasks), the further the merge falls below the separate children and below
  joint training.
- **Needs a shared parent and the same architecture**; aligning unrelated networks works only partly.
- **Statistics break:** BatchNorm averages and output heads no longer match the merged body (REPAIR, 2023).
- **Choosing merge weights needs validation data**, which privacy often forbids.
- **Federated-specific:** children's data differs (non-IID), sending models costs bandwidth and energy, devices
  differ in memory and speed, one malicious child can poison the merge, and models can leak private data.
- **Distillation-specific:** needs a transfer dataset and a lot of compute; a tiny student can't absorb everything.
- **Theory is thin:** *why* and *when* merging works is still mostly empirical.

**The edge gap** (least explored, and closest to my research interest): children compressed differently for
different hardware. Their pruning masks don't line up, quantization grids differ, merging destroys sparsity
(the union of masks is denser), and re-compressing the grandchild adds new error. See experiment e03.

### Q: My motive is "divide and conquer the intelligence": instead of one learner learning everything, several learn (even the same concept) in different ways, because we never know which way will help. Does this exist, and does it work?
*Asked 15 Dec 2026*

```mermaid
flowchart LR
    subgraph W["divide the WORK"]
      w1["learner 1: part A"] --> wm["combine"]
      w2["learner 2: part B"] --> wm
    end
    subgraph V["divide the WAYS (same concept)"]
      v1["learner 1: way 1"] --> vm["combine"]
      v2["learner 2: way 2"] --> vm
    end
    wm --> E1["mixture of experts ·<br/>branch-train-merge · federated"]
    vm --> E2["ensembles · mutual learning ·<br/>ensemble distillation"]
```

Two different ideas hide in "divide and conquer":

**1. Divide the *work*** (each learner gets a different part): mixture of experts (a router sends each input to the
right specialist; used inside today's largest LLMs), branch-train-merge (Li et al. 2022: experts trained in
parallel on different data domains, then combined), federated learning.

**2. Divide the *ways*** (same concept, learned differently), which is the "we never know which way helps" idea.
It is well supported:
- **Ensembles:** several networks trained differently make *different mistakes*, so their combined vote beats
  each one. Even different random seeds are enough.
- **Why:** the *multi-view* explanation (Allen-Zhu & Li, 2020): a concept has several features that identify it
  (a car: wheels, windows, shape). Each network latches onto *some* of them; together they cover all of them.
- **Getting it into ONE model:** distil the ensemble into a single student (Hinton et al. 2015). The student
  learns all the views and can beat a student trained alone.
- **Learners teaching each other while learning:** deep mutual learning (Zhang et al. 2018), co-training (Blum &
  Mitchell 1998: two learners each see a different "view" of the data).

**The central tension:** the more *differently* the children learn, the more they add when combined, but the
harder it is to merge their *weights* (averaging only works while they stay close to their shared parent).
Different ways are best combined through their **outputs** (ensemble or distillation), similar ways through their
**weights** (cheap). Finding how much diversity you can have and still merge cheaply is an open question, and on
edge devices, where the combined model must also be small, it is even more open.

### Q: Parent → children → grandchild, measured: what happens?
*Asked 15 Dec 2026. Full results: [experiments/README.md](experiments/README.md#e03--parent--children--grandchild)*

```mermaid
flowchart LR
    P["parent"] --> C["3 children<br/>94.4% (3 models)"]
    C --> A["average<br/>74.4%"]
    C --> AH["average + new heads<br/>90.9%"]
    C --> D["distillation<br/>93.9% (1 model)"]
    S["3 strangers (no shared parent)"] --> X["average<br/>18.8%"]
```

- **The shared parent is essential:** averaging children of one parent keeps 74%; averaging unrelated networks
  gives 19%.
- **Averaging loses mostly in the output layers:** re-fitting only those brings it to 91%.
- **Distillation nearly matches the best possible** (93.9% vs 94.2% for joint training on all labels), in one
  model, without labels.
- **Repeating the loop (federated averaging)** climbs 72% → 92% over 5 rounds.
- **Children compressed differently break averaging** (70%, digits down to 51%; the obvious mask-aware fix gives
  62%), but distil-then-compress gives one grandchild with 25% of the weights at 4 bits that still scores 94.2%.

![e03](experiments/figures/e03_parent_children_grandchild.png)

### Q: Add a "doom-scrolling" child fed junk: does it rot the whole family?
*Asked 15 Dec 2026. Full results: [experiments/README.md](experiments/README.md#e04--one-doom-scrolling-child)*

```mermaid
flowchart LR
    J["digits child fed<br/>random-label junk"] --> A["average:<br/>digits falls 60% → 10%<br/>others: noisy, no clear spread"]
    J --> D["distillation:<br/>junk stays in its lane<br/>others fixed at 91.7%"]
    J --> C["distance check:<br/>junk child moved LESS<br/>→ never caught"]
```

Measured: with 80% random labels the child itself still scored 93.9% (random junk cancels out); distillation kept
the untouched tasks at 91.7% whatever the junk level; averaging was lossy and noisy but showed no clear spread;
and a "distrust children that changed a lot" check failed, because the junk child changed the *least*, while the
healthy child with the hardest task changed the most. Random junk wastes learning time; **systematic** junk
(consistently wrong lessons) is what poisons, and it is much harder to detect.

---

## Brain and efficiency

### Q: How does the brain optimise its energy use, and what can efficient AI learn from it?
*Asked 16 Dec 2026*

```mermaid
flowchart LR
    B["brain: ~20 W"] --> S["sparse firing<br/>(few % active)"] --> M1["ReLU sparsity · mixture of experts"]
    B --> E["spikes only on events"] --> M2["spiking nets · event cameras"]
    B --> P["send only surprises<br/>(predictive coding)"] --> M3["delta / predictive encoding"]
    B --> W["short wires, local first"] --> M4["minimise data movement"]
    B --> R["prune unused synapses"] --> M5["network pruning"]
    B --> L["low-precision, noisy parts"] --> M6["quantization"]
    B --> H["practice → automatic habits"] --> M7["distillation · caching"]
```

The brain runs on about **20 watts** (a dim light bulb) while a single data-centre GPU draws hundreds. It is not
"faster": it is organised to waste almost nothing.

| How the brain saves energy | Efficient-AI counterpart |
|---|---|
| **Sparse firing:** the energy budget allows only a small percentage of cortical neurons to be strongly active at once (Lennie 2003) | ReLU zeros, sparse activations, mixture of experts (only some experts run per input) |
| **Event-driven:** spikes only when something happens; silence is nearly free | spiking neural networks on neuromorphic chips; event cameras |
| **Send only the surprise** (predictive coding): expected input is suppressed, prediction errors are passed on | delta encoding, sending only changes, early exit on easy inputs |
| **Efficient coding** (Barlow 1961): sensory neurons tuned to the statistics of natural input, few spikes per message | compression, low-bit codes |
| **Wiring economy:** mostly short, local connections; few long ones, insulated with myelin to make them fast and cheap | on chips, *moving* data costs far more energy than computing on it: keep data local (on-chip memory, in-memory computing) |
| **Synaptic pruning:** childhood brains build an excess of synapses, then remove unused ones ("use it or lose it") | network pruning: train big, then prune |
| **Low-precision, noisy components**, made reliable by redundancy | quantization to 8, 4 or fewer bits |
| **Habits:** practised skills move to automatic circuits; experts often show *less* brain activity for the same task | distillation into a small model; caching repeated answers |
| **Sleep rescales synapses** (synaptic homeostasis hypothesis, Tononi & Cirelli) | weight decay, normalisation |
| **Energy on demand:** blood flow rises only where neurons are working (what fMRI measures) | dynamic voltage and frequency scaling; waking only the needed hardware |

**Surprising fact:** most of the brain's energy goes to *baseline* activity; a demanding task adds only a few
percent on top. The savings come from the architecture, not from "trying less".

**Caveat:** brain-versus-chip comparisons are loose; the brain is slow (milliseconds per step) and massively parallel,
and nobody knows its exact "operations per second".

---

## Quantum

### Q: What happens if, in quantization, we represent the weights with qubits instead of bits?
*Asked 16 Dec 2026. Logged as idea [I7](IDEAS.md)*

```mermaid
flowchart TB
    Q["store weights in qubits"] --> A["1 qubit = α|0⟩ + β|1⟩<br/>continuous α, β: 'infinite precision'?"]
    A --> H["❌ measuring gives 1 bit<br/>(Holevo bound: n qubits → at most n readable bits)"]
    Q --> AE["n qubits hold 2ⁿ amplitudes<br/>1M weights in 20 qubits?"]
    AE --> C["❌ loading them costs ~2ⁿ operations<br/>❌ reading them back costs ~2ⁿ measurements<br/>❌ qubits are noisy, need ~mK cooling"]
    AE --> OK["✅ works only if the WHOLE computation stays quantum<br/>and you read out a little (e.g. the class)"]
    Q --> TN["✅ borrow the MATHS of many-qubit states,<br/>run on ordinary chips: tensor networks"]
```

**First, the words:** *quantization* (rounding to a few levels) and *quantum* share a Latin root ("how much"), but are
different things. The idea here is to store the quantized weights in qubits.

**What a qubit is:** a bit is 0 or 1. A qubit is a *superposition* $\alpha|0\rangle + \beta|1\rangle$ with
$|\alpha|^2 + |\beta|^2 = 1$: described by continuous numbers (two angles). Measuring it gives 0 with probability
$|\alpha|^2$ and 1 with probability $|\beta|^2$, and destroys the superposition.

**Hope 1: one qubit holds a continuous number, so infinite precision for free?** No. You can *read out* only one
bit per measurement. The **Holevo bound** says $n$ qubits can deliver at most $n$ classical bits of information.
For storing weights you want to read back, qubits are no better than bits.

**Hope 2: $n$ qubits have $2^n$ amplitudes, so a million weights fit in 20 qubits?** (*amplitude encoding*).
Mathematically yes, practically no:
- **loading:** preparing an arbitrary state of $2^n$ amplitudes needs on the order of $2^n$ operations, so the
  saving disappears on the way in;
- **reading:** recovering the amplitudes needs on the order of $2^n$ repeated measurements, so it disappears on the
  way out;
- **hardware:** today's machines have hundreds to about a thousand *noisy* qubits, only a handful of
  error-corrected ones, and need cooling to near absolute zero: not an edge device.

It pays off only if the **whole network runs as a quantum computation** and you read out just a few bits at the
end (e.g. the class). Proposed quantum speed-ups for ML mostly have these catches (Aaronson, "Read the fine
print", *Nature Physics* 2015).

**Where it IS real research:**
1. **Variational quantum circuits / quantum neural networks:** the "weights" are classical rotation angles of
   quantum gates, trained like a network. Active, but no clear advantage on practical data yet.
2. **Quantum-inspired compression (works today, on ordinary chips):** the mathematics invented to describe
   many-qubit states compactly, **tensor networks** (matrix product states / tensor trains), compresses neural
   network layers. Tensorizing Neural Networks (Novikov et al. 2015) compressed large layers by orders of
   magnitude; CompactifAI (2024) applied it to LLMs. It generalises the low-rank SVD from
   [the linear-algebra recap](https://github.com/gp-singh-3724/deep-learning-foundations/tree/main/00a-linear-algebra-recap).
3. **Quantizing quantum circuits:** going the other way, rounding gate angles to few bits to make quantum
   programs cheaper to compile and control.

**For edge AI × quantum, route 2 is the practical bridge:** quantum maths, classical edge hardware.

### Q: Can our pruned parent model (train → prune + retrain loop) be represented in qubits?
*Asked 18 Dec 2026. Follow-up to the entry above, for idea [I4/I7](IDEAS.md)*

```mermaid
flowchart LR
    P["pruned parent<br/>421,408 weight slots<br/>~21,000 nonzero (95% pruned)"] --> E["amplitude encoding<br/>weight i → amplitude of |i⟩<br/>19 qubits (2¹⁹ = 524,288 slots)"]
    E --> W["✅ it fits:<br/>pruned weights = amplitude 0"]
    E --> L["❌ loading: ~21,000+ gates<br/>for EVERY copy"]
    E --> R["❌ reading: 1 measurement = 1 index<br/>(19 bits), sign invisible<br/>→ millions of copies to recover 4-bit weights"]
    E --> C["❌ no copying (no-cloning),<br/>state lasts µs–ms, needs ~mK cooling"]
    P --> T["✅ practical: tensor-network (MPS)<br/>form of the layers on a normal chip"]
```

**Yes, it can be written down in qubits, but it doesn't help.** With amplitude encoding, weight $w_i$ (scaled so
$\sum_i w_i^2 = 1$) becomes the amplitude of basis state $|i\rangle$:
$|\psi\rangle = \sum_i w_i\,|i\rangle$. The parent has 421,408 weight slots, and $\lceil\log_2 421{,}408\rceil = 19$,
so **19 qubits** hold the whole network. The 95% pruned weights are simply amplitude 0. That much is real.

**The catches:**
- **Writing it in costs as much as the weights.** Preparing a general state with about 21,000 nonzero amplitudes
  needs on the order of 21,000 gates. And it has to be done again for **every** copy, because measuring destroys the
  state and the no-cloning theorem forbids copying it.
- **Reading it out is worse.** One measurement returns one index $i$, with probability $w_i^2$: 19 bits per copy
  (the Holevo bound). The sign of $w_i$ never shows up, so recovering it needs extra interference circuits. To see
  each of the ~21,000 weights often enough to know it to 4 bits takes on the order of **millions of prepared
  copies**, compared with reading about 10 KiB from flash on a microcontroller.
- **Hardware:** the state lives for microseconds to milliseconds on a chip cooled to millikelvin. That rules out
  edge devices.

**When would it make sense?** Only if the **input** also arrives as a quantum state, the **whole forward pass**
runs as quantum operations, and you read out just the class: about 4 bits, so few measurements. For a classical
image on a classical device, the conversion in and out costs more than the network itself.

**What to take away for I7:** "19 qubits instead of 10 KiB" is a counting trick, not a saving. The practical
experiment is **quantum-inspired**: rewrite the parent's big `fc1` layer (3,136 × 128) as a tensor train / matrix
product state, the mathematics of many-qubit states, and compare it with pruning at the same parameter count.

### Q: If logistic regression were implemented in quantum ML, what would change?
*Asked 20 Dec 2026, while coding logistic regression ([P02c in deep-learning-foundations](https://github.com/gp-singh-3724/deep-learning-foundations/blob/main/practice/p02c_logistic_regression/exercise.py)). Figure: `faq/make_faq_figures.py` → `quantum_logreg()`, an exact state-vector simulation in NumPy*

```mermaid
flowchart TB
    subgraph C["Classical logistic regression"]
        c1["x (numbers)"] --> c2["z = wᵀx + b"] --> c3["p = σ(z)"] --> c4["loss: cross-entropy"]
        c4 -. "backprop: dL/dz = p − y" .-> c2
    end
    subgraph Q["Quantum (variational) classifier"]
        q1["x → rotation ANGLES<br/>RY(x₁)⊗RY(x₂) on |00⟩"] --> q2["trainable gates U(θ)<br/>RY(θ₀)⊗RY(θ₁), CNOT, RY(θ₂)"] --> q3["measure qubit 1, many shots<br/>p = (1 − ⟨Z⟩)/2"] --> q4["loss: cross-entropy (same)"]
        q4 -. "parameter shift:<br/>2 extra circuit runs per angle" .-> q2
    end
```

![quantum logistic regression](faq/figures/quantum_logreg.png)

**The task, the labels and the loss stay the same.** What changes is how the probability $p$ is computed and how
its derivative is obtained. Each step side by side:

| Step | Classical | Quantum (variational circuit) |
|---|---|---|
| **Input** | $x$ used as numbers | $x$ must be **loaded** into a state: here each feature becomes a rotation angle, $RY(x_i)$, so features are scaled into an angle range first. Loading is part of the model |
| **Parameters** | weights $w$, bias $b$ (any real numbers) | **gate angles** $\theta$: periodic (an angle and the same angle $+2\pi$ act the same) |
| **Score** | $z = w^Tx + b$, linear in $x$ | $\langle Z\rangle = \langle\psi(x)\vert U(\theta)^\dagger Z\, U(\theta)\vert\psi(x)\rangle$ |
| **Probability** | $\sigma(z)$, a function we choose | the **Born rule**: $P(\text{read } 1) = (1-\langle Z\rangle)/2$. Physics keeps it in $[0,1]$, so no sigmoid is needed |
| **One prediction** | one exact pass | an **estimate** from $S$ repeated runs ("shots"); its noise is $\sqrt{p(1-p)/S}$ |
| **Gradient** | backprop: one backward pass gives every $\partial L/\partial w$ | the state inside the machine can't be read without destroying it, so no backprop. The **parameter-shift rule** runs the circuit at $\theta_k \pm \pi/2$, for every angle |
| **Loss and update** | cross-entropy, $w \leftarrow w - \alpha\,dw$ | the same cross-entropy and the same update, done on a classical computer |

**Where the maths differs.**
1. **Linear, but in a different space.** The output can be written $\mathrm{Tr}\big(\rho(x)\,M_\theta\big)$, with
   $\rho(x) = \vert\psi(x)\rangle\langle\psi(x)\vert$ and $M_\theta = U^\dagger Z U$. That is a *linear* model, like
   logistic regression, but on the features $\rho(x)$: a $2^n$-dimensional map built from $\cos$ and $\sin$ of
   the inputs. So the quantum classifier is a **kernel method** (Schuld 2021). This is why its boundary in the
   figure is curved, while logistic regression's is a straight line.
2. **Parameter shift instead of the chain rule.** For a gate $e^{-i\theta G/2}$ with $G^2 = I$ (true for RY), the
   expectation is a sinusoid, $f(\theta) = A\cos\theta + B\sin\theta + C$. Then exactly:
   $$\frac{\partial f}{\partial \theta} = \frac{f(\theta + \pi/2) - f(\theta - \pi/2)}{2}.$$
   This is **not** a finite-difference approximation: the shift is large ($\pi/2$) and the result is exact. In the
   simulation it agreed with nudging to 8 decimals (for example −0.40501081 both ways). The catch is the cost:
   2 circuits per parameter per example, each repeated for many shots. Backprop gets every gradient for about the
   price of one extra pass.
3. **Chain rule into the loss is unchanged:** $\frac{\partial L}{\partial \theta_k} = \frac{\partial L}{\partial p}\cdot\left(-\tfrac12\frac{\partial\langle Z\rangle}{\partial\theta_k}\right)$,
   with $\frac{\partial L}{\partial p} = \frac{p-y}{p(1-p)}$, the same factor as in the classical derivation.

**Measured on the same toy data** (2 features, 3 trainable parameters each, 300 to 500 gradient steps):

| Model | Test accuracy |
|---|---|
| Classical logistic regression | **96.2%** |
| 2-qubit classifier, exact probabilities (an ideal simulator) | 93.8% |
| … with 1 / 10 / 100 / 1,000 shots per prediction | 78.9% / 90.7% / 93.3% / 94.0% |

(At 1,000 shots, slightly above the exact 93.8%: the noise randomly flips a few borderline points the exact model gets
wrong. That is luck, not skill.)

**The honest summary.** On ordinary data a quantum classifier has **no advantage**. It is slower to load, slower
to train, noisy to read out, and here also less accurate. Known problems at scale:
- **Barren plateaus** (McClean et al. 2018): in large random circuits the gradients vanish exponentially in the
  number of qubits.
- **Dequantization:** many claimed speed-ups have been matched by classical algorithms that sample the same way
  (Tang 2019).

Where it may matter is data that is **already quantum** (states coming from a quantum sensor or simulation), so
nothing has to be loaded. As a learning exercise, though, it is ideal: the same loss, the same gradient descent, and
a new way of computing $p$ and $\partial p/\partial\theta$.

**To try it on a simulator:** Qiskit or PennyLane. PennyLane computes parameter-shift gradients automatically. This
is Phase 4 of the [learning roadmap](https://github.com/gp-singh-3724/deep-learning-foundations/blob/main/ROADMAP.md).

### Q: Explain the quantum terms in that comparison: qubit, rotation, ⟨Z⟩, Born rule, shots, CNOT, parameter shift, kernel.
*Asked 20 Dec 2026. Follow-up to the entry above. Figure: `faq/make_faq_figures.py` → `quantum_terms()`; formulas checked numerically against the state-vector simulation*

![quantum terms](faq/figures/quantum_terms.png)

The whole model is a pipeline, so each term has a slot in it:

```mermaid
flowchart LR
    S["|00⟩<br/>start state"] --> E["RY(x₁), RY(x₂)<br/>ENCODING:<br/>load the data"]
    E --> U["RY(θ₀), RY(θ₁), CNOT, RY(θ₂)<br/>ANSATZ: the trainable<br/>'layer'"]
    U --> M["measure qubit 1<br/>OBSERVABLE Z"]
    M --> R["repeat S SHOTS<br/>count the 1s → p̂"]
    R --> L["cross-entropy loss<br/>(classical computer)"]
    L -. "PARAMETER SHIFT:<br/>new θ" .-> U
```

**1. Qubit and state vector.** One qubit is a vector of 2 numbers (amplitudes):
$\vert\psi\rangle = \alpha\vert 0\rangle + \beta\vert 1\rangle = [\alpha, \beta]$, with $\vert\alpha\vert^2 + \vert\beta\vert^2 = 1$.
$\vert 0\rangle = [1, 0]$ is the start, like a register reset to 0. $n$ qubits are a vector of $2^n$ amplitudes. Two
qubits are $[a_{00}, a_{01}, a_{10}, a_{11}]$, built with the Kronecker product ⊗ (`np.kron`). In ML terms: the
state vector is the **activation** that flows through the circuit.

**2. Gates = matrices; RY = rotation.** Every gate is a unitary matrix (it keeps the length 1, so it is a rotation
and can be undone):
$$RY(\theta) = \begin{bmatrix}\cos\frac{\theta}{2} & -\sin\frac{\theta}{2}\\ \sin\frac{\theta}{2} & \cos\frac{\theta}{2}\end{bmatrix},\qquad
RY(\theta)\vert 0\rangle = \left[\cos\tfrac{\theta}{2},\ \sin\tfrac{\theta}{2}\right].$$
On the circle in the figure (left; the Bloch sphere seen from the side) this turns the arrow by $\theta$. Two RYs on
one qubit **add their angles**. A gate is the quantum **layer**: a fixed matrix multiply, with no nonlinearity in between.

**3. Encoding (feature map).** The data has to become a state first: $RY(x)$ turns the feature $x$ into an angle.
This is why features are scaled into an angle range (here $\pi/2 + x\,\pi/4$). The encoding is where the
nonlinearity comes from: $\cos$ and $\sin$ of the inputs.

**4. Ansatz = the trainable part.** The gates with free angles $\theta$ (RY(θ₀), RY(θ₁), CNOT, RY(θ₂)) are the
**weights**. "Ansatz" is German for "the guessed form": the architecture, chosen by hand like the number of layers.

**5. CNOT = entanglement = feature mixing.** CNOT flips qubit 1 if qubit 0 is $\vert 1\rangle$. Without it, measuring
qubit 1 would only ever see $x_2$. With it, the two features interact. The whole circuit, written out, is

$$\langle Z\rangle = \cos\theta_2\,\cos(x_1' + \theta_0)\,\cos(x_2' + \theta_1)\; - \;\sin\theta_2\,\sin(x_2' + \theta_1)$$

($x'$ = encoded angle). The **product** $\cos(\cdot)\cos(\cdot)$ is the CNOT's doing: it plays the role of the
weighted sum that mixes inputs in $w^Tx$. (Checked against the simulation to 16 digits.)

**6. Observable Z and expectation ⟨Z⟩.** An observable is *what you measure*. Pauli-$Z = \mathrm{diag}(1, -1)$ means
"read 0 → +1, read 1 → −1". Its average is
$\langle Z\rangle = \langle\psi\vert Z\vert\psi\rangle = \vert\alpha\vert^2 - \vert\beta\vert^2 \in [-1, 1]$: the height of
the arrow in the figure. This is the circuit's **raw output**, like $z$ before the sigmoid.

**7. Born rule = the "sigmoid".** Measuring gives 1 with probability $\vert\beta\vert^2$. So
$p = \vert\beta\vert^2 = (1 - \langle Z\rangle)/2$. For one qubit with $x = 1.0$, $\theta = 0.5$:
$\langle Z\rangle = \cos(1.5) = 0.071$, $p = \sin^2(0.75) = 0.465$. Physics squashes the output into $[0, 1]$, so no
activation function is needed.

**8. Shots.** One run (one *shot*) gives a single bit, and the state is destroyed. To get $p$ you repeat and count:
$\hat p = (\#1\text{s})/S$. That is a binomial estimate with spread $\sqrt{p(1-p)/S}$: ±0.158 at 10 shots, ±0.050 at
100, ±0.016 at 1,000 (middle panel). Ten times more precision costs **100× more runs**. A classical forward
pass has no such cost.

**9. Parameter-shift rule = the "backprop".** You can't read the state mid-circuit, so the chain rule cannot run
inside it. But as a function of one angle, $\langle Z\rangle$ is a pure sine wave,
$f(\theta) = A\cos\theta + B\sin\theta + C$, and for any sine wave

$$f'(\theta) = \frac{f(\theta + \pi/2) - f(\theta - \pi/2)}{2}\quad\text{exactly.}$$

Check with $f = \cos(x + \theta)$: $\tfrac12[\cos(1.5 + \tfrac{\pi}{2}) - \cos(1.5 - \tfrac{\pi}{2})] = \tfrac12[-\sin 1.5 - \sin 1.5] = -\sin 1.5 = -0.997$
(right panel). Unlike a finite difference, the result is exact with a big step. Each shifted value, though, is itself
estimated with shots. The chain rule then continues **outside** the circuit, on the classical computer:
$\partial L/\partial\theta = \partial L/\partial p \cdot (-\tfrac12)\,\partial\langle Z\rangle/\partial\theta$.

**10. Density matrix, trace and kernel.** $\rho(x) = \vert\psi(x)\rangle\langle\psi(x)\vert$ is the state written as a matrix
(outer product). Any measured average is $\langle Z\rangle = \mathrm{Tr}\big(\rho(x)\, M_\theta\big)$, where
$M_\theta = U(\theta)^\dagger Z\, U(\theta)$ is the "trained observable". The trace of a product is a dot product of the
two matrices flattened, so this is $\langle \mathrm{vec}(\rho(x)),\ \mathrm{vec}(M_\theta)\rangle$: **a linear model on the
feature vector $\rho(x)$**, exactly the structure of $w^Tx$. The similarity of two inputs is
$k(x, x') = \vert\langle\psi(x)\vert\psi(x')\rangle\vert^2$, a **kernel**, as in an SVM. So a variational classifier is a
kernel method whose features are fixed by the encoding.

**11. Barren plateau.** With many qubits and a random-looking ansatz, $\partial\langle Z\rangle/\partial\theta$ is close
to 0 almost everywhere: its variance shrinks like $2^{-n}$. Then you'd need about $4^n$ shots just to see which way is
downhill. It is the quantum cousin of vanishing gradients, and today the main obstacle to scaling these models.

**Dictionary**

| Classical NN | Quantum ML |
|---|---|
| input vector $x$ | encoded state $\vert\psi(x)\rangle$ (feature map) |
| activation vector | state vector ($2^n$ amplitudes) |
| layer $W$ (any matrix) | gate (unitary matrix: a rotation, length-preserving) |
| weights | gate angles $\theta$ |
| architecture | ansatz |
| mixing features ($w^Tx$) | entangling gates (CNOT) |
| pre-activation $z$ | expectation value $\langle Z\rangle$ |
| sigmoid | Born rule, $p = (1 - \langle Z\rangle)/2$ |
| one forward pass | many shots (error ~ $1/\sqrt{S}$) |
| backprop | parameter shift (2 runs per angle) |
| vanishing gradients | barren plateaus |

### Q: Is there a site that helps visualize quantum computing, like os-visualized does for operating systems?
*Asked 21 Dec 2026*

```mermaid
flowchart LR
    B["Bloch sphere visualizer<br/>one qubit, gates as rotations"] --> Q["Quirk<br/>circuits, live state + Bloch per qubit"]
    Q --> C["IBM Composer<br/>same circuit on real hardware"]
    Q --> F["Quantum Flytrap Virtual Lab<br/>interference, entanglement with photons"]
    Q --> CR["Crumble<br/>QEC circuits, error propagation"]
    CR --> D["Decodoku<br/>decoding the surface code as a puzzle"]
```

Yes. No single site covers everything, but these six, used in this order, follow the learning path from one qubit to
error correction:

| Site | What you see | Use it for |
|---|---|---|
| **[Bloch sphere visualizer](https://bloch.kherb.io)** | One qubit as a point on a sphere; each gate is a rotation you can watch | The first week: what H, X, Z and RY(θ) actually do (IBM course 1, lesson 1) |
| **[Quirk](https://algassert.com/quirk)** (Craig Gidney) | Drag gates onto wires; amplitudes, probabilities and Bloch spheres update live after every gate. No install, up to 16 qubits | The main sandbox: Bell states, teleportation, Grover, phase estimation. Check your own simulator's numbers against it (Q01, Q08) |
| **[IBM Quantum Composer](https://quantum.cloud.ibm.com/composer)** | Drag-and-drop circuits with a probability view and Q-sphere, and a button to run on real IBM hardware | Your first real-hardware run (S2): same circuit, simulator vs device |
| **[Quantum Flytrap Virtual Lab](https://lab.quantumflytrap.com)** | An optical table: lasers, beam splitters, detectors; interference and entanglement with photons | Building intuition for superposition and interference without matrices |
| **[Crumble](https://algassert.com/crumble)** (Craig Gidney, part of Stim) | Editor for error-correction circuits; shows how a single error spreads and which detectors fire | S5–S6: repetition and surface codes, and what your neural decoder's input actually is |
| **[Decodoku](https://decodoku.itch.io/decodoku)** (James Wootton) | Surface-code decoding turned into a grid puzzle | S6: get a feel for decoding before writing one |

[Quantum Country](https://quantum.country) (Nielsen and Matuschak) is not a visualizer, but an interactive essay with
built-in spaced-repetition questions. It is a good companion to IBM course 1.

**How to use them:** predict first, then check. Before adding a gate in Quirk, write down the state you expect, then
see if the display agrees. That turns watching into the same habit as the derivations.

