# Efficient ML Learning

My notes on efficient / edge AI: how to make neural networks smaller, faster and cheaper
so they can run (and learn) on microcontrollers and edge devices.

Each topic is discussed in depth first, then written up here in my own words.

**[Experiments](experiments/README.md)**: my own ideas, tested with measured numbers.

**[Idea log](IDEAS.md)**: my ideas with predictions written before testing, the closest existing work, and what is different.

**[Papers](papers/README.md)**: how I read research papers (three passes + maths + rebuild), and a note template.

**[FAQ](FAQ.md)**: every efficient-ML question I asked while learning, with answers and a diagram for each.

> Deep-learning fundamentals (3Blue1Brown study guide, write-it-yourself exercises, DL FAQ) live in the sister repo
> **[deep-learning-foundations](https://github.com/gp-singh-3724/deep-learning-foundations)**.

## Roadmap

| # | Topic | Status |
|---|-------|--------|
| 01 | [Pruning](01-pruning/) | notes + 3 labs written, in discussion |
| 02 | [Quantization](02-quantization/) | notes + 5 labs (from scratch: PTQ, calibration, integer-only inference, QAT, mixed precision) |
| 03 | Knowledge distillation | planned |
| 04 | Neural architecture search (NAS) | planned |
| 05 | Efficient inference on MCUs (TinyML) | planned |
| 06 | On-device training | planned |

## Learning path

The full plan lives in **[deep-learning-foundations/ROADMAP.md](https://github.com/gp-singh-3724/deep-learning-foundations/blob/main/ROADMAP.md)**,
in stages S0 → S7 ordered by prerequisites. This repo carries these stages:

- [ ] **S2 Quantum ML, with the ML it needs:** PCA, regularisation and SVMs revised right before the quantum concept that uses them; my own simulator, the parameter-shift rule, a variational classifier vs logistic regression ([FAQ](FAQ.md#q-if-logistic-regression-were-implemented-in-quantum-ml-what-would-change))
- [ ] **S5 Efficient ML on the device:** MIT 6.5940, chapters 01–02 here, an int8 CNN on the ESP32
- [ ] **S6 First research project:** bit flips in compressed models ([I9](IDEAS.md)), written up with figures
- [ ] **S7 Quantum bridge:** a small neural decoder for quantum error correction, pruned and int8 on the ESP32 with measured latency; tensor-train compression vs pruning ([I7](IDEAS.md)); a real quantum-hardware run

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Main references
- MIT 6.5940 TinyML and Efficient Deep Learning (Song Han): https://efficientml.ai
