# Efficient ML Learning

My notes on efficient / edge AI: how to make neural networks smaller, faster and cheaper
so they can run (and learn) on microcontrollers and edge devices.

Each topic is discussed in depth first, then written up here in my own words.

**[FAQ](FAQ.md)**: every question I asked while learning, with answers and a diagram for each.  
**[Practice](practice/README.md)**: exercises where I write the code myself, each with an automatic checker.

## Roadmap

| # | Topic | Status |
|---|-------|--------|
| 00 | [Foundations: 3Blue1Brown neural networks](00-foundations/01-3b1b-neural-networks/) | study guide + from-scratch code, watching now |
| 01 | [Pruning](01-pruning/) | notes + 3 labs written, in discussion |
| 02 | Quantization | planned |
| 03 | Knowledge distillation | planned |
| 04 | Neural architecture search (NAS) | planned |
| 05 | Efficient inference on MCUs (TinyML) | planned |
| 06 | On-device training | planned |

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Main references
- MIT 6.5940 TinyML and Efficient Deep Learning (Song Han): https://efficientml.ai
