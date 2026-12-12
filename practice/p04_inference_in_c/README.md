# P04: Run YOUR network in C

You trained a network in Python (P03). Now you run it the way it would run on a microcontroller: plain C, fixed
buffers, no libraries.

```bash
.venv/bin/python practice/p04_inference_in_c/export_weights.py   # your weights -> model_weights.h
cd practice/p04_inference_in_c && make run                         # after you fill in nn.c
```

The harness checks your C outputs against Python's (they must match to within 1e-4), then reports accuracy, time per
inference, MAC throughput, and Flash/RAM usage.

**Stretch goals** (each connects to a later chapter):
1. Replace `expf` with a cheap approximation, e.g. `0.5f + 0.5f * z / (1 + fabsf(z))`. What happens to accuracy and speed?
2. Replace the sigmoid with ReLU in the hidden layers (you must retrain in P03). Which is faster in C, and why?
3. Store the weights as `int8_t` with one float scale per layer (**quantization**, chapter 02). Measure the size and accuracy.
4. Skip the zeros: prune 90% of `W1` in Python, then make `nn_dense` skip zero weights. Does it get faster? (Remember the pruning chapter.)
5. Port it to a real board (STM32 / ESP32 / Arduino) and measure the latency in microseconds.
