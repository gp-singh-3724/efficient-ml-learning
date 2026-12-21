# <Paper title>

**Authors / venue / year:**  
**Link:**  
**Read on:** <date> · **Passes done:** 1 ☐ 2 ☐ 3 ☐ maths ☐ code ☐

---

## Pass 1 (10 min): the five Cs
- **Category:** (new method / analysis / system / benchmark / survey)
- **Context:** which earlier papers is it built on? (2–3 names)
- **Correctness:** do the assumptions look reasonable at first sight?
- **Contributions:** what do they claim is new? (their own list, usually at the end of the intro)
- **Clarity:** is it well written? Worth a second pass? yes / no

## The paper in 3 sentences (my own words, no copying)
1. **Problem:** …
2. **Key idea:** …
3. **Evidence:** … (the one number that matters, compared with what)

## Pass 2 (1 h): figures, method, results
- **The main figure / table, explained:**
- **Method as a pipeline:** input → … → output
- **Baselines they compare with:**
- **Metrics:** (accuracy? latency measured on real hardware, or only FLOPs / MACs? memory? energy?)
- **Words I didn't know** (→ looked up):
- **References to read only if they block me:**

## Maths pass: the key equation, derived by me
- The equation:
- Every symbol and its shape:
- My derivation (on paper, photo or LaTeX here):
- What I checked numerically:

## Critical questions
- [ ] Is the comparison fair (same model, same accuracy, same budget, tuned baselines)?
- [ ] Measured on real hardware, or only proxy counts?
- [ ] Several seeds, or a single run? Error bars?
- [ ] Ablation: which part of the method actually causes the gain?
- [ ] Datasets: small only (MNIST / CIFAR), or also realistic ones?
- [ ] What do they NOT report?
- **Limitations they admit:**
- **Limitations I see:**

## Pass 3: rebuild it
- **Could I re-implement it from the paper alone? What is missing?**
- **Smallest reproduction I could run** (one figure, one table row, on MNIST or the ESP32):
- **Result of my reproduction:**

## My output
- **3 questions I still have** (not answered anywhere in the paper):
  1.
  2.
  3.
- **One idea that extends it** (→ add to [IDEAS.md](../IDEAS.md) with a prediction):
- **How it connects to what I already know / have built:**
- **Rating:** must-know / useful / skip
