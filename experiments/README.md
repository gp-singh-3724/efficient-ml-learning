# Experiments: my own ideas, tested

Ideas that came up while learning, each tested on a real network with measured numbers.

| # | Idea | Script | Takes |
|---|---|---|---|
| e01 | Prune → retrain → quantize; then train a new model on the compressed network's quantized features | [`e01_prune_quantize_features.py`](e01_prune_quantize_features.py) | ~25 min |
| e02 | Three ways for a new model to use (and keep learning from) those features | [`e02_three_ways_to_reuse_features.py`](e02_three_ways_to_reuse_features.py) | ~10 min |
| e03 | Parent → several children → one grandchild (merging, federated rounds, differently compressed children) | [`e03_parent_children_grandchild.py`](e03_parent_children_grandchild.py) | ~25 min |
| e04 | One "doom-scrolling" child fed junk labels: does it rot the family? | [`e04_doom_scrolling_child.py`](e04_doom_scrolling_child.py) | ~15 min |
| e05 | Two branches with swapped activation functions; is a two-path network free of the single point of failure? | [`e05_two_branch_flip.py`](e05_two_branch_flip.py) | ~8 min |
| e06 | Five children learn a new concept from a compressed parent's 4-bit features, at rising diversity; ensemble vs weight average vs distillation (I4) | [`e06_diverse_children.py`](e06_diverse_children.py) | ~10 min |
| e06b | Same, but every child starts from the SAME weights: is it the start or the diversity that breaks weight merging? | [`e06b_same_start.py`](e06b_same_start.py) | ~8 min |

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

---

## e02 · Three ways for a new model to use the learned features, and keep learning

The follow-up question to e01: not just a new classifier on frozen features, but a new model that **takes what the
compressed network learned and then learns on its own**. Three readings of that idea, compared head to head.

**Teacher:** e01's compressed network (clothing, 90% pruned, 4-bit k-means: 92.15%). Its conv features
($64\times7\times7$, quantized to 4 bits) are "what it learned". **New task:** MNIST digits, never seen by the teacher,
with only **L** labelled images. Every deployed model is quantized to 4 bits before testing.

```mermaid
flowchart TB
    subgraph A["A · learn to MAKE the features (feature distillation)"]
      xa["image"] --> sa["tiny CNN (~9k weights)"] --> ha["answer"]
      sa -. "copy the teacher's 4-bit features<br/>(no labels needed)" .-> ta["teacher (training only)"]
    end
    subgraph B["B · features as extra input"]
      xb["image"] --> sb["tiny CNN: its own features"] --> cb["concatenate"]
      xb --> tb["frozen teacher: its features"] --> cb --> hb["answer"]
    end
    subgraph C["C · start from them, keep training (fine-tuning)"]
      xc["image"] --> tc["teacher's conv layers<br/>(still pruned, now trainable)"] --> hc["answer"]
    end
```

![e02](figures/e02_three_ways.png)

| Deployed model | Size (4-bit) | MACs / image | Needs teacher at run time? |
|---|---|---|---|
| tiny CNN from scratch | 4.6 KiB | 0.29 M | no |
| frozen teacher + linear (e01) | 21.1 KiB | 3.87 M | yes |
| **A** learns to make the features | **4.6 KiB** | **0.29 M** | **no** |
| **B** features as extra input | 25.7 KiB | 4.16 M | yes |
| **C** start from them, keep training | 21.1 KiB | 3.87 M | no (it *is* the tuned teacher) |

Test accuracy on MNIST (mean ± std over 3 seeds; 1 seed at 60k):

| Labelled images | scratch | frozen + linear | A: make features | B: extra input | C: keep training |
|---|---|---|---|---|---|
| 100 | 81.90 ± 2.93 | 83.62 ± 1.90 | 83.61 ± 2.78 | 82.94 ± 1.59 | **84.02 ± 1.49** |
| 1,000 | 95.43 ± 0.07 | 95.70 ± 0.07 | 95.14 ± 0.17 | 95.86 ± 0.12 | **96.23 ± 0.04** |
| 60,000 | 97.84 | 97.72 | 97.54 | 97.93 | **98.35** |

**Findings (honestly, the differences are small):**
1. **C, start from the features and keep training them, wins at every label count**, by +0.8 points over scratch
   at 1,000 labels (well outside the ±0.07 noise) and +0.5 at 60,000. The transferred features are a good
   *starting point*, and letting them adapt beats freezing them (frozen + linear: 95.70%). This is standard
   **fine-tuning**, and it is why pretrained backbones are the default.
2. **A, the tiny model that learns to make the features, matched the teacher with 100 labels** (83.6% vs 81.9%
   from scratch, though the seeds overlap) **at 1/5 the size and 1/13 the compute, with no teacher at run time.**
   With more labels it fell slightly *behind* scratch: copying a *clothing* network's features pulls the tiny
   model toward features that are not ideal for digits. Distillation helps when labels are scarce and the
   teacher is relevant.
3. **B, adding the teacher's features as extra input, gives a small gain** (+0.4 at 1,000 labels), but you deploy
   both models, the most expensive option for the least gain.
4. **Transfer matters most when labels are scarce.** With 100 labels every reuse method beats scratch by about
   1–2 points; with 60,000, scratch catches up because the data alone is enough.
5. **The teacher was trained on a different task**, which limits every method. With a teacher trained on digits
   (or a large, general one), A's distillation would be expected to do much better.

*Caveats:* every model gets the same 1,500 steps of 64 images, about 1.6 passes over the 60k set, so the 60k
numbers are under-trained (e01's linear probe, trained 15 epochs, reached 98.33%). 100-label results vary
±2–3 points between seeds.

**Names in the literature:** A = **feature / hint distillation** (FitNets, Romero et al. 2015) with unlabelled
data; B = **feature concatenation / side-tuning** (Zhang et al. 2020); C = **fine-tuning** (with the pruning
masks kept, it is *sparse* fine-tuning). For edge AI: A gives the smallest deployed model, C the best accuracy,
and on a microcontroller C is costly to train because it backpropagates through the whole backbone. TinyTL
(Cai et al. 2020) sits between them: freeze the weights and train only the biases plus small extra modules.

---

## e03 · Parent → children → grandchild

The idea: a parent learns something, passes it to several children; each child keeps learning on its own; then
all the children pass what they learned to **one grandchild**. ("Divide and conquer the intelligence.")

```mermaid
flowchart TB
    P["parent<br/>SmallCNN trained on clothing"] --> CF["child F<br/>clothing"]
    P --> CM["child M<br/>digits (MNIST)"]
    P --> CK["child K<br/>Japanese characters (KMNIST)"]
    CF & CM & CK --> G["grandchild: ONE body for all 3 tasks<br/>(+ a small 10-class head per task)"]
    G -. "Part 2: grandchild becomes the next parent" .-> P
```

Each child trains 2 epochs on its own task and keeps its own output layer ("head"); the grandchild must serve all
three tasks with one shared body. After any weight merge, the BatchNorm statistics are re-measured on unlabelled
images (otherwise every merge looks much worse than it is).

![e03](figures/e03_parent_children_grandchild.png)

### Part 1: one generation

| Test accuracy (%) | clothing | digits | kana | **mean** |
|---|---|---|---|---|
| parent frozen + new heads | 91.58 | 87.15 | 62.42 | 80.38 |
| the 3 children (3 separate models) | 91.12 | 98.75 | 93.20 | **94.36** |
| grandchild: **average** the children (= 1 round of FedAvg) | 87.39 | 70.13 | 65.71 | 74.41 |
| grandchild: average + re-fit only the heads | 90.81 | 97.26 | 84.61 | 90.89 |
| grandchild: task arithmetic (best λ = 0.5) | 81.23 | 82.75 | 73.49 | 79.16 |
| grandchild: **distillation** (copy the children's outputs, no labels) | 91.00 | 98.56 | 91.98 | **93.85** |
| joint training on all labels in one place (upper bound) | 91.59 | 98.35 | 92.55 | 94.16 |
| average of 3 children that did **not** share a parent | 13.26 | 24.11 | 19.06 | **18.81** |

**Findings:**
1. **The shared parent is what makes merging possible.** Averaging three children of one parent keeps 74%;
   averaging three equally good networks trained from different random starts gives **19%**, close to guessing.
   Children of one parent stay in the same "valley" of the loss, so the point between them is still good
   (linear mode connectivity, Frankle et al. 2020).
2. **Most of the averaging loss is in the heads, not the knowledge.** Re-fitting only the small output layers on
   the averaged body brings it from 74% to 91%: the averaged body still holds most of what the children learned,
   but each child's head was tuned to that child's body.
3. **Distillation ≈ the best possible.** Copying the children's outputs (no labels) reaches 93.85%, next to joint
   training on all the labels (94.16%) and the three separate children (94.36%), in one model a third of the
   size. The price: it needs the children's (unlabelled) images in one place, and a training run.
4. **Children learn different amounts from each other's tasks.** The kana child's body, with a re-fitted head,
   still reads digits at 94.7%; the digits child's body reads kana at only 67.9%. Harder tasks teach more general
   features.

### Part 2: repeat the loop (grandchild → next parent), 1 epoch per child per round

| Round | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| grandchild mean | 72.32 | 85.99 | 88.51 | 90.49 | **91.94** |
| children before merging | 93.18 | 93.82 | 94.20 | 94.58 | 94.77 |

Repeating the loop is **federated averaging**, and it works: each round the children start closer together, so
the merge loses less (gap 21 points → 3 points). It is still below joint training (94.2%) after 5 rounds: the
children's data is very different (non-IID), the main pain point in federated learning.

### Part 3: children compressed differently (as for three different devices)

Child F: 50% pruned, 8-bit → 91.81%. Child M: 90% pruned, 4-bit → 98.84%. Child K: 75% pruned, 4-bit → 93.51%.

| Grandchild made by | clothing | digits | kana | mean | weights kept |
|---|---|---|---|---|---|
| naive average | 87.23 | 51.26 | 72.64 | 70.38 | 54% |
| mask-aware average (divide by # children that kept the weight) | 88.94 | 31.29 | 65.69 | 61.97 | 54% |
| **distillation** from the compressed children | 91.81 | 98.60 | 92.38 | **94.26** | 100% |
| ... then the grandchild pruned 75% + 4-bit (distil-retrained) | 91.60 | 98.70 | 92.14 | **94.15** | **25%** |

**Findings:**
1. **Averaging differently compressed children hurts more** (70.4% vs 74.4% uncompressed), and digits, the most
   heavily pruned child, suffers most (51%): its 90% zeros drag everyone's weights toward zero.
2. **The "obvious fix" made it worse** (62%): dividing only by the children that kept a weight inflates weights
   that only one child kept.
3. **Merging destroys sparsity:** the average keeps 54% of weights (anything *any* child kept), so it is bigger
   than every child except clothing.
4. **The masks mostly agree** (88% of the digits child's kept weights were kept by both others): children of one
   parent keep roughly the same important weights. Differences come mainly from how hard each child was pruned.
5. **Distil, then compress, works:** one grandchild at 25% of the weights and 4 bits serves all three tasks at
   94.15%, matching the three separate compressed children (94.72% mean) in a single model.

*Caveats:* one seed; distillation and joint training got about 3.5 epochs' worth of steps per task vs 2 for the
children; the parent was trained on clothing only, so kana starts far from the parent.

---

## e04 · One "doom-scrolling" child

The e03 family again, but the **digits child is fed junk**: a fraction of its labels is replaced by random ones
(looks like real data, teaches nothing). Five diets: 0%, 40%, 80%, 100% junk for 2 epochs, and 100% junk for
6 epochs ("scrolled longer"). Three questions: does the junk spread to the tasks the child never touched
(clothing, kana)? Which way of combining resists it? Can a simple check catch the junk child before merging?
The check: flag a child that moved more than 1.5× as far from the parent (‖child − parent‖) as the others.

![e04](figures/e04_doom_scrolling_child.png)

| Junk labels in the digits child | 0% | 40% | 80% | 100% | 100%, 3× longer |
|---|---|---|---|---|---|
| the junk child itself, digits (clean test) | 98.93 | 97.59 | **93.88** | 9.28 | 9.80 |
| ‖child − parent‖ for the digits child (clothing 4.3, kana 7.9) | 6.8 | 5.3 | 3.7 | **2.2** | 2.5 |
| **average**: untouched tasks (clothing + kana) | 70.28 | 72.52 | 66.01 | 72.05 | 72.77 |
| **average**: digits | 60.45 | 46.01 | 30.62 | 10.34 | 9.68 |
| **distillation**: untouched tasks (clothing + kana) | **91.69** | **91.78** | **91.67** | **91.70** | **91.70** |
| **distillation**: digits | 98.61 | 97.16 | 93.68 | 7.52 | 9.36 |
| average + distance check | never triggered: identical to average |||||

**Findings (several were not what I expected):**
1. **Random junk is surprisingly harmless to a single learner.** With 80% of its labels random, the digits child
   still scores 93.9% on clean data. The random labels point in all directions and cancel out, while the true
   label stays the most common answer for each kind of image (20% + 8% vs 8% for each wrong one). Only at 100%
   junk, with no signal left, does it learn nothing (≈10%, guessing).
2. **Distillation keeps the junk in its own lane.** The untouched tasks stay at 91.7% whatever the digits child
   ate; the grandchild's digits accuracy simply copies the junk child's (98.6 → 93.7 → 7.5).
3. **With averaging, junk did not clearly spread either.** Untouched-task accuracy wanders between 66% and 73%
   with no trend, while its digits accuracy falls steadily (60 → 10%). The wandering is noise: with a clean digits
   child this run averages to 67.0% overall vs 74.4% in e03, a 7-point swing from one child's random seed alone.
   Averaging is both lossy *and* noisy.
4. **The distance check failed, in an instructive way.** A junk-fed child moves **less** from the parent, not
   more (6.8 → 2.2): random labels give gradients that cancel, so it barely learns anything. The child that
   moved most was the *healthy* kana child (7.9), because its task was hardest. A rule "distrust children that
   changed a lot" would have punished the hardest-working learner and trusted the lazy one.
5. **Scrolling longer changed nothing** (6 epochs vs 2): with no pattern in the labels there is nothing to learn;
   memorising 55,000 random labels would take far more training.

**The real lesson for the "brain rot" analogy:** *random* junk is mostly wasted time, not poison. What actually
damages a learner is **systematic** junk: content that consistently teaches the *wrong* thing (always calling a 7
a 1; engagement bait that consistently rewards outrage). In federated learning that is a targeted poisoning
attack, and it is far harder to catch because a poisoning child can look just as normal as a healthy one.
Next experiment: systematic label flips, and defences beyond distance checks (similarity between children's
updates, robust aggregation such as coordinate-wise median, checking each child on a small trusted test set).

*Caveats:* one seed per diet; averaging is noisy (see finding 3), so only large differences in the averaging rows
are meaningful.

---

## e05 · Two branches with swapped activations, and the single point of failure

**My design (I10):** split the network into two parallel branches of 5 layers. Branch A: sigmoid, sigmoid, then
**swap** to ReLU, ReLU, ReLU. Branch B: the opposite. Converge the branches (concatenate or add), then one hidden
layer and the output. **Question (I9):** a plain network is one chain, so one damaged layer ruins everything; do
two paths remove that single point of failure?

Compared on MNIST at the **same depth (7 layers) and about the same number of weights (~143k)**, 3 seeds, 5 epochs.
Damage is applied to the trained network **with no retraining** (as on a deployed device): noise on the first hidden
layer (std = that layer's own spread), or hidden layer 3 deleted (its input passed straight through), to both
branches, or to one branch only.

![e05](figures/e05_two_branch_flip.png)

| Test accuracy (%) | clean | noise, all | noise, A only | noise, B only | layer 3 deleted, all | deleted, A only | deleted, B only |
|---|---|---|---|---|---|---|---|
| plain ReLU | **96.69** | **79.3** | 79.3* | 79.3* | 8.3 | 8.3* | 8.3* |
| plain sigmoid | 92.44 | 45.1 | | | 14.9 | | |
| two branches, no swap (concat) | 95.97 | 68.8 | **93.6** | 72.0 | 13.5 | **88.1** | 18.1 |
| two branches + swap (concat) | 95.56 | 58.0 | 67.3 | 84.0 | 9.9 | 26.9 | 49.8 |
| two branches + swap (add) | 95.59 | 57.3 | 68.2 | 83.5 | 11.6 | 37.6 | 50.6 |

\* a plain network has one chain, so "one branch" damage hits the whole chain.

**Findings:**
1. **The swap did not help accuracy.** Plain ReLU is best (96.69%); the swapped versions are ~1 point lower and
   learn more slowly: deep sigmoid layers slow learning (vanishing gradients).
2. **Two paths help only partly, because the branches are not equal partners.** Without the swap, deleting a
   layer in branch A leaves 88%, but in branch B only 18%: the network had learned to rely mostly on the ReLU
   branch B, so A was close to a spare. The first, impressive "88%" was mostly "A was barely used".
3. **The swap balanced the branches.** With it, each branch matters (deleted: 27–38% vs 50%) and noise in either
   branch is survivable (67–84%). Neither branch is a full backup, though.
4. **Worst case is what counts** (you don't choose which part fails). Deleting a layer: plain 8%; two branches
   18% (no swap), 27% (swap, concat), 38% (swap, add). Better than one chain, far from robust.
5. **Why:** training only optimises clean accuracy. Nothing pushes each branch to be able to answer alone, so
   backprop lets them depend on each other unevenly. Robustness has to be *trained for* or *built in*.

**Next (prediction first):** **branch dropout**: during training, randomly switch off a whole branch so each must
work alone (like dropout / stochastic depth); and a plain network **with skip connections** at the same size.

*Caveats:* MNIST, 5 epochs, small MLPs; damage of one kind per test; one noise level.

---

## e06 · Five children learn a new concept from a compressed parent

**Idea I4:** several learners learning the same concept in different ways, combined, beat one learner; but the more
different they are, the harder their weights are to merge.

**Setup.**
- **Parent:** SmallCNN on Fashion-MNIST, train → prune + retrain (50 → 75 → 90 → 95%) → 4-bit k-means:
  **91.05%**, 21,071 nonzero weights (≈10 KiB).
- **Feature space:** the frozen parent's conv features, 3,136 numbers × 4 bits per image.
- **Children:** 5 heads (3,136 → 256 → 10) each learn **KMNIST** (Japanese characters, never seen by the parent)
  from those features only. Diversity levels: L0 same start (only the data order differs) · L1 own start ·
  L2 + own fifth of the data · L3 + own way of seeing (none / shift / rotate / noise / erase).

![e06](figures/e06_diverse_children.png)

| Level | Children | Disagree | Best child | Ensemble (5×) | Weight avg (1×) | Distilled (1×) |
|---|---|---|---|---|---|---|
| L0 same start | 92.8–94.0 | 4.2% | 94.03 | **94.42** | 91.74 | 93.64 |
| L1 own start | 92.8–93.9 | 4.4% | 93.93 | **94.28** | 79.22 | 93.54 |
| L2 own data | 88.6–89.2 | 8.9% | 89.15 | **90.40** | 74.34 | 90.10 |
| L3 own way | 88.1–92.0 | 11.7% | 92.02 | **93.01** | 84.24 | 91.82 |

**Control:** one child trained 5× as long on all the data: **95.16%**, better than every family.

**Takeaways.**
1. The ensemble always beats its best child, most where the children disagree most (L2, L3). But it costs 5×,
   and at the same training compute **one learner wins**. Diversity helps at equal model size, not at equal compute.
2. Weight averaging breaks as soon as the children **start from different weights** (−2.3 → −14.7 points), not in
   proportion to how differently they answer: L3, the most diverse, merged better than L1. Children with different
   starts have their hidden neurons in different orders, so averaging mixes unrelated neurons (permutation symmetry).
3. **Distillation** gives one 1× head within 0.3–1.2 points of the ensemble at every level: the way to combine
   diverse children for an edge device (same lesson as e03).

*Caveats:* one seed; L2/L3 children each see only a fifth of the images, which makes each child weaker.

---

## e06b · Same start: is it the start or the diversity?

e06 left a puzzle: weight averaging broke with different starting weights, but the most diverse family merged better
than a less diverse one. Here **all 5 children start from the same initial weights**; only their data and/or their
way of seeing differ. Everything else is as in e06.

![e06b](figures/e06b_same_start.png)

| Family (all same start) | Disagree | Best child | Ensemble (5×) | Weight avg (1×) | Loss vs best | Distilled (1×) |
|---|---|---|---|---|---|---|
| S0 only data order differs | 4.2% | 94.03 | 94.42 | 91.74 | −2.3 | 93.64 |
| S1 + own data | 9.1% | 89.03 | 90.44 | **87.93** | −1.1 | 89.91 |
| S2 + own way | 8.6% | 93.57 | **94.75** | **92.53** | −1.0 | 93.72 |
| S3 + own data + own way | 11.5% | 91.97 | 92.75 | **89.12** | −2.9 | 91.76 |
| *e06 L2: own start + own data* | 8.9% | 89.15 | 90.40 | 74.34 | −14.8 | 90.10 |
| *e06 L3: own start + data + way* | 11.7% | 92.02 | 93.01 | 84.24 | −7.8 | 91.82 |

**Takeaways.**
1. **The start decides mergeability, not the diversity.** With a shared start, averaging loses 1–3 points whatever
   the children do; with different starts it loses 8–15. The same kind of children merge 13.6 points better
   (S1 vs L2) only because they began from the same weights.
2. Diversity with a shared start is close to free for merging: S1 and S2 disagree twice as much as S0 yet merge
   *better*.
3. This is why practical merging (model soups, task arithmetic, FedAvg) always fine-tunes from **one shared
   pretrained model**: here, every child should start from the same weights on top of the parent.
4. Still true from e06: one child trained 5× as long (95.16%) beats every family, including the best ensemble here
   (S2, 94.75%).

*Caveat:* one seed.
