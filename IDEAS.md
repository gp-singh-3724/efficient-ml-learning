# Idea log

My own ideas, written down **before** they are tested, so I can see which intuitions hold up and how my thinking
changes over time. Learning questions go in the [FAQ](FAQ.md); tested results go in [experiments](experiments/README.md).

**Rules**
1. State the idea as **one sentence that could turn out false**.
2. Write my **prediction before** any test. (For I1–I6 the predictions were reconstructed afterwards: marked *after the fact*.)
3. Find the **closest existing work**, then name **what is different** about mine. The difference is the contribution.
4. Wrong predictions are kept, not deleted: they are where the learning is.

**Status:** 💡 raw idea · 🔍 mapped to the literature · 🧪 tested · ✅ held up · ❌ prediction wrong · 🎯 possible research gap

## My method: from biology to a testable idea

Many of my ideas start from how real neurons and brains work. That is a legitimate source (the perceptron, CNNs,
reinforcement learning's reward signal, replay and continual learning all came from it), but not every brain
detail helps machines: planes fly without flapping. So each biology-inspired idea goes through four steps:

1. **Analogy:** what does the brain do? (e.g. children prune unused synapses)
2. **Principle:** *why* does it help the brain? (e.g. saves energy, keeps what is used)
3. **Measurable benefit for machines:** energy, size, forgetting, data needed, robustness.
4. **Test against a non-biological baseline** at the same cost, and check where the analogy breaks
   (e04: random junk did *not* poison, unlike the "brain rot" intuition).

---

## Template

```markdown
## I<n> · <short name>   <status>
*Date:*
**Idea (one falsifiable sentence):**
**Why I think so (intuition):**
**Prediction (before testing):**
**What would prove it wrong:**
**Closest existing work:**
**What is different about mine:**
**Test / result:**
**What I learned:**
**Next step:**
```

---

## I1 · Prune, retrain, then quantize   🧪 ✅ 🔍
*Date:* 15 Dec 2026
**Idea:** Pruning with retraining, then quantizing, shrinks a network far more than either alone, with no accuracy loss.
**Intuition:** pruning removes unneeded weights, quantization shortens the remaining ones; the two savings multiply.
**Prediction (after the fact):** large compression at small loss.
**What would prove it wrong:** the two steps' errors stacking into a big accuracy drop.
**Closest existing work:** Deep Compression (Han, Mao & Dally 2016): prune + weight sharing + Huffman coding.
**What is different about mine:** nothing yet: an independent rediscovery.
**Test / result:** [e01](experiments/README.md#e01--prune-retrain-quantize-then-reuse-the-quantized-features): 90% pruned + 3-bit + quantization-aware retraining = 92.04% at **24× smaller** (quantizing alone: 8×).
**What I learned:** retrain after every lossy step; k-means levels beat even levels at 2 bits (87% vs 23%); the stored *positions* of the nonzero weights, not the weights, cap compression at ~30×.
**Next step:** compress the index too (relative indices / entropy coding), or prune whole channels so no index is needed.

## I2 · Reuse a compressed network's quantized features in a new model   🧪 ✅ 🔍
*Date:* 15 Dec 2026
**Idea:** A new model can learn from a compressed network's hidden-layer features, quantized to a few bits, and keep learning on its own.
**Intuition:** the features are what the network has learned; the new model should not have to relearn them.
**Prediction (after the fact):** heavily quantized features keep most of their usefulness.
**What would prove it wrong:** features collapsing under quantization, or giving no gain over raw pixels.
**Closest existing work:** transfer learning, linear probing, feature distillation (FitNets 2015), split computing, TinyTL (2020).
**What is different about mine:** nothing yet.
**Test / result:** [e01](experiments/README.md#e01--prune-retrain-quantize-then-reuse-the-quantized-features), [e02](experiments/README.md#e02--three-ways-for-a-new-model-to-use-the-learned-features-and-keep-learning): 4-bit features lose almost nothing; a clothing network's early features give 98.3% on digits (raw pixels 92.5%); *continuing to train* them beat freezing them and beat distilling into a tiny model.
**What I learned:** early layers transfer, late layers specialise; features can never hold more than the input; letting features keep learning beats freezing them.
**Next step:** none planned; superseded by I3.

## I3 · Parent → children → grandchild   🧪 ✅ 🎯
*Date:* 15 Dec 2026
**Idea:** A parent passes its learning to several children, each keeps learning on its own, and one grandchild combines them all, without anyone having to learn everything.
**Intuition:** divide the learning, then combine it: "divide and conquer the intelligence".
**Prediction (after the fact):** the grandchild gets close to a model trained on everything.
**What would prove it wrong:** the grandchild clearly worse than training one model on all the data.
**Closest existing work:** model merging (model soups 2022, task arithmetic 2023, TIES 2023), federated learning (FedAvg 2017, HeteroFL 2021), multi-teacher distillation / knowledge amalgamation (2019).
**What is different about mine:** children **compressed differently** for different devices (different sparsity and bit-widths), combined into one compressed grandchild.
**Test / result:** [e03](experiments/README.md#e03--parent--children--grandchild): shared parent essential (average 74% vs 19% without one); distillation 93.9% ≈ joint training 94.2%; differently compressed children break averaging (70%, the obvious mask-aware fix 62%), but **distil, then compress** gives one grandchild at 25% of the weights, 4-bit, 94.2%.
**What I learned:** combine children through their *answers*, not their *weights*, when they differ; then compress.
**Next step (the gap):** more seeds, a harder dataset (CIFAR-10), children with different *architectures*, real devices; and a fresh literature search on merging sparse / quantized models (2025–26) to check novelty.

**Brainstorm (16 Dec 2026): candidate directions, predictions still to write**
- **I3a · layer-wise hybrid:** e03 showed early layers stay similar (they transfer) and most averaging loss sits in
  the late layers / heads. So *average* the early layers (cheap) and *distil* only the late ones. Can it match full
  distillation at a fraction of the cost?
- **I3b · children of different sizes:** each device gets a sub-network that fits it (like HeteroFL); the grandchild
  must combine children that do not even have the same shape.
- **I3c · children send only a small "change" (adapter / LoRA):** cheap to send over the network, and changes may
  merge with less interference than full weights.
- **I3d · the family as a mixture of experts:** keep the children as experts and let the grandchild learn only a
  small router that picks which child answers. No merging at all; cost: storing every child.
- **I3e · no parent server (siblings talk directly):** gossip / decentralised learning between devices.
- **I3f · many generations:** does knowledge compound, or decay like model collapse?
- **I3g · grandchild gives back:** one grandchild, delivered in a different compressed version to each device
  (like Once-for-All networks, Cai et al. 2020).
**Clarified motive (17 Dec 2026):** the point of specialised children is to **avoid firing every neuron for every
input**, like the brain. *Insight:* merging into one grandchild (averaging, distillation) produces a **dense**
network in which every neuron fires again, which contradicts the motive. The motive points to **I3d** (keep the
children as experts + a router = a mixture of experts). Edge twist: store all experts in **flash**, load only the
chosen one into **SRAM** (cf. "LLM in a flash", Alizadeh et al. 2023): compute *and* RAM scale with one expert.
- **I3h · data-free distillation:** distillation won in e03 but needed the children's images in one place, which
  privacy forbids on real devices. Distil from synthetic or public data instead.

## I4 · Divide the *ways*: several learners learn the same concept differently   🧪 ✅ (partly) ❌ (partly)
*Date:* 15 Dec 2026
**Idea:** Several learners learning the *same* concept in different ways, then combined, learn it better than one learner, because we never know which way helps.
**Intuition:** two people learning one concept notice different things.
**Prediction:** combining diverse learners beats any single one; but the more different they are, the harder it is to merge their weights.
**What would prove it wrong:** diverse learners combined no better than the best single one.
**Closest existing work:** ensembles; the multi-view explanation (Allen-Zhu & Li 2020); ensemble distillation (Hinton et al. 2015); deep mutual learning (2018); co-training (1998).
**What is different about mine:** the **trade-off** itself: how much diversity can there be before cheap weight merging breaks, especially when the combined model must be small enough for an edge device.
**Test design (18 Dec 2026, written before running):** [e06](experiments/e06_diverse_children.py). Parent =
SmallCNN on Fashion-MNIST, train → prune + retrain to 95% → 4-bit k-means. Its frozen 4-bit conv features are the
shared feature space. 5 children (small heads) learn a concept the parent never saw (KMNIST) at 4 diversity levels:
same start → own start → own data → own way of seeing (augmentations). Combine by ensemble, weight average and
distillation; compare with the best child and with one child trained 5× as long. The prediction counts as **held**
if the ensemble beats the best child at every level AND the weight-average loss grows with diversity.
**Test / result:** [e06](experiments/README.md#e06--five-children-learn-a-new-concept-from-a-compressed-parent), 1 seed.
- Part 1 ✅ **against the best child:** the ensemble wins at every level (+0.4, +0.4, +1.3, +1.0 points), and
  gains most where children disagree most. ❌ **against a fair single learner:** one child trained 5× as long on all
  the data (95.2%) beats every family (best ensemble 94.4%), and the ensemble costs 5× to run.
- Part 2 ✅ partly: weight averaging loses 2.3 points with the same start, then **14.7** with different starts. But
  it does NOT keep growing with diversity: the most diverse family (L3, 11.7% disagreement) merged *better* (−7.8)
  than L1 (4.4% disagreement, −14.7).
- Distillation is the robust combiner: one head at 1× cost, within 0.3–1.2 points of the ensemble at every level.
**What I learned:** what breaks weight merging is not *how differently the children answer* but *whether they
started from the same weights* (hidden neurons of children with different starts are shuffled relative to each
other; known as permutation symmetry / linear mode connectivity, Frankle et al. 2020, Git Re-Basin 2022). And
"diverse beats single" only holds at equal size, not at equal training compute.
**Follow-up (b), 19 Dec 2026, written before running:** [e06b](experiments/e06b_same_start.py): all 5 children
start from the SAME weights; only their data (own fifth) and/or way of seeing (augmentation) differ.
*Prediction:* the user chose to "see what happens" without a new prediction, so the test is against the original I4
wording: "the more different they are, the harder to merge". That predicts the same-start families with their own
data / way still merge clearly worse than S0. *Claude's hypothesis (e06's lesson), recorded separately:* with a
shared start, weight averaging stays close to the best child even as disagreement grows.
*Result (b):* [e06b](experiments/README.md#e06b--same-start-is-it-the-start-or-the-diversity), 1 seed. The original
I4 wording ❌; Claude's hypothesis ✅. With a shared start, weight averaging loses only **1.0–2.9 points** at every
level of diversity (own data −1.1, own way −1.0, both −2.9), compared with 7.8–14.8 points with different starts.
Doubling the disagreement (4.2% → 9%) did NOT make merging harder (−2.3 → −1.1). The same diverse children merge
13.6 points better (own data: 87.9% vs 74.3%) just because they started from the same weights.
*What I learned:* **the shared start is what makes diverse learners mergeable**, not low diversity. So I4's trade-off
can be escaped: give every child the same start (e.g. the parent's), then let it learn its own way. This is why
merging methods (model soups, task arithmetic, FedAvg) all fine-tune from one shared pretrained model.
**Next step:** (a) 3 seeds; (c) align the neurons (Re-Basin) so children with different starts can merge too;
(e) does a shared start keep merging cheap when children learn DIFFERENT concepts (back to I3)?

## I5 · Doom scrolling vs bloom scrolling   🧪 ❌ (partly)
*Date:* 15 Dec 2026
**Idea:** A learner fed junk ("doom scrolling") rots, and one junk-fed child rots the whole family it is merged into.
**Intuition:** what a brain consumes shapes it.
**Prediction (recorded before the test):** junk spreads to the tasks the child never touched; a junk child is easy to catch because it changes a lot.
**What would prove it wrong:** untouched tasks unaffected; the junk child indistinguishable from the others.
**Closest existing work:** data quality ("Textbooks Are All You Need" 2023, data pruning 2022), "brain rot" in LLMs (2025 preprint), model collapse (*Nature* 2024), poisoning in federated learning.
**What is different about mine:** testing it inside a merged family of learners.
**Test / result:** [e04](experiments/README.md#e04--one-doom-scrolling-child): **both predictions wrong.** Random junk barely hurt (80% junk → still 93.9%); distillation kept the junk in its own lane; and the junk child changed the *least*, so a "distrust big changes" check never caught it.
**What I learned:** random junk wastes learning; *systematic* junk (consistently wrong lessons) is what poisons, and it is harder to spot.
**Next step:** systematic label flips; defences: similarity between children's updates, median instead of mean, a small trusted test set.

## I6 · Neurons like biological ones: dendrites and many endpoints   🔍 💡
*Date:* 16 Dec 2026
**Idea:** Giving artificial neurons dendrite-like branches that compute on their own (and outputs that can be routed) makes networks better at something measurable.
**Intuition:** a real neuron does much more than a weighted sum.
**Prediction:** dendritic neurons reduce interference when one network learns several tasks.
**What would prove it wrong:** no gain over a standard network with the same number of weights.
**Closest existing work:** dendritic computation (Poirazi et al. 2003), active dendrites (Iyer et al. 2022), Kolmogorov–Arnold Networks (2024), capsule routing (2017), mixture of experts, spiking networks.
**What is different about mine:** possibly combining with I3: dendrite branches as a cheap way for one grandchild to hold several children's skills.
**Test / result:** not yet.
**Next step:** dendrite-branch neurons vs standard, same weight count, on one task and on the e03 three-task family.

## I7 · Quantize into qubits instead of bits   🔍 💡
*Date:* 16 Dec 2026
**Idea:** Representing quantized weights with qubits instead of bits stores (or computes) a network far more compactly.
**Intuition:** a qubit is a continuous superposition, and $n$ qubits hold $2^n$ amplitudes.
**Prediction (before testing):** *to fill in myself.*
**What would prove it wrong:** the information can't be loaded or read back any cheaper than with bits.
**Closest existing work:** Holevo bound (limits readout); amplitude encoding and its catches (Aaronson 2015);
variational quantum circuits; **quantum-inspired tensor-network compression** (Novikov et al. 2015, CompactifAI 2024).
**What is different about mine:** not yet. Storing weights in qubits for readout is ruled out by the Holevo bound;
the open, practical route is quantum *maths* (tensor networks) on classical edge chips. See the [FAQ](FAQ.md#quantum).
**Test / result:** not yet.
**Next step:** compress a trained layer with a tensor train (matrix product state) vs the low-rank SVD from the
recap, same number of parameters; measure accuracy and on-device speed.

## I8 · Let hidden layers talk to each other   🔍 💡
*Date:* 17 Dec 2026
**Idea:** Letting hidden layers exchange information (not just pass it forward once) makes a network better, as in the brain, where most connections run backwards or sideways.
**Intuition:** the brain is full of feedback; a later layer may know something that helps an earlier one.
**Prediction (before testing):** *to fill in myself.*
**What would prove it wrong:** no gain over a feed-forward network of the same cost.
**Closest existing work:** forward-skipping: residual / dense connections (ResNet 2016, DenseNet 2017); backwards:
recurrent and feedback networks, predictive coding networks; back-and-forth until they agree: Hopfield / energy-based
models, deep equilibrium models (Bai et al. 2019), capsule routing-by-agreement; sideways: lateral inhibition →
softmax / normalisation; inside a layer: attention (Transformers).
**What is different about mine:** possibly the edge version: talk *more* only on hard inputs (adaptive computation,
Graves 2016), so easy inputs stay cheap.
**Test / result:** not yet.
**Next step:** decide which kind of "talking" I mean (forward skip, feedback, or back-and-forth), then compare with a
plain network at equal compute.

## I9 · The layer chain as a single point of failure   🔍 💡
*Date:* 17 Dec 2026
**Idea:** In a plain feed-forward network every layer depends only on the one before it, so one damaged or noisy
early layer ruins everything after it; giving information more than one path removes that single point of failure.
**Intuition:** a chain is only as strong as its weakest link; the brain has parallel and redundant pathways.
**Prediction (before testing):** *to fill in myself.*
**What would prove it wrong:** removing or corrupting one layer hurts a plain network no more than a multi-path one.
**Closest existing work:** residual networks behave like ensembles of many shorter paths, and deleting one layer
barely hurts them while it breaks a plain network (Veit et al. 2016); stochastic depth (Huang et al. 2016: randomly
skip layers in training); dropout (no single neuron is relied on); ensembles and parallel branches; early exits;
local / layer-wise learning without one long chain (Forward-Forward, Hinton 2022); fault-tolerant inference on
edge hardware (bit flips, undervolting to save energy).
**What is different about mine:** possibly the edge angle: robustness to *hardware* faults (bit flips in SRAM/flash,
low-voltage operation to save energy) for compressed models, where every remaining weight matters more.
**Test / result:** layer damage in [e05](experiments/README.md#e05--two-branches-with-swapped-activations-and-the-single-point-of-failure)
(two paths help, but only partly). Bit-flip **pilot** in
[deep-learning-foundations 00d §6](https://github.com/gp-singh-3724/deep-learning-foundations/tree/main/00d-number-representation):
MNIST MLP, random weight-bit flips: float32 falls to a 59.5% median at 100 flips (worst trial at 10 flips: 45%), while
int8 keeps 95.9% even at 1,000 flips, because a float's exponent bits can make a weight astronomically large while
int8 errors are bounded by the scale.
**Next step:** the research project: sensitivity vs sparsity × bit-width (pruned models), which bits matter,
a cheap protection, and measurements on a real microcontroller.

## I10 · Two branches that swap activation functions, then converge   🧪 ❌ (accuracy) · partly ✅ (robustness)
*Date:* 17 Dec 2026
**Idea:** Splitting the network into two parallel branches with different activation functions (sigmoid / ReLU),
swapping the functions halfway, then converging the branches, learns better or more robustly than one conventional
chain of the same depth and size.
**Intuition:** two different "ways of seeing" the same input, crossed over, and no single chain to fail (I4, I9).
**Prediction (before testing):** *to fill in myself, before reading the result.*
**What would prove it wrong:** same or worse clean accuracy *and* same or worse robustness than a plain network with
the same depth and number of weights.
**Closest existing work:** multi-branch networks (Inception 2015, ResNeXt 2017), ensembles, mixing activation
functions / learned activations (e.g. Swish found by search, Ramachandran et al. 2017), I9's robustness literature.
**What is different about mine:** the deliberate **swap** of activation functions between branches halfway down.
**Test:** [e05](experiments/e05_two_branch_flip.py): MNIST; plain ReLU, plain sigmoid, two-branch without swap,
two-branch with swap (concatenate or add); all 7 layers, about the same number of weights; 3 seeds; damage tests
(noise on layer 1, layer 3 deleted).
**Result:** [e05](experiments/README.md#e05--two-branches-with-swapped-activations-and-the-single-point-of-failure):
the swap did **not** improve accuracy (95.6% vs plain ReLU 96.7%) and slowed learning, but it **balanced** how much
the network relies on each branch. Two branches survive one-branch damage better than one chain (worst case
deleting a layer: 18–38% vs 8%), but neither branch is a real backup, because training never asked them to be.
**What I learned:** a design is only as robust as training makes it; backprop optimises clean accuracy, not
redundancy. Test *both* branches before believing a robustness number (the first "88%" was one branch being ignored).
**Next step:** branch dropout during training (each branch must answer alone); compare with skip connections.

## I11 · Use it or lose it: remove neurons that are rarely used   🔍 💡
*Date:* 17 Dec 2026
**Idea:** Track how often each neuron is actually used; strengthen often-used connections and gradually remove
neurons that stay unused for a long time, as the brain forgets what it does not use.
**Intuition:** synaptic pruning and forgetting in the brain: unused connections fade, used ones get stronger.
**Prediction (before testing):** *to fill in myself.*
**What would prove it wrong:** removing rarely-used neurons hurts more than removing small-weight ones at the same size,
or hurts rare-but-important inputs badly.
**Closest existing work:** "weak connection" = small weight → magnitude pruning (my pruning chapter, e01); "rarely
used neuron" = activation-based pruning (APoZ, Hu et al. 2016: prune neurons that are mostly zero); "fire together,
wire together" (Hebb 1949); drop weak connections and **regrow** new ones during training, like synapse turnover
(SET, Mocanu et al. 2018; RigL, Evci et al. 2020); weight decay = slow forgetting of what gets no gradient; pruning
hurts rare examples most (Hooker et al. 2019, "What do compressed deep neural networks forget?").
**What is different about mine:** the **on-device, per-user** version: each device counts which neurons *its own*
inputs use (no labels needed) and prunes the rest, so every device gets a model shrunk to its user; with a way to
**regrow** if the user's data changes.
**Test / result:** not yet.
**Next step:** usage-based vs magnitude pruning at equal size; overall accuracy *and* accuracy on a rare class; then
the per-device version where each device sees only some classes.

---

## Threads connecting the ideas

```mermaid
flowchart LR
    I1["I1 prune + quantize"] --> I3["I3 parent → children → grandchild 🎯"]
    I2["I2 reuse features"] --> I3
    I3 --> I4["I4 diverse learners"]
    I3 --> I5["I5 junk child"]
    I3 --> I6["I6 dendritic neurons"]
    I1 --> I7["I7 qubits instead of bits"]
    I6 --> I8["I8 layers talk"]
    I8 --> I9["I9 chain = single point of failure"]
    I9 --> I10["I10 two branches, swapped activations"]
    I1 --> I11["I11 use it or lose it"]
```

The thread so far: **many small, compressed learners, combined into one small model that runs on a device.**
