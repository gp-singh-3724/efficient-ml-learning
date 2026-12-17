"""Lab 5: mixed precision: give each layer the bit-width it needs, under a memory budget.
1. Sensitivity: quantize ONE layer to 2 bits (the others at 8) and measure the damage.
2. Search: try every combination of per-layer bit-widths (fc1 ∈ {2,3,4,5,6,8}, the three small layers ∈ {3,4,8}),
   scoring each on 5,000 TRAINING images (never the test set: choosing on the test set would be cheating).
   Keep the Pareto frontier (no other configuration is both smaller and more accurate), then report it on the test set.
3. A lesson from my first attempt: a greedy "best accuracy gain per extra byte" rule spent the budget on the tiny layers
   (cheap upgrades) and could no longer afford fc1, ending WORSE than uniform 3-bit (74.3% vs 89.0%).
   Bytes are not where you'd think: fc1 holds 95% of the weights.
Weights only, per-channel, no retraining. Run:  ../../.venv/bin/python lab5_mixed_precision.py      (~2–3 min)
"""
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset

from qcommon import FIG, evaluate, fold_bn, get_baseline, get_device, get_loaders, prunable_layers, quantize_weights, weight_bytes

dev = get_device(); tr, te = get_loaders()
m = fold_bn(get_baseline(dev, tr)); names = [n for n, _ in prunable_layers(m)]
sizes = {n: l.weight.numel() for n, l in prunable_layers(m)}
search = DataLoader(Subset(tr.dataset, range(5000)), batch_size=1000, shuffle=False)
print("layer sizes: " + ", ".join(f"{n} {sizes[n]:,} ({100 * sizes[n] / sum(sizes.values()):.1f}%)" for n in names))

print("\n1. sensitivity: this layer at 2 bits, all others at 8 (test set)")
sens = {}
for n in names:
    sens[n] = evaluate(quantize_weights(m, {k: (2 if k == n else 8) for k in names}), te, dev)
    print(f"   {n}: {sens[n]:.2f}%")

print("\n2. search over per-layer bit-widths (scored on 5,000 training images)")
small = [n for n in names if n != "fc1"]; rows = []
for fb in [2, 3, 4, 5, 6, 8]:
    for combo in itertools.product([3, 4, 8], repeat=len(small)):
        cfg = dict(zip(small, combo)); cfg["fc1"] = fb
        rows.append((weight_bytes(m, cfg), evaluate(quantize_weights(m, cfg), search, dev), cfg))
uni = {b: (weight_bytes(m, b), evaluate(quantize_weights(m, b), search, dev)) for b in [2, 3, 4, 5, 6, 8]}
rows.sort(key=lambda r: (r[0], -r[1])); front, best = [], -1
for r in rows:
    if r[1] > best:
        front.append(r); best = r[1]
print(f"   {len(rows)} configurations; Pareto frontier (size, search acc, TEST acc, bits per layer):")
for b, a, cfg in front:
    t = evaluate(quantize_weights(m, cfg), te, dev)
    print(f"   {b / 1024:6.1f} KiB  {a:6.2f}%  test {t:6.2f}%   " + " ".join(f"{k}:{cfg[k]}" for k in names))
print("   uniform for comparison:")
for b in [2, 3, 4, 5, 6, 8]:
    print(f"   {uni[b][0] / 1024:6.1f} KiB  {uni[b][1]:6.2f}%  test {evaluate(quantize_weights(m, b), te, dev):6.2f}%   all layers {b} bits")

fig, ax = plt.subplots(1, 2, figsize=(14, 4.3))
ax[0].bar(names, [sens[n] for n in names], color="#C44E52"); ax[0].set_ylabel("test accuracy with this layer at 2 bits (%)")
for i, n in enumerate(names):
    ax[0].text(i, sens[n] + 1, f"{sens[n]:.1f}%\n{sizes[n]:,} weights", ha="center", fontsize=8)
ax[0].set_ylim(0, 105); ax[0].grid(alpha=.3, axis="y")
ax[0].set_title("Sensitivity is not proportional to size:\nthe tiny first and last layers hurt as much as fc1", fontsize=10)
ax[1].scatter([r[0] / 1024 for r in rows], [r[1] for r in rows], s=10, color="lightgray", label="every mixed configuration")
ax[1].plot([b / 1024 for b, _, _ in front], [a for _, a, _ in front], "o-", color="#55A868", label="Pareto frontier (mixed)")
ax[1].plot([uni[b][0] / 1024 for b in uni], [uni[b][1] for b in uni], "s--", color="#4C72B0", label="uniform 2/3/4/5/6/8 bits")
ax[1].set_ylim(86, 95); ax[1].set_xlim(140, 420); ax[1].set_xlabel("weight storage (KiB)"); ax[1].set_ylabel("accuracy on the search set (%)")
ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
ax[1].set_title("Mixed precision: more accuracy for the same memory", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "lab5_mixed_precision.png"), dpi=130); plt.close(fig)
