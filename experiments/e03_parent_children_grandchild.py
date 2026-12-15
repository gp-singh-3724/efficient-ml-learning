"""Experiment e03: parent → several children → one grandchild.

  parent      the pruning chapter's SmallCNN, trained on Fashion-MNIST (clothing)
  children    three copies of the parent, each keeps learning on ITS OWN task:
                child F = clothing (the parent's task), child M = MNIST digits, child K = KMNIST (Japanese characters)
              each child keeps its own 10-class output layer ("head"); the rest of the network ("body") is shared shape
  grandchild  ONE body that has to serve all three tasks (with the three small heads). Made by:
                average            average the children's body weights (one round of federated averaging)
                task arithmetic    parent + λ · Σ (child − parent), λ chosen on held-out training images
                distillation       start from the parent and learn to reproduce every child's outputs (no labels)
              baselines: parent frozen + new heads, joint training on all labels at once (needs all data in one place),
                         and averaging three children that did NOT share a parent

Part 2 repeats the loop (grandchild → next parent) for several rounds: this is federated averaging (FedAvg).
Part 3 compresses the children DIFFERENTLY (as for three different devices) and tries to merge them.

Run from the repo root:  .venv/bin/python -u experiments/e03_parent_children_grandchild.py      (~15-30 min)
"""
import copy
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "01-pruning", "code")); sys.path.insert(0, HERE)
from common import DATA_DIR, SmallCNN, get_baseline, get_device, get_loaders, prunable_layers  # noqa: E402
from e01_prune_quantize_features import global_magnitude_masks, quant_kmeans, quant_uniform  # noqa: E402

DEV = get_device(); FIG = os.path.join(HERE, "figures")
MEAN, STD = 0.2860, 0.3530
TASKS = ["F clothing", "M digits", "K kana"]
torch.manual_seed(0)


# ----------------------------------------------------------------------------- data (kept on the device)
def load(cls):
    tr, te = cls(DATA_DIR, train=True, download=True), cls(DATA_DIR, train=False, download=True)
    f = lambda d: ((d.data.float() / 255 - MEAN) / STD).unsqueeze(1).to(DEV)
    X, Y = f(tr), tr.targets.to(DEV)
    return {"Xtr": X[:55000], "Ytr": Y[:55000], "Xval": X[55000:], "Yval": Y[55000:], "Xte": f(te), "Yte": te.targets.to(DEV)}


D = [load(datasets.FashionMNIST), load(datasets.MNIST), load(datasets.KMNIST)]


def body(m, x):
    x = F.max_pool2d(F.relu(m.bn1(m.conv1(x))), 2)
    x = F.max_pool2d(F.relu(m.bn2(m.conv2(x))), 2)
    return F.relu(m.fc1(torch.flatten(x, 1)))


@torch.no_grad()
def acc(m, head, t, split="te"):
    m.eval(); X, Y = D[t]["X" + split], D[t]["Y" + split]; c = 0
    for k in range(0, len(Y), 2500):
        c += (head(body(m, X[k:k + 2500])).argmax(1) == Y[k:k + 2500]).sum().item()
    return 100 * c / len(Y)


def accs(m, heads, split="te"):
    a = [acc(m, heads[t], t, split) for t in range(3)]
    return a + [float(np.mean(a))]


# ----------------------------------------------------------------------------- training pieces
def fit(m, t, epochs, lr=5e-4, masks=None, seed=0):
    g = torch.Generator().manual_seed(seed); opt = torch.optim.Adam(m.parameters(), lr=lr)
    layers = dict(prunable_layers(m)); X, Y = D[t]["Xtr"], D[t]["Ytr"]; m.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Y), generator=g).to(DEV)
        for k in range(0, len(Y), 128):
            i = perm[k:k + 128]; loss = F.cross_entropy(m(X[i]), Y[i]); opt.zero_grad(); loss.backward()
            if masks:
                for n, mk in masks.items():
                    layers[n].weight.grad.mul_(mk)
            opt.step()
            if masks:
                with torch.no_grad():
                    for n, mk in masks.items():
                        layers[n].weight.mul_(mk)
    return m


def make_child(start, t, epochs, keep_head, seed=0):
    c = copy.deepcopy(start)
    if not keep_head:
        torch.manual_seed(100 + t); c.fc2 = nn.Linear(128, 10).to(DEV)
    return fit(c, t, epochs, seed=seed + t)


def refit_head(m, t, epochs=2):
    """Labels used: train ONLY a new head on the frozen body's features."""
    m.eval()
    with torch.no_grad():
        Fe = torch.cat([body(m, D[t]["Xtr"][k:k + 5000]) for k in range(0, 55000, 5000)])
    h = nn.Linear(128, 10).to(DEV); opt = torch.optim.Adam(h.parameters(), lr=2e-3); Y = D[t]["Ytr"]
    for _ in range(epochs):
        perm = torch.randperm(len(Y), device=DEV)
        for k in range(0, len(Y), 256):
            i = perm[k:k + 256]; loss = F.cross_entropy(h(Fe[i]), Y[i]); opt.zero_grad(); loss.backward(); opt.step()
    return h


@torch.no_grad()
def recompute_bn(m):
    """After merging weights the stored BatchNorm averages are wrong; re-measure them on unlabelled images of all tasks."""
    bns = [x for x in m.modules() if isinstance(x, nn.BatchNorm2d)]
    for b in bns:
        b.reset_running_stats(); b.momentum = None
    m.train()
    for _ in range(40):
        body(m, torch.cat([D[t]["Xtr"][torch.randint(0, 55000, (128,), device=DEV)] for t in range(3)]))
    for b in bns:
        b.momentum = 0.1
    return m


def merge(children, parent=None, lam=None, mask_aware=False):
    sds = [c.state_dict() for c in children]; out = copy.deepcopy(sds[0]); psd = parent.state_dict() if parent else None
    for k in out:
        if k.startswith("fc2") or "running" in k or "num_batches" in k:
            continue
        W = torch.stack([s[k].float() for s in sds])
        if lam is not None:
            out[k] = psd[k] + lam * (W - psd[k]).sum(0)
        elif mask_aware and W.dim() > 2:                  # conv / fc weights: average only the children that KEPT it
            out[k] = W.sum(0) / (W != 0).float().sum(0).clamp_min(1)
        else:
            out[k] = W.mean(0)
    g = copy.deepcopy(children[0]); g.load_state_dict(out)
    return recompute_bn(g)


def distill(init, teachers, heads, steps=1500, T=2.0, labels=False, masks=None):
    """Grandchild = one body + 3 heads, trained on a mixed batch from all three tasks. Default: copy the children's
    soft outputs (no labels). labels=True: ordinary joint training on the true labels instead."""
    g = copy.deepcopy(init); hs = [copy.deepcopy(h) for h in heads]
    opt = torch.optim.Adam(list(g.parameters()) + [p for h in hs for p in h.parameters()], lr=5e-4)
    layers = dict(prunable_layers(g))
    for tch in teachers:
        tch.eval()
    for _ in range(steps):
        g.train(); idx = [torch.randint(0, 55000, (128,), device=DEV) for _ in range(3)]
        xs = [D[t]["Xtr"][idx[t]] for t in range(3)]; fs = body(g, torch.cat(xs)).split(128); loss = 0
        for t in range(3):
            out = hs[t](fs[t])
            if labels:
                loss = loss + F.cross_entropy(out, D[t]["Ytr"][idx[t]])
            else:
                with torch.no_grad():
                    tl = teachers[t](xs[t])
                loss = loss + F.kl_div(F.log_softmax(out / T, 1), F.softmax(tl / T, 1), reduction="batchmean") * T * T
        opt.zero_grad(); loss.backward()
        if masks:
            for n, mk in masks.items():
                if layers[n].weight.grad is not None:          # the unused original head gets no gradient
                    layers[n].weight.grad.mul_(mk)
        opt.step()
        if masks:
            with torch.no_grad():
                for n, mk in masks.items():
                    layers[n].weight.mul_(mk)
    return g, hs


def compress(m, sparsity, bits, t=None, retrain=True):
    c = copy.deepcopy(m); masks = global_magnitude_masks(c, sparsity)
    with torch.no_grad():
        for n, l in prunable_layers(c):
            l.weight.mul_(masks[n])
    if retrain and t is not None:
        fit(c, t, 1, lr=3e-4, masks=masks)
    with torch.no_grad():
        for _, l in prunable_layers(c):
            l.weight.copy_(quant_uniform(l.weight, bits) if bits == 8 else quant_kmeans(l.weight, bits))
    return c, masks


def density(m):
    ws = [l.weight for n, l in prunable_layers(m) if not n.startswith("fc2")]
    return sum(int((w != 0).sum()) for w in ws) / sum(w.numel() for w in ws)


def row(name, a, extra=""):
    print(f"   {name:44s} " + "  ".join(f"{x:6.2f}" for x in a) + f"   {extra}")


# ----------------------------------------------------------------------------- main
def main():
    tr, _ = get_loaders(); parent = get_baseline(DEV, tr).eval()
    hdr = "   " + " " * 44 + " " + "  ".join(f"{s[:6]:>6s}" for s in ["F", "M", "K", "mean"])
    R = {}

    print("PART 1 · one generation: parent → 3 children (2 epochs each, own task) → 1 grandchild")
    print(hdr)
    ph = [refit_head(parent, t) for t in range(3)]
    R["parent frozen + new heads"] = accs(parent, ph); row("parent frozen + new heads (labels for heads)", R["parent frozen + new heads"])
    kids = [make_child(parent, t, 2, keep_head=(t == 0)) for t in range(3)]
    kh = [k.fc2 for k in kids]
    R["children (3 separate models)"] = [acc(kids[t], kh[t], t) for t in range(3)]
    R["children (3 separate models)"].append(float(np.mean(R["children (3 separate models)"])))
    row("children, each on its own task (3 models)", R["children (3 separate models)"])
    print("   -- each child on the OTHER tasks (forgetting): child F on F/M/K with re-fitted heads --")
    for t in range(3):
        rh = [refit_head(kids[t], u) if u != t else kh[t] for u in range(3)]
        row(f"   child {'FMK'[t]} body, heads re-fitted", accs(kids[t], rh))

    avg = merge(kids)
    R["grandchild: average"] = accs(avg, kh); row("grandchild: average (FedAvg, 1 round)", R["grandchild: average"])
    R["grandchild: average + refit heads"] = accs(avg, [refit_head(avg, t) for t in range(3)])
    row("grandchild: average + re-fitted heads", R["grandchild: average + refit heads"])
    best = None
    for lam in [0.2, 1 / 3, 0.5, 0.7, 1.0]:
        ta = merge(kids, parent=parent, lam=lam); v = accs(ta, kh, "val")[3]
        print(f"      task arithmetic λ = {lam:.2f}: validation mean {v:.2f}%")
        if best is None or v > best[0]:
            best = (v, lam, ta)
    R["grandchild: task arithmetic"] = accs(best[2], kh); row(f"grandchild: task arithmetic (best λ = {best[1]:.2f})", R["grandchild: task arithmetic"])
    dg, dh = distill(parent, kids, kh)
    R["grandchild: distillation"] = accs(dg, dh); row("grandchild: distillation (no labels)", R["grandchild: distillation"])
    jg, jh = distill(parent, kids, kh, labels=True)
    R["joint training (all labels, one place)"] = accs(jg, jh); row("joint training on all labels (upper bound)", R["joint training (all labels, one place)"])
    strangers = []
    for t in range(3):
        torch.manual_seed(7 + 11 * t); s = SmallCNN().to(DEV); strangers.append(fit(s, t, 2, lr=1e-3, seed=50 + t))
    R["average of children with NO shared parent"] = accs(merge(strangers), [s.fc2 for s in strangers])
    row("average of children with NO shared parent", R["average of children with NO shared parent"])
    row("   (those 3 strangers, each on its own task)", [acc(strangers[t], strangers[t].fc2, t) for t in range(3)] + [0])

    print("\nPART 2 · repeat the loop: grandchild becomes the next parent (1 epoch per child per round)")
    gm, heads = parent, [parent.fc2, None, None]; rounds = []
    for r in range(1, 6):
        ks = []
        for t in range(3):
            c = copy.deepcopy(gm)
            if heads[t] is None:
                torch.manual_seed(100 + t); c.fc2 = nn.Linear(128, 10).to(DEV)
            else:
                c.fc2 = copy.deepcopy(heads[t])
            ks.append(fit(c, t, 1, seed=1000 * r + t))
        heads = [k.fc2 for k in ks]; gm = merge(ks)
        a = accs(gm, heads); ka = float(np.mean([acc(ks[t], heads[t], t) for t in range(3)])); rounds.append((a, ka))
        row(f"round {r}: grandchild (children mean {ka:.2f})", a)

    print("\nPART 3 · children compressed DIFFERENTLY (as for 3 devices), then merged")
    spec = [(0.5, 8), (0.9, 4), (0.75, 4)]
    ck, cm = zip(*[compress(kids[t], *spec[t], t=t) for t in range(3)])
    ckh = [c.fc2 for c in ck]
    for t in range(3):
        print(f"   child {'FMK'[t]}: {100 * spec[t][0]:.0f}% pruned, {spec[t][1]}-bit → {acc(ck[t], ckh[t], t):.2f}% on its task")
    overlap = np.mean([float(((cm[0][n] * cm[1][n] * cm[2][n]).sum() / cm[1][n].sum()).item()) for n in cm[0] if not n.startswith("fc2")])
    print(f"   of child M's kept weights, {100 * overlap:.0f}% are also kept by BOTH other children (shared parent → similar masks)")
    print(hdr)
    R3 = {}
    na = merge(list(ck)); R3["naive average"] = (accs(na, ckh), density(na)); row("naive average", R3["naive average"][0], f"density {density(na):.2f}")
    ma = merge(list(ck), mask_aware=True); R3["mask-aware average"] = (accs(ma, ckh), density(ma))
    row("mask-aware average (divide by # children that kept it)", R3["mask-aware average"][0], f"density {density(ma):.2f}")
    dg3, dh3 = distill(parent, list(ck), ckh); R3["distillation"] = (accs(dg3, dh3), density(dg3))
    row("distillation from the compressed children", R3["distillation"][0], f"density {density(dg3):.2f}")
    mk = global_magnitude_masks(dg3, 0.75)
    with torch.no_grad():
        for n, l in prunable_layers(dg3):
            l.weight.mul_(mk[n])
    sg, sh = distill(dg3, list(ck), dh3, steps=800, masks=mk)
    with torch.no_grad():
        for _, l in prunable_layers(sg):
            l.weight.copy_(quant_kmeans(l.weight, 4))
    R3["distill, then compress grandchild 75%/4-bit"] = (accs(sg, sh), density(sg))
    row("  ... then grandchild pruned 75% + 4-bit (distil-retrained)", R3["distill, then compress grandchild 75%/4-bit"][0], f"density {density(sg):.2f}")
    R3["compressed children (3 models)"] = ([acc(ck[t], ckh[t], t) for t in range(3)], 0)
    R3["compressed children (3 models)"][0].append(float(np.mean(R3["compressed children (3 models)"][0])))

    # ----------------------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 3, figsize=(20, 5.2), gridspec_kw={"width_ratios": [1.6, 1, 1.2]})
    names = list(R.keys()); cols = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
    for j in range(4):
        ax[0].bar(np.arange(len(names)) + (j - 1.5) * 0.2, [R[n][j] for n in names], 0.2, color=cols[j], label=["F clothing", "M digits", "K kana", "mean"][j])
    ax[0].set_xticks(range(len(names))); ax[0].set_xticklabels(names, fontsize=8, rotation=25, ha="right")
    ax[0].set_ylim(0, 112); ax[0].set_ylabel("test accuracy (%)"); ax[0].legend(fontsize=8, loc="upper center", ncol=4); ax[0].grid(alpha=.3, axis="y")
    ax[0].set_title("One generation: parent → 3 children → 1 grandchild", fontsize=11)
    rr = range(1, len(rounds) + 1)
    ax[1].plot(rr, [r[0][3] for r in rounds], "o-", color="#C44E52", lw=2, label="grandchild (mean of 3 tasks)")
    ax[1].plot(rr, [r[1] for r in rounds], "s--", color="#999999", label="children before merging")
    ax[1].axhline(R["joint training (all labels, one place)"][3], color="#55A868", ls=":", label="joint training (upper bound)")
    ax[1].set_xlabel("round (grandchild becomes the next parent)"); ax[1].set_ylabel("mean test accuracy (%)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    ax[1].set_title("Repeating the loop = federated averaging", fontsize=11)
    n3 = list(R3.keys())
    for j in range(4):
        ax[2].bar(np.arange(len(n3)) + (j - 1.5) * 0.2, [R3[n][0][j] for n in n3], 0.2, color=cols[j])
    ax[2].set_xticks(range(len(n3))); ax[2].set_xticklabels(n3, fontsize=8, rotation=25, ha="right")
    ax[2].set_ylim(0, 100); ax[2].grid(alpha=.3, axis="y")
    ax[2].set_title("Children compressed differently\n(F 50%/8-bit, M 90%/4-bit, K 75%/4-bit)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "e03_parent_children_grandchild.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
