"""Experiment e06b (idea I4, follow-up to e06): is it the START or the DIVERSITY that breaks weight merging?

In e06, weight averaging broke as soon as the children started from different initial weights (L1), and the most
diverse family (L3) merged better than L1. Here every child starts from the SAME initial weights and only their
data and/or their way of seeing the images differ:

    S0 same start                      only the order of the data differs (= e06's L0)
    S1 same start + own data           each child sees its own fifth of the images (disjoint)
    S2 same start + own way            all images, each child its own augmentation: none / shift / rotate / noise / erase
    S3 same start + own data + own way both (= e06's L3, but with a shared start)

Same parent, feature space, children and combiners as e06 (imported from it).
Run from the repo root:  .venv/bin/python -u experiments/e06b_same_start.py      (~8 min)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e06_diverse_children import (DATA_DIR, DEV, FIG, MEAN, STD, WAYS, FeatureSpace, acc_from, build_parent,  # noqa: E402
                                  disagreement, distil, probs, train_child, weight_average)

FAMILIES = ["S0 same start", "S1 + own data", "S2 + own way", "S3 + own data + way"]
E06 = {"L1 own start": (93.93, 94.28, 79.22, 93.54, 4.4), "L3 own way": (92.02, 93.01, 84.24, 91.82, 11.7)}   # e06 results


def main():
    torch.manual_seed(0)
    parent = build_parent()
    tr, te = datasets.KMNIST(DATA_DIR, train=True, download=True), datasets.KMNIST(DATA_DIR, train=False, download=True)
    norm = lambda d: ((d.data.float() / 255 - MEAN) / STD).unsqueeze(1).to(DEV)
    X, Y = norm(tr), tr.targets.to(DEV)
    D = {"Xtr": X[:55000], "Ytr": Y[:55000], "Xte": norm(te), "Yte": te.targets.to(DEV)}
    fs = FeatureSpace(parent, D["Xtr"])
    D["Ctr"], D["Cte"] = fs.all_codes(D["Xtr"]), fs.all_codes(D["Xte"])
    allidx = torch.arange(55000, device=DEV)
    shards = torch.randperm(55000, generator=torch.Generator().manual_seed(0)).to(DEV).chunk(5)

    res = {}
    for F_, name in enumerate(FAMILIES):
        own_data, own_way = F_ in (1, 3), F_ in (2, 3)
        kids = [train_child(fs, D, shards[k] if own_data else allidx, init_seed=0, order_seed=k + 1,
                            way=WAYS[k] if own_way else "none") for k in range(5)]
        ps = [probs(c, D["Cte"]) for c in kids]
        singles = [acc_from(p, D["Yte"]) for p in ps]
        r = {"singles": singles, "best": max(singles), "disagree": disagreement(ps),
             "ensemble": acc_from(torch.stack(ps).mean(0), D["Yte"]),
             "wavg": acc_from(probs(weight_average(kids), D["Cte"]), D["Yte"]),
             "distil": acc_from(probs(distil(kids, D), D["Cte"]), D["Yte"])}
        res[name] = r
        print(f"\n{name}: children " + " ".join(f"{a:.2f}" for a in singles) + f"  (disagree on {r['disagree']:.1f}%)")
        print(f"   best child {r['best']:.2f}% · ensemble {r['ensemble']:.2f}% · weight avg {r['wavg']:.2f}% "
              f"(loss {r['best'] - r['wavg']:+.2f} vs best) · distilled {r['distil']:.2f}%")

    # ---------------- figure: weight-average loss vs disagreement, same start (e06b) vs own start (e06)
    C1, C4 = "#4C72B0", "#C44E52"
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(FAMILIES)); w = 0.2
    for j, (key, lab, col) in enumerate([("best", "best single child", C1), ("ensemble", "ensemble (5× cost)", "#55A868"),
                                          ("wavg", "weight average (1×)", C4), ("distil", "distilled (1×)", "#DD8452")]):
        vals = [res[n][key] for n in FAMILIES]
        a.bar(x + (j - 1.5) * w, vals, w, label=lab, color=col)
        for xi, v in zip(x + (j - 1.5) * w, vals):
            a.text(xi, v + 0.3, f"{v:.1f}", ha="center", fontsize=7.5)
    lo = min(min(res[n][k] for k in ["best", "ensemble", "wavg", "distil"]) for n in FAMILIES)
    a.set_ylim(max(0, lo - 6), 100); a.set_xticks(x); a.set_xticklabels(FAMILIES, fontsize=8.5)
    a.set_ylabel("KMNIST test accuracy (%)"); a.set_title("All five children start from the SAME weights")
    a.legend(fontsize=8, loc="lower left")
    b.scatter([res[n]["disagree"] for n in FAMILIES], [res[n]["best"] - res[n]["wavg"] for n in FAMILIES],
              color=C1, s=60, label="same start (e06b)", zorder=3)
    for n in FAMILIES:
        b.annotate(n.split()[0], (res[n]["disagree"], res[n]["best"] - res[n]["wavg"]), xytext=(6, 4),
                   textcoords="offset points", fontsize=8)
    b.scatter([v[4] for v in E06.values()], [v[0] - v[2] for v in E06.values()], color=C4, marker="s", s=60,
              label="own start (e06)", zorder=3)
    for n, v in E06.items():
        b.annotate(n.split()[0], (v[4], v[0] - v[2]), xytext=(6, 4), textcoords="offset points", fontsize=8)
    b.axhline(0, color="grey", lw=0.8)
    b.set_xlabel("children disagree (% of test images)"); b.set_ylabel("weight-average loss vs best child (points)")
    b.set_title("Is it the start or the diversity?"); b.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "e06b_same_start.png"), dpi=130); plt.close(fig)
    print("\nFigure: experiments/figures/e06b_same_start.png")


if __name__ == "__main__":
    main()
