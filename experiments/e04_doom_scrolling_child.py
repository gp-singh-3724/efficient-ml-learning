"""Experiment e04: one "doom-scrolling" child in the family.

Same family as e03: parent (clothing) → child F (clothing), child M (digits), child K (Japanese characters) → grandchild.
But the digits child now learns from JUNK: a fraction p of its labels is replaced by random ones (engagement bait:
looks like real data, teaches nothing). p = 0 is the healthy child; p = 1 is pure junk. One extra case: pure junk
for 3× longer ("scrolled longer").

Questions:
  1. Does one junk-fed child rot the WHOLE grandchild, including the tasks it never touched (clothing, kana)?
  2. Which way of combining resists it: averaging weights, or distillation (copying the children's answers)?
  3. Can a simple check catch the doom-scroller before merging? (How far did each child move from the parent?)

Run from the repo root:  .venv/bin/python -u experiments/e04_doom_scrolling_child.py      (~15 min)
"""
import copy
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e03_parent_children_grandchild as e3  # noqa: E402  (loads the three datasets)
from e03_parent_children_grandchild import D, DEV, accs, acc, distill, make_child, merge  # noqa: E402
from common import get_baseline, get_loaders  # noqa: E402


def body_vector(m):
    return torch.cat([v.flatten().float() for k, v in m.state_dict().items()
                      if not k.startswith("fc2") and "running" not in k and "num_batches" not in k])


def main():
    tr, _ = get_loaders(); parent = get_baseline(DEV, tr).eval()
    pv = body_vector(parent)
    kidF = make_child(parent, 0, 2, keep_head=True)
    kidK = make_child(parent, 2, 2, keep_head=False)
    g = torch.Generator(device="cpu").manual_seed(0)
    cases = [(0.0, 2), (0.4, 2), (0.8, 2), (1.0, 2), (1.0, 6)]
    hdr = f"   {'':40s}{'F':>7s}{'M':>7s}{'K':>7s}{'mean':>7s}  {'F+K (untouched)':>16s}"
    rows = {}
    for p, ep in cases:
        Y = D[1]["Ytr"].clone(); flip = torch.rand(len(Y), generator=g).to(DEV) < p
        Y[flip] = torch.randint(0, 10, (int(flip.sum()),), generator=g).to(DEV)
        if len(D) == 4:
            D.pop()
        D.append({**D[1], "Ytr": Y})                                   # task 3 = digits images with junk labels
        doom = make_child(parent, 3, ep, keep_head=False)
        kids, heads = [kidF, doom, kidK], [kidF.fc2, doom.fc2, kidK.fc2]
        norms = [float((body_vector(k) - pv).norm()) for k in kids]
        tag = f"junk {100 * p:.0f}%, {ep} epochs"
        print(f"\nDIGITS CHILD FED {tag}: its own clean-test digits accuracy {acc(doom, doom.fc2, 1):.2f}%")
        print(f"   distance moved from the parent  ‖child − parent‖:  F {norms[0]:.1f}   M {norms[1]:.1f}   K {norms[2]:.1f}")
        print(hdr)
        res = {}
        res["average"] = accs(merge(kids), heads)
        dg, dh = distill(parent, kids, heads); res["distillation"] = accs(dg, dh)
        others = np.median([norms[0], norms[2]]); suspect = norms[1] > 1.5 * others
        if suspect:      # check flags the digits child: merge the healthy two, keep everyone's head
            res["average + distance check"] = accs(merge([kidF, kidK]), heads)
        else:
            res["average + distance check"] = res["average"]
        for k, a in res.items():
            print(f"   {k:40s}" + "".join(f"{x:7.2f}" for x in a) + f"{(a[0] + a[2]) / 2:16.2f}"
                  + ("   ← digits child flagged & left out" if k.endswith("check") and suspect else ""))
        rows[(p, ep)] = (res, norms, acc(doom, doom.fc2, 1), suspect)

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    labels = [f"{100 * p:.0f}%\n{ep} ep" for p, ep in cases]; x = np.arange(len(cases))
    sty = {"average": ("#C44E52", "o-"), "distillation": ("#55A868", "s-"), "average + distance check": ("#4C72B0", "^--")}
    for k, (c, ls) in sty.items():
        ax[0].plot(x, [(rows[cs][0][k][0] + rows[cs][0][k][2]) / 2 for cs in cases], ls, color=c, lw=2, label=k)
        ax[1].plot(x, [rows[cs][0][k][1] for cs in cases], ls, color=c, lw=2, label=k)
    ax[1].plot(x, [rows[cs][2] for cs in cases], "k:", marker="x", label="the doom child itself")
    for a_, t in [(ax[0], "Damage to the tasks the junk child NEVER touched\n(grandchild, mean of clothing + kana)"),
                  (ax[1], "Digits accuracy (the junk child's own task)")]:
        a_.set_xticks(x); a_.set_xticklabels(labels); a_.set_xlabel("junk labels fed to the digits child"); a_.grid(alpha=.3)
        a_.set_ylabel("test accuracy (%)"); a_.set_title(t, fontsize=10); a_.legend(fontsize=8)
    w = 0.25
    for j, (nm, c) in enumerate([("F", "#4C72B0"), ("M (doom)", "#C44E52"), ("K", "#8172B2")]):
        ax[2].bar(x + (j - 1) * w, [rows[cs][1][j] for cs in cases], w, color=c, label=nm)
    ax[2].set_xticks(x); ax[2].set_xticklabels(labels); ax[2].set_ylabel("‖child − parent‖")
    ax[2].set_title("How far each child moved from the parent\n(the check: flag a child that moved > 1.5× the others)", fontsize=10)
    ax[2].legend(fontsize=8); ax[2].grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(e3.FIG, "e04_doom_scrolling_child.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
