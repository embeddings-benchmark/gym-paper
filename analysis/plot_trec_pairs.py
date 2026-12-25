"""Figure: every pair of the 28 models on TREC DL, oriented so that NIST's labels favour the first model. x: the
gap in nDCG@10 with NIST's labels; y: the gap in the gym's score (JEV-27B, pointwise). A point above zero means the
gym picks NIST's winner. Pairs whose NIST scores differ significantly (paired t-test over the 97 queries, Holm) are
blue. The shaded half is where the gym picks the other model. Left: the gym on TREC's own queries; right: on 100
queries it wrote itself. As Figure 7b of Schmidt et al.

Reads data/trec_dl/pair_gaps.json, made by rcp-baseline/trecdl/significant_pairs.py."""

import json

import matplotlib.pyplot as plt

from common import DATA
from plots import GYM, INK, LIGHT, ORANGE_PALE, save

pairs = json.loads((DATA / "trec_dl" / "pair_gaps.json").read_text())
PANELS = (("gym_real_pointwise", "TREC's queries"), ("gym_generated_pointwise", "Generated queries"))

fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.0), sharey=True)
top = max(abs(p[k]) for p in pairs for k, _ in PANELS) * 100 * 1.08
for ax, (key, title) in zip(axes, PANELS):
    ax.axhspan(-.55 * top, 0, color=ORANGE_PALE, zorder=0, lw=0)
    ax.axhline(0, color=INK, lw=1.2)
    for sig in (False, True):
        pts = [p for p in pairs if p["holm"] == sig]
        ax.scatter([100 * p["nist_gap"] for p in pts], [100 * p[key] for p in pts], s=24 if sig else 14,
                   color=GYM if sig else LIGHT, edgecolor="white" if sig else "none", lw=.6, zorder=3 if sig else 2)
    sig = [p for p in pairs if p["holm"]]
    right = sum(p[key] > 0 for p in sig)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.text(.97, .05, f"{right} of {len(sig)}\nsignificant pairs\nright",
            transform=ax.transAxes, ha="right", va="bottom", color=GYM, fontsize=13, fontweight="bold")
    ax.set_xlabel("NIST's gap")
    ax.set_xlim(0, None), ax.set_ylim(-.55 * top, top)
axes[0].set_ylabel("Gym's gap")
fig.tight_layout(w_pad=1.5)
save(fig, "trec_pairs_both_queries")  # figures/trec_pairs is the paper's figure, from plot_human_agreement.py
