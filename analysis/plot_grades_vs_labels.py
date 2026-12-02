"""Appendix figure: the judge's grades against the tasks' own relevance labels.

Every document the judge graded for the original queries (JEV-27B, 28 tasks), by its relevance label: not relevant
(no label or 0), relevant (1), highly relevant (2 or more). Each row shows how that row's documents spread over the
judge's grade, rounded to 0-5; rows sum to 100%."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from common import JUDGE, TASKS, judged, records
from plots import BLUE, GRAY, INK, paper_style, save

R = records()
LEVELS = ["Not relevant", "Relevant", "Highly rel."]
counts = np.zeros((3, 6))
for t in TASKS:
    _, qids, _, grades, qrels = judged(R[(JUDGE, "pointwise", "original")][t])
    for q in qids:
        for d, g in grades[q].items():
            counts[min(qrels[q].get(d, 0), 2), int(round(g))] += 1
share = 100 * counts / counts.sum(1, keepdims=True)
print(counts.sum(1))

mean = (counts * np.arange(6)).sum(1) / counts.sum(1)
shades = LinearSegmentedColormap.from_list("blue", ["#e8eef8", BLUE])(np.linspace(0, 1, 6))
paper_style()
fig, ax = plt.subplots(figsize=(3.03, 1.95), layout="constrained")
for r in range(3):
    left = 0
    for g in range(6):
        v = share[r, g]
        ax.barh(r, v, left=left, color=shades[g], height=.6, edgecolor="white", lw=.6)
        if v >= 6:
            ax.text(left + v / 2, r, f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if g >= 3 else INK)
        left += v
    ax.text(101.5, r, f"{mean[r]:.1f}", ha="left", va="center", fontsize=8.5, color=INK)
ax.text(101.5, -.62, "mean", ha="left", va="center", fontsize=8, color=GRAY)
for g in range(6):  # colour key for the judge's grade, above the bars
    ax.add_patch(plt.Rectangle((g * 16.7, -1.25), 15.5, .3, color=shades[g], clip_on=False))
    ax.text(g * 16.7 + 7.75, -1.1, str(g), ha="center", va="center", fontsize=8,
            color="white" if g >= 3 else INK, clip_on=False)
ax.text(50, -1.55, "Judge's grade", ha="center", va="bottom", fontsize=8.5, color=INK, clip_on=False)
ax.set_yticks(range(3), [f"{name}\n{int(n):,} docs" for name, n in zip(LEVELS, counts.sum(1))], fontsize=8.5)
ax.set_ylim(2.5, -1.7)
ax.set_xlim(0, 100)
ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
save(fig, "grades_vs_labels")
