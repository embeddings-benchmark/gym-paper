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
colors = [GRAY, "#7aa0dc", BLUE]
names = ["Not relevant", "Relevant", "Highly relevant"]
paper_style()
fig, ax = plt.subplots(figsize=(3.03, 1.9), layout="constrained")
w = .27
for r in range(3):
    xs = np.arange(6) + (r - 1) * w
    ax.bar(xs, share[r], width=w, color=colors[r], label=f"{names[r]} (mean {mean[r]:.1f})")
ax.set_xticks(range(6), [str(g) for g in range(6)])
ax.set_xlabel("Judge's grade")
ax.set_ylabel("Share of documents (%)")
ax.set_ylim(0, 56)
ax.set_yticks([0, 25, 50])
# each label named above its tallest bar, in its colour, with its mean grade
for r, (x, ha) in enumerate([(0 - w, "left"), (2, "center"), (3 + w, "center")]):
    top = share[r].max()
    ax.text(x - (w / 2 if ha == "left" else 0), top + 1.5, f"{names[r]}\nmean {mean[r]:.1f}", ha=ha, va="bottom",
            fontsize=8, color=colors[r], linespacing=1.1)
save(fig, "grades_vs_labels")
