"""Figure: the top 10 models by MTEB's labels (left) and by the gym (right), averaged over the 28 tasks.

The gym uses generated queries, JEV-27B, pointwise. A line joins each model's two places; a model in only one
top 10 shows its rank in the other list in gray."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from common import GENERATOR, JUDGE, TASKS, labels, ratings, records
from plots import ORANGE, GRAY, INK, GYM, paper_style, save

R = records()
per_task = {t: ratings(R[(JUDGE, "pointwise", GENERATOR)][t]) for t in TASKS}
models = sorted(per_task[TASKS[0]])
by_gym = dict(zip(models, rankdata([-np.mean([per_task[t][m] for t in TASKS]) for m in models])))
by_label = dict(zip(models, rankdata([-np.mean([labels(t)[m] for t in TASKS]) for m in models])))
TOP = 10
name = lambda m: (m.split("/")[-1].replace("baseline-bm25s", "BM25").replace("jina-embeddings-", "jina-")
                  .replace("-instruct", "").replace("-2.0-en", "-2.0").replace("-Embedding", "")
                  .replace("-Embed", "").replace("-embedding", ""))  # short names, as in Figure 1

paper_style()
fig, ax = plt.subplots(figsize=(3.5, 2.25), layout="constrained")
for m in models:
    a, b = by_label[m], by_gym[m]
    if a > TOP and b > TOP:
        continue
    same = abs(a - b) <= 1
    color = GYM if same else GRAY
    ya, yb = min(a, TOP + 3), min(b, TOP + 3)
    ax.plot([0, 1], [ya, yb], color=color, lw=1.2 if same else 1, alpha=0.9, solid_capstyle="round")
    if a <= TOP:
        ax.text(-0.04, a, f"{name(m)}  {int(a)}", ha="right", va="center", fontsize=8.5, color=INK)
    if b <= TOP:
        ax.text(1.04, b, f"{int(b)}  {name(m)}", ha="left", va="center", fontsize=8.5, color=INK)
    for x, r, y in ((0, a, ya), (1, b, yb)):
        if r > TOP:
            ax.text(x + (-0.04 if x == 0 else 0.04), y, f"{int(r)}", ha="right" if x == 0 else "left", va="center",
                    fontsize=8.5, color=GRAY)
ax.text(.03, -0.3, "MTEB's labels", ha="right", fontsize=9, fontweight="bold", color=INK)
ax.text(.97, -0.3, "MTEB Gym", ha="left", fontsize=9, fontweight="bold", color=GYM)
ax.set_xlim(-1.05, 2.05)
ax.set_ylim(TOP + 2.5, -1.0)
ax.axis("off")
save(fig, "top10")
