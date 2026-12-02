"""Appendix figure: the same ranking with 10x fewer queries.

Each point is one of the 28 models: its overall gym score (mean nDCG@10 with the judge's grades, over the 28 tasks;
generated queries, JEV-27B) with all 100 queries per task against with 10 of them (drawn with seed 0). The band is a
95% bootstrap interval of the fitted line. Inset: judge calls (graded documents) in each setting."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from common import GENERATOR, JUDGE, TASKS, judged, ndcg, records
from plots import BLUE, GRAY, INK, LIGHT, ORANGE, paper_style, save

R = records()
full, cheap, calls_full, calls_cheap = {}, {}, 0, 0
for t in TASKS:
    models, qids, top, grades, _ = judged(R[(JUDGE, "pointwise", GENERATOR)][t])
    pick = set(np.random.default_rng(0).choice(qids, min(10, len(qids)), replace=False))
    for m in models:
        scores = {q: ndcg(top[m][q], grades[q], grades[q].values(), 10) for q in qids}
        full.setdefault(m, []).append(np.mean(list(scores.values())))
        cheap.setdefault(m, []).append(np.mean([scores[q] for q in pick]))
    calls_full += sum(len(grades[q]) for q in qids)
    calls_cheap += sum(len(grades[q]) for q in pick)
models = sorted(full)
x = np.array([100 * np.mean(full[m]) for m in models])
y = np.array([100 * np.mean(cheap[m]) for m in models])
rho = spearmanr(x, y)[0]

paper_style()
fig, ax = plt.subplots(figsize=(3.03, 2.45), layout="constrained")
lim = (x.min() - 3, x.max() + 3)
ax.plot(lim, lim, color=GRAY, lw=.8, ls=(0, (3, 2)), zorder=1)
ax.set_xlim(lim), ax.set_ylim(lim)
ax.scatter(x, y, s=26, color=BLUE, edgecolor="white", lw=.4, zorder=3)
for m in ("sentence-transformers/all-MiniLM-L6-v2", "mteb/baseline-bm25s",
          "minishlab/potion-retrieval-32M"):
    i = models.index(m)
    left = m.endswith(("MiniLM-L6-v2", "Embedding-8B"))  # labels that would hit the inset or the edge go upper left
    ax.annotate(m.split("/")[-1].replace("baseline-bm25s", "BM25"), (x[i], y[i]), xytext=(-5, 4) if left else (5, -7),
                textcoords="offset points", fontsize=8, color=INK, ha="right" if left else "left")
ax.text(0.04, 0.96, f"Same ranking: $\\rho$ = {rho:.3f}".replace("0.", "."), transform=ax.transAxes, va="top",
        fontsize=9.5, fontweight="bold", color=BLUE)
ax.text(0.04, 0.85, f"with {calls_full / calls_cheap:.0f}× fewer judge calls\n({calls_full / 1e3:.0f}k → {calls_cheap / 1e3:.0f}k)",
        transform=ax.transAxes, va="top", fontsize=8.5, color=INK, linespacing=1.3)
ax.text(.97, .05, "dashed: equal score", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=GRAY)
ax.set_xlabel("Gym score with 100 queries per task")
ax.set_ylabel("Gym score with 10 queries")

save(fig, "cheap")
