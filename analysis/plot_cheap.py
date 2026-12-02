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
fig, ax = plt.subplots(figsize=(3.0, 2.2), layout="constrained")
grid = np.linspace(x.min() - 2, x.max() + 2, 50)
rng = np.random.default_rng(0)
lines = []
for _ in range(2000):
    i = rng.integers(0, len(x), len(x))
    lines.append(np.polyval(np.polyfit(x[i], y[i], 1), grid))
lo, hi = np.percentile(lines, [2.5, 97.5], axis=0)
ax.fill_between(grid, lo, hi, color=LIGHT, alpha=0.8, lw=0)
ax.plot(grid, np.polyval(np.polyfit(x, y, 1), grid), color=GRAY, lw=.8)
ax.scatter(x, y, s=14, color=BLUE, edgecolor="white", lw=.4, zorder=3)
for m in ("Qwen/Qwen3-Embedding-8B", "sentence-transformers/all-MiniLM-L6-v2", "mteb/baseline-bm25s",
          "minishlab/potion-retrieval-32M"):
    i = models.index(m)
    left = m.endswith(("MiniLM-L6-v2", "Embedding-8B"))  # labels that would hit the inset or the edge go upper left
    ax.annotate(m.split("/")[-1].replace("baseline-bm25s", "BM25"), (x[i], y[i]), xytext=(-5, 4) if left else (5, -7),
                textcoords="offset points", fontsize=7.5, color=INK, ha="right" if left else "left")
ax.text(0.04, 0.96, f"Spearman $\\rho$ = {rho:.3f}".replace("0.", "."), transform=ax.transAxes, va="top", fontsize=8.5, color=BLUE)
ax.set_xlabel("Gym score, 100 queries per task")
ax.set_ylabel("Gym score, 10 queries per task")

inset = ax.inset_axes([0.7, 0.13, 0.27, 0.3])
inset.bar([0, 1], [calls_full / 1e3, calls_cheap / 1e3], color=[GRAY, ORANGE], width=0.6)
inset.set_xticks([0, 1], ["100 q.", "10 q."], fontsize=7.5)
inset.set_title("Judge calls", fontsize=7.5, fontweight="normal")
inset.set_yticks([])
inset.spines["left"].set_visible(False)
for i, v in enumerate([calls_full, calls_cheap]):
    inset.text(i, v / 1e3, f"{v / 1e3:.0f}k", ha="center", va="bottom", fontsize=7.5)
inset.set_ylim(0, calls_full / 1e3 * 1.25)
save(fig, "cheap")
