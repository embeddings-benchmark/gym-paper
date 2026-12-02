"""Figure 1: the gym's overall ranking of the 28 models against the ranking from MTEB's labels on the same 28 tasks.

A model's overall score is its mean over the tasks: the gym's score with generated queries (JEV-27B grading each
document), and nDCG@10 on the task's own labels. Each point is one model; rho is the Spearman correlation."""


import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from common import GENERATOR, JUDGE, TASKS, labels, overall_agreement, ratings, records
from plots import GRAY, INK, MAIN, paper_style, save

R = records()
per_task = {t: ratings(R[(JUDGE, "pointwise", GENERATOR)][t]) for t in TASKS}
models = sorted(per_task[TASKS[0]])
gym = {m: np.mean([per_task[t][m] for t in TASKS]) for m in models}
truth = {m: np.mean([labels(t)[m] for t in TASKS]) for m in models}
by_gym = dict(zip(models, rankdata([-gym[m] for m in models])))
by_label = dict(zip(models, rankdata([-truth[m] for m in models])))
rho = overall_agreement(per_task)


def draw(ax, color):
    ax.plot([0, 29], [0, 29], color=GRAY, lw=.7, ls=(0, (3, 2)), zorder=1)
    ax.scatter([by_label[m] for m in models], [by_gym[m] for m in models], s=14, color=color, edgecolor="white",
               lw=.4, zorder=3)
    top = ["Qwen/Qwen3-Embedding-8B", "Qwen/Qwen3-Embedding-4B", "Linq-AI-Research/Linq-Embed-Mistral"]
    for i, m in enumerate(top):  # the top three, named; the same by both
        ax.annotate(m.split("/")[-1], (by_label[m], by_gym[m]), xytext=(4, -3 - 4.5 * i), textcoords="offset points",
                    fontsize=6, color=INK, va="top")
    ax.text(.04, .04, f"Spearman $\\rho$ = {rho:.2f}\nsame top 3", transform=ax.transAxes, fontsize=7, color=color,
            va="bottom")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks([1, 7, 14, 21, 28])
    ax.set_xlim(29.2, -0.2)
    ax.set_ylim(29.2, -0.2)
    ax.set_aspect("equal")
    ax.set_xlabel("Rank by MTEB's labels")
    ax.set_ylabel("Rank by MTEB Gym")


paper_style()
fig, ax = plt.subplots(figsize=(2.6, 2.4))
draw(ax, MAIN)
save(fig, "overall")
