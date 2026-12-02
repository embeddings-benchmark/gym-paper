"""Figure: agreement with the labels on each task (Spearman correlation over the 28 models, JEV-27B, pointwise).

Per task: the gym with generated queries, with the task's original queries, and the control in which every document
without a label gets grade 0, so only the judge's grades of labelled documents separate the models. The gap between
the gym and the labels closes on every task in the control: the disagreements come from documents the labels never
assessed. Reads tables/per_task.csv (per_task_data.py). Drawn at column width."""

import csv

import matplotlib.pyplot as plt

from common import TABLES
from plots import BLUE, GRAY, INK, LIGHT, NAMES, ORANGE, paper_style, save

paper_style()
rows = [{k: (v if k == "task" else float(v)) for k, v in r.items()} for r in csv.DictReader(open(TABLES / "per_task.csv"))]
rows.sort(key=lambda r: r["generated"])
fig, ax = plt.subplots(figsize=(3.05, 3.7))
for i, r in enumerate(rows):
    lo = min(r["generated"], r["original"])
    ax.plot([lo, r["unlabelled_flat"]], [i, i], color=LIGHT, lw=1, zorder=1)
    ax.scatter(r["unlabelled_flat"], i, marker="D", s=11, color=GRAY, zorder=2, lw=0)
    ax.scatter(r["original"], i, marker="s", s=14, facecolor="white", edgecolor=ORANGE, lw=.9, zorder=3)
    ax.scatter(r["generated"], i, marker="o", s=16, color=BLUE, zorder=4, lw=0)
ax.set_yticks(range(len(rows)), [NAMES[r["task"]] for r in rows], fontsize=7.5)
ax.set_ylim(-.7, len(rows) - .3)
ax.set_xlim(-.55, 1.03)
ax.set_xticks([-.5, 0, .5, 1], ["−.5", "0", ".5", "1"])
ax.axvline(0, color=INK, lw=.4, ls=(0, (2, 2)), zorder=0)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("Agreement with the labels' ranking (Spearman)")
for marker, kw, label in (("o", dict(color=BLUE), "Gym, generated queries"),
                          ("s", dict(facecolor="white", edgecolor=ORANGE, lw=.9), "Gym, original queries"),
                          ("D", dict(color=GRAY), "Unlabelled documents graded 0")):
    ax.scatter([], [], marker=marker, s=14, label=label, **kw)
ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.0), fontsize=7.5, ncol=2, handletextpad=.1, columnspacing=.8,
          borderaxespad=.2)
save(fig, "per_task")
