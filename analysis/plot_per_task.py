"""Figure: agreement with the labels on each task (Spearman correlation over the 28 models, JEV-27B, pointwise).

Grouped by suite. Blue bars: the gym with generated queries; light blue bars behind: with the task's original queries; grey
diamonds: the control in which every document without a label gets grade 0, so only the judge's grades of labelled
documents separate the models. Pony is left out of the figure: on its labels almost every model scores near zero
(median nDCG@10 .04), so its reference ranking is mostly noise (its control reaches .989). Reads tables/per_task.csv
(per_task_data.py). Drawn at column width."""

import csv

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import TABLES, TASKS
from plots import GYM, GRAY, NAMES, ORIG, ORIG_FILL, ORIG_TEXT, paper_style, save

paper_style()
by = {r["task"]: {k: float(v) for k, v in r.items() if k != "task"} for r in csv.DictReader(open(TABLES / "per_task.csv"))}
OTHER = ["SciFact", "NFCorpus", "FinQARetrieval", "AppsRetrieval", "AILACasedocs", "CUREv1"]
GROUPS = [("MTEB(eng, v2)", [t for t in TASKS if not t.startswith("Bright") and t not in OTHER]),
          ("BRIGHT", [t for t in TASKS if t.startswith("Bright") and t != "BrightPonyRetrieval"]),
          ("Other domains", OTHER)]

fig, axes = plt.subplots(3, 1, figsize=(1.93, 4.75), sharex=True,
                         gridspec_kw={"height_ratios": [len(ts) for _, ts in GROUPS], "hspace": .3})
for ax, (group, ts) in zip(axes, GROUPS):
    ts = sorted(ts, key=lambda t: -by[t]["generated"])
    for i, t in enumerate(ts):
        r = by[t]
        # original queries: a wide pale bar behind; generated queries: a narrower blue bar in front, so the two
        # never cross each other's edges; both values in two small columns on the right, as in a table
        ax.barh(i, max(r["original"], 0), height=.8, facecolor=ORIG_FILL, edgecolor=ORIG, lw=.6, zorder=1)
        ax.barh(i, r["generated"], height=.48, color=GYM, zorder=2)
        for x, key, color in ((1.29, "generated", GYM), (1.58, "original", ORIG_TEXT)):
            ax.text(x, i, f"{r[key]:.2f}".lstrip("0"), va="center", ha="right", fontsize=8.5, fontweight="bold", color=color)
        ax.scatter(r["unlabelled_flat"], i, marker="D", s=10, color=GRAY, zorder=4, lw=0)
    ax.set_yticks(range(len(ts)), [NAMES[t] for t in ts], fontsize=8.5)
    ax.set_ylim(len(ts) - .4, -.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 1)
    ax.set_title(group, loc="left", fontsize=9.5, pad=2)
axes[-1].set_xlim(0, 1.59)
for x, head, color in ((1.29, "Syn.", GYM), (1.58, "Orig.", ORIG_TEXT)):  # column heads, centred over the values
    axes[0].text(x - .08, -1.25, head, ha="center", va="bottom", fontsize=8.5, color=color)
axes[-1].set_xticks([0, .25, .5, .75, 1], ["0", ".25", ".5", ".75", "1"])
axes[-1].set_xlabel("Agreement with the labels (Spearman)", x=.36)
handles = [Patch(color=GYM, label="Synthetic"),
           Patch(facecolor=ORIG_FILL, edgecolor=ORIG, lw=.6, label="Original"),
           Line2D([], [], marker="D", ms=3.5, color=GRAY, ls="none", label="Labelled docs only")]
fig.subplots_adjust(top=.915)
fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(.93, .955), ncol=3, fontsize=8.5, handlelength=1,
           handletextpad=.35, columnspacing=.8, borderaxespad=0)
save(fig, "per_task")
