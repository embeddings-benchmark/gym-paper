"""Figure: how agreement with MTEB's labels changes with the judge, the query writer, and the number of judgments.

Solid: agreement of the gym's overall ranking (mean over the 28 tasks) with MTEB's labels. Dashed: mean agreement
on single tasks (tables/per_task_scaling.csv from per_task_data.py, and the per-task tables of num_queries.py and
num_documents.py). Four panels:
(a) judges of 4B to 35B parameters, on generated (DeepSeek-V4-Flash) and original queries;
(b) the four query writers (DS: DeepSeek-V4-Flash, MM: MiniMax-M2.7, Q27B: Qwen3.8-27B, Q4B: Qwen3.5-4B), JEV-27B judging, against the original queries (dashed);
(c) queries per task (mean of 20 random draws, band: 2.5th to 97.5th percentile);
(d) documents the judge grades per model and query.
Reads the records (as main_table.py) and tables/num_queries_overall.csv, tables/num_documents_overall.csv (from
num_queries.py and num_documents.py). Drawn at its printed size, full text width. Replaces small_models and how_much."""

import csv

import matplotlib.pyplot as plt
import numpy as np

from common import GENERATOR, JUDGE, TABLES, TASKS, overall_agreement, ratings, records
from plots import GYM, INK, ORIG, paper_style, save

paper_style()
R = records()


def overall(key):
    return overall_agreement({t: ratings(R[key][t]) for t in TASKS})


def read(name):
    out = {}
    for r in csv.DictReader(open(TABLES / f"{name}_overall.csv")):
        out.setdefault(r["queries"], []).append({k: float(v) for k, v in r.items() if k != "queries"})
    return out


SERIES = (("original", ORIG, "s", "Original queries"), (GENERATOR, GYM, "o", "Synthetic queries"))
JUDGES = [("4B", "decider-4b"), ("9B", "JEV-9B"), ("27B", "JEV-27B"), ("35B", "JEV-35B")]
WRITERS = [("DS", "DeepSeek-V4-Flash"), ("MM", "MiniMax-M2.7"), ("Q27B", "Qwen3.8-27B"), ("Q4B", "Qwen3.5-4B")]

PER_TASK = {(r["name"], r["queries"]): float(r["per_task"]) for r in csv.DictReader(open(TABLES / "per_task_scaling.csv"))}


def read_per_task(name):
    """{queries: (sorted n, mean agreement over tasks)} from tables/<name>_per_task.csv."""
    out = {}
    for r in csv.DictReader(open(TABLES / f"{name}_per_task.csv")):
        out.setdefault(r["queries"], {}).setdefault(float(r["n"]), []).append(float(r["agreement"]))
    return {q: (sorted(v), [np.mean(v[n]) for n in sorted(v)]) for q, v in out.items()}


DASH = (0, (3, 1.5))
fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.9), sharey=True, layout="constrained")
fig.get_layout_engine().set(w_pad=.07)  # room between the panels' outer tick labels
a, b, c, d = axes
for queries, color, marker, _ in SERIES:
    a.plot(range(4), [overall((j, "pointwise", queries)) for _, j in JUDGES], color=color, marker=marker)
    a.plot(range(4), [PER_TASK[(j, queries)] for _, j in JUDGES], color=color, marker=marker, ls=DASH, mfc="white")
a.set_xticks(range(4), [size for size, _ in JUDGES])
a.set_xlabel("Judge size")
a.set_title("(a) Judge", loc="left")

b.axhline(overall((JUDGE, "pointwise", "original")), color=ORIG, lw=1)
b.axhline(PER_TASK[("original", "original")], color=ORIG, lw=1, ls=DASH)
b.plot(range(4), [overall((JUDGE, "pointwise", w)) for _, w in WRITERS], color=GYM, marker="o", ls="none")
b.plot(range(4), [PER_TASK[(w, w)] for _, w in WRITERS], color=GYM, marker="o", mfc="white", ls="none")
b.set_xticks(range(4), [name for name, _ in WRITERS])
b.set_xlabel("Query writer")
b.set_title("(b) Query writer", loc="left")

for ax, name, xlabel, title in ((c, "num_queries", "Queries per task", "(c) Queries"),
                                (d, "num_documents", "Documents judged per list", "(d) Documents")):
    data, per = read(name), read_per_task(name)
    for queries, color, marker, _ in SERIES:
        ax.plot(*per[queries], color=color, marker=marker, ls=DASH, mfc="white")
        rows = data[queries]
        xs = [r["n"] for r in rows]
        if "low" in rows[0]:
            ax.fill_between(xs, [r["low"] for r in rows], [r["high"] for r in rows], color=color, alpha=.15, lw=0)
        ax.plot(xs, [r["agreement"] for r in rows], color=color, marker=marker)
    ax.set_xscale("log")
    ax.set_xticks(xs, [str(int(x)) for x in xs])
    ax.minorticks_off()
    ax.invert_xaxis()  # fewer judgments to the right
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")

a.set_ylim(.55, 1.0)
a.set_yticks([.6, .7, .8, .9, 1.0], [".6", ".7", ".8", ".9", "1"])
a.set_ylabel("Agreement with labels")

for queries, color, marker, label in SERIES:
    a.plot([], [], color=color, marker=marker, label=label)
a.plot([], [], color=INK, label="Overall ranking")
a.plot([], [], color=INK, ls=DASH, marker="o", mfc="white", label="Single tasks (mean)")
fig.legend(*a.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=4, fontsize=9,
           handlelength=2, borderaxespad=0)
save(fig, "cost")
