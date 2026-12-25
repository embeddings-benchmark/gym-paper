"""Sensitivity, as Figure 6a of Schmidt et al.: the share of the 378 pairs of our 28 models that a metric separates on
a task (paired t-test over the task's queries, p < .05; also with Holm's correction over the task's 378 pairs), with the labels' nDCG@10 and with the gym's (JEV-27B,
pointwise grades), both on the task's 100 original queries. Mean over the tasks of each suite.

Separating more pairs is not by itself being right: Section 5 tests whether the gym's choices match people's.
Writes tables/sensitivity.csv (set RECOMPUTE=1 to rebuild it) and figures/sensitivity.pdf."""

import csv
import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel

from common import JUDGE, TABLES, TASKS, judged, ndcg, records, save_csv
from plots import GYM, GRAY, INK, paper_style, save

SUITES = {"MTEB": ["ArguAna", "ClimateFEVERHardNegatives", "CQADupstackGamingRetrieval", "CQADupstackUnixRetrieval",
                   "FEVERHardNegatives", "FiQA2018", "HotpotQAHardNegatives", "SCIDOCS", "TRECCOVID",
                   "Touche2020Retrieval.v3"]}
SUITES["BRIGHT"] = [t for t in TASKS if t.startswith("Bright")]
SUITES["Other"] = [t for t in TASKS if t not in SUITES["MTEB"] + SUITES["BRIGHT"]]
assert sorted(sum(SUITES.values(), [])) == sorted(TASKS)


def label_ndcg(docs, rel, k=10):
    """nDCG@k with the task's labels as gains (as MTEB, graded labels as linear gains)."""
    return ndcg(docs, rel, rel.values(), k)


def holm(p, alpha=.05):
    """Share of the tests that stay significant after Holm's correction over all of a task's pairs."""
    n, rejected = len(p), 0
    for k, v in enumerate(np.sort(p)):
        if v > alpha / (n - k):
            break
        rejected += 1
    return rejected / n


R = None if os.path.exists(TABLES / "sensitivity.csv") and not os.environ.get("RECOMPUTE") else records()
rows = [] if R else [{k: (v if k == "task" else float(v)) for k, v in r.items()}
                     for r in csv.DictReader(open(TABLES / "sensitivity.csv"))]
for task in TASKS if R else []:
    models, queries, top, grades, qrels = judged(R[(JUDGE, "pointwise", "original")][task])
    lab = np.array([[label_ndcg(top[m][q], qrels.get(q, {})) for q in queries] for m in models])
    gym = np.array([[ndcg(top[m][q], grades[q], grades[q].values(), 10) for q in queries] for m in models])
    row = {"task": task, "queries": len(queries)}
    for name, s in (("labels", lab), ("gym", gym)):
        p = np.array([ttest_rel(s[i], s[j]).pvalue if np.any(s[i] != s[j]) else 1.0
                      for i, j in itertools.combinations(range(len(models)), 2)])
        row[name] = 100 * float(np.mean(p < .05))
        row[name + "_holm"] = 100 * holm(p)
    rows.append(row)
    print(row, flush=True)
if R:
    save_csv("sensitivity", rows)
for suffix in ("", "_holm"):
    print(f"p < .05{' (Holm)' if suffix else ''}: labels {np.mean([r['labels' + suffix] for r in rows]):.1f}%, "
          f"gym {np.mean([r['gym' + suffix] for r in rows]):.1f}%, the gym separates more on",
          sum(r["gym" + suffix] > r["labels" + suffix] for r in rows), "of", len(rows), "tasks;",
          "BRIGHT", " ".join(f"{np.mean([r[n + suffix] for r in rows if r['task'].startswith('Bright')]):.1f}"
                             for n in ("labels", "gym")))

paper_style()
by = {r["task"]: r for r in rows}
fig, ax = plt.subplots(figsize=(3.05, 1.55))
x = np.arange(len(SUITES) + 1)
groups = list(SUITES.items()) + [("All", TASKS)]
for k, (name, color) in enumerate((("labels", GRAY), ("gym", GYM))):
    vals = [np.mean([by[t][name] for t in tasks]) for _, tasks in groups]
    ax.bar(x + (k - .5) * .38, vals, width=.38, color=color, label="Labels" if name == "labels" else "MTEB Gym")
    for xi, v in zip(x, vals):
        ax.text(xi + (k - .5) * .38, v + 1.5, f"{v:.0f}", ha="center", fontsize=10, fontweight="bold", color=GYM if k else INK)
ax.set_xticks(x, [g for g, _ in groups])
ax.set_ylim(0, 100), ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("Pairs separated (%)")
ax.legend(loc="lower left", bbox_to_anchor=(0, .98), fontsize=9, ncol=2, handlelength=1, borderaxespad=0)
save(fig, "sensitivity")
