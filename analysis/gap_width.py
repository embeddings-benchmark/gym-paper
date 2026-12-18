"""How large a score gap between two models the gym resolves on one task with 100 queries.

For every task and every pair of the 28 models: the half-width of the 95% interval of their mean nDCG@10 gap over the
task's queries (1.96 standard errors of the paired difference, in points of nDCG times 100), and whether the interval
excludes zero. JEV-27B, pointwise. Writes tables/gap_width.csv with the median half-width over pairs and the share of
pairs separated, per task and kind of queries; the half-width shrinks with the square root of the number of queries."""

import itertools

import numpy as np

from common import GENERATOR, JUDGE, TASKS, judged, ndcg, records, save_csv

R = records()
rows = []
for queries in (GENERATOR, "original"):
    for task in TASKS:
        models, qids, top, grades, _ = judged(R[(JUDGE, "pointwise", queries)][task])
        t = 100 * np.array([[ndcg(top[m][q], grades[q], grades[q].values(), 10) for m in models] for q in qids])
        gaps = np.array([t[:, i] - t[:, j] for i, j in itertools.combinations(range(len(models)), 2)])
        half = 1.96 * gaps.std(axis=1, ddof=1) / np.sqrt(len(qids))
        rows.append({"queries": "generated" if queries == GENERATOR else "original", "task": task, "n": len(qids),
                     "half_width": round(float(np.median(half)), 2),
                     "separated": round(float(np.mean(np.abs(gaps.mean(axis=1)) > half)), 3)})
    v = np.array([r["half_width"] for r in rows if r["queries"] == rows[-1]["queries"]])
    s = np.array([r["separated"] for r in rows if r["queries"] == rows[-1]["queries"]])
    print(rows[-1]["queries"], "half-width: median", np.median(v), "min", v.min(), "max", v.max(), "| pairs separated:",
          round(s.mean(), 3))
save_csv("gap_width", rows)
