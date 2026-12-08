"""Per-task agreement with the labels, for the per-task figure and the per-task lines of the cost figure.

For each task: the gym's agreement with the labels' ranking with generated and original queries (JEV-27B,
pointwise), and the control in which every document without a label gets grade 0, so that only the judge's grades of
labelled documents separate the models (original queries). Also the per-task agreement of each judge size and query
writer. Writes tables/per_task.csv and tables/per_task_scaling.csv."""

import numpy as np
from scipy.stats import spearmanr

from common import GENERATOR, JUDGE, TASKS, agreement, judged, labels, ndcg, ratings, records, save_csv

R = records()
rows = []
for t in TASKS:
    models, queries, top, grades, qrels = judged(R[(JUDGE, "pointwise", "original")][t])
    flat = {m: np.mean([ndcg(top[m][q], {d: g for d, g in grades[q].items() if d in qrels.get(q, {})},
                             [g for d, g in grades[q].items() if d in qrels.get(q, {})], 10) for q in queries])
            for m in models}
    rows.append({"task": t, "generated": agreement(ratings(R[(JUDGE, "pointwise", GENERATOR)][t]), t),
                 "original": agreement(ratings(R[(JUDGE, "pointwise", "original")][t]), t),
                 "unlabelled_flat": agreement(flat, t)})
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
save_csv("per_task", rows)
print("median flat", np.median([r["unlabelled_flat"] for r in rows]), "min", min(r["unlabelled_flat"] for r in rows))

scale = []
for judge in ["decider-4b", "JEV-9B", "JEV-27B", "JEV-35B"]:
    for q in ["original", GENERATOR]:
        v = [agreement(ratings(R[(judge, "pointwise", q)][t]), t) for t in TASKS]
        scale.append({"axis": "judge", "name": judge, "queries": q, "per_task": float(np.mean(v))})
for w in ["DeepSeek-V4-Flash", "MiniMax-M2.7", "Qwen3.8-27B", "Qwen3.5-4B", "original"]:
    v = [agreement(ratings(R[(JUDGE, "pointwise", w)][t]), t) for t in TASKS]
    scale.append({"axis": "writer", "name": w, "queries": w, "per_task": float(np.mean(v))})
for s in scale:
    print(s)
save_csv("per_task_scaling", scale)
