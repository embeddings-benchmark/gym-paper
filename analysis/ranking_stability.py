"""How much the gym's own ranking changes with the judge and with the kind of queries, without reference to the labels.

Spearman correlation between the default overall ranking (JEV-27B, pointwise, synthetic queries, mean over the 28
tasks) and the overall ranking with every other judge, every other
query writer, and the original queries; and, per task, between the
rankings on synthetic and on original queries."""

import numpy as np
from scipy.stats import spearmanr

from common import GENERATOR, JUDGE, TASKS, ratings, records

R = records()


def overall(key):
    per = {t: ratings(R[key][t]) for t in TASKS}
    return {m: np.mean([per[t][m] for t in TASKS]) for m in per[TASKS[0]]}


def rho(a, b):
    models = sorted(set(a) & set(b))
    return float(spearmanr([a[m] for m in models], [b[m] for m in models])[0])


base = overall((JUDGE, "pointwise", GENERATOR))
for key in sorted(R):
    if key[1] == "pointwise" and key[2] == GENERATOR and all(t in R[key] for t in TASKS):
        print(f"judge {key[0]:24s} overall rho with the default {rho(overall(key), base):.3f}")
for key in sorted(R):
    if key[0] == JUDGE and key[1] == "pointwise" and key[2] != "original" and all(t in R[key] for t in TASKS):
        print(f"query writer {key[2]:18s} overall rho with the default {rho(overall(key), base):.3f}")
orig = (JUDGE, "pointwise", "original")
print(f"original queries: overall rho with the default {rho(overall(orig), base):.3f}")
per_task = {t: rho(ratings(R[orig][t]), ratings(R[(JUDGE, 'pointwise', GENERATOR)][t])) for t in TASKS}
values = sorted(per_task.values())
print(f"per task, synthetic against original queries: mean {np.mean(values):.2f}, median {np.median(values):.2f}, "
      f"min {values[0]:.2f}, max {values[-1]:.2f}")
for t, v in sorted(per_task.items(), key=lambda kv: kv[1]):
    print(f"  {t:32s} {v:.2f}")
