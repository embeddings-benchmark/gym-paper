"""Does a judge built on Qwen favour embedding models built on Qwen?

JEV-27B is fine-tuned from Qwen3.8-27B. We compare the rank of the Qwen-based embedding models (Qwen3-Embedding
0.6B/4B/8B, gte-Qwen2-7B) among the 28 models: (1) overall over the 28 tasks, generated queries, under JEV-27B, under
a judge not built on Qwen (DeepSeek-V4-Flash) and under MTEB's labels; (2) on TREC DL, under the gym (JEV-27B, TREC's
queries) and under NIST's labels. A bias would show as Qwen models ranked higher by JEV-27B than by the other
references. Ranks: 1 is best. Writes tables/qwen_bias.csv."""

import json

import numpy as np

from common import DATA, GENERATOR, JUDGE, TASKS, labels, ratings, records, save_csv

QWEN = ["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-8B",
        "Alibaba-NLP/gte-Qwen2-7B-instruct"]
R = records()


def ranks(score):
    order = sorted(score, key=lambda m: -score[m])
    return {m: i + 1 for i, m in enumerate(order)}


def overall(key):
    per = {t: ratings(R[key][t]) for t in TASKS}
    models = set.intersection(*(set(s) for s in per.values()))
    return ranks({m: np.mean([per[t][m] for t in TASKS]) for m in models})


lab = ranks({m: np.mean([labels(t)[m] for t in TASKS]) for m in overall((JUDGE, "pointwise", GENERATOR))})
jev, ds = overall((JUDGE, "pointwise", GENERATOR)), overall(("DeepSeek-V4-Flash", "pointwise", GENERATOR))

# TREC DL: ranks from pairwise score gaps (each gap is a difference of mean scores, so wins give the exact order)
pairs = json.loads((DATA / "trec_dl" / "pair_gaps.json").read_text())
wins_nist, wins_gym = {}, {}
for p in pairs:
    for key, wins in (("nist_gap", wins_nist), ("gym_real_pointwise", wins_gym)):
        a, b = p["first"], p["second"]
        wins.setdefault(a, 0), wins.setdefault(b, 0)
        wins[a if p[key] > 0 else b] += 1
nist, gym_trec = ranks(wins_nist), ranks(wins_gym)

rows = []
for m in QWEN:
    k = m.replace("/", "_")
    rows.append({"model": m, "labels": lab[m], "JEV-27B": jev[m], "DeepSeek judge": ds[m],
                 "NIST (TREC DL)": nist[k], "gym (TREC DL)": gym_trec[k]})
    print(rows[-1])
save_csv("qwen_bias", rows)
for a, b in (("JEV-27B", "labels"), ("JEV-27B", "DeepSeek judge"), ("gym (TREC DL)", "NIST (TREC DL)")):
    d = [r[b] - r[a] for r in rows]
    print(f"{a} vs {b}: places gained under {a}: {d}, mean {np.mean(d):+.2f}")
# the same comparison for all 24 other models, for scale
other = [m for m in jev if m not in QWEN]
print("mean |rank change| JEV vs labels, other models:", np.mean([abs(lab[m] - jev[m]) for m in other]),
      "mean signed:", np.mean([lab[m] - jev[m] for m in other]))
