"""Figure: the ranking people give in MTEB Arena against the gym's and against MTEB's labels, on the 8 models in both.

The human ranking: Bradley-Terry strengths fitted to all of the Arena's retrieval votes (15 models; a tie or "both bad"
counts as half a win for each side), as Chatbot Arena ranks models. The gym: mean score over the 28 tasks with
generated queries (JEV-27B). MTEB's labels: mean nDCG@10 over the same 28 tasks. rho: Spearman correlation."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr

from common import GENERATOR, JUDGE, TASKS, arena_battles, labels, ratings, records
from plots import paper_style, GYM, GRAY, INK, save

IN_BOTH = {"intfloat/e5-mistral-7b-instruct": "e5-mistral-7b", "Alibaba-NLP/gte-Qwen2-7B-instruct": "gte-Qwen2-7B",
           "intfloat/multilingual-e5-large-instruct": "mE5-large",
           "nomic-ai/nomic-embed-text-v1.5": "nomic-v1.5", "BAAI/bge-large-en-v1.5": "bge-large",
           "mixedbread-ai/mxbai-embed-large-v1": "mxbai-large", "BM25": "BM25",
           "sentence-transformers/all-MiniLM-L6-v2": "MiniLM-L6"}
OURS = {"BM25": "mteb/baseline-bm25s"}  # the Arena's name -> ours, where they differ


def human_strengths():
    battles = list({b["id"]: b for b in arena_battles()}.values())
    models = sorted({b["ma"] for b in battles} | {b["mb"] for b in battles})
    ix = {m: i for i, m in enumerate(models)}
    wins = np.zeros((len(models), len(models)))
    for b in battles:
        a, c = ix[b["ma"]], ix[b["mb"]]
        if b["vote"] == "A":
            wins[a, c] += 1
        elif b["vote"] == "B":
            wins[c, a] += 1
        else:
            wins[a, c] += 0.5
            wins[c, a] += 0.5
    games, p = wins + wins.T, np.ones(len(models))
    for _ in range(2000):  # Bradley-Terry by minorization-maximization
        p = wins.sum(1) / (games / (p[:, None] + p[None, :])).sum(1)
        p /= p.sum()
    return {m: np.log(p[ix[m]]) for m in models}


human = human_strengths()
R = records()
arena_models = list(IN_BOTH)
ours = [OURS.get(m, m) for m in arena_models]
gym = [np.mean([ratings(R[(JUDGE, "pointwise", GENERATOR)][t])[m] for t in TASKS]) for m in ours]
lab = [np.mean([labels(t)[m] for t in TASKS]) for m in ours]
by_human = rankdata([-human[m] for m in arena_models])

# a slope chart as in Schmidt et al.'s Figure 5: the people's ranking in the middle, the gym's on the left and the
# labels' on the right, with each model named at both outer ends; a line joins a model's places
paper_style()
fig, ax = plt.subplots(figsize=(3.03, 2.25), layout="constrained")
gym_rank = rankdata([-s for s in gym])
lab_rank = rankdata([-s for s in lab])
for m, h, g, l in zip(arena_models, by_human, gym_rank, lab_rank):
    ax.plot([0, 1], [g, h], color=GYM, lw=1.4, marker="o", ms=3.2, solid_capstyle="round")
    ax.plot([1, 2], [h, l], color=GRAY, lw=1.4, marker="o", ms=3.2, solid_capstyle="round")
    ax.plot([1], [h], "o", color=INK, ms=3.4, zorder=3)
    ax.text(-.09, g, f"{IN_BOTH[m]}  {int(g)}", ha="right", va="center", fontsize=9, color=INK)
    ax.text(2.09, l, f"{int(l)}  {IN_BOTH[m]}", ha="left", va="center", fontsize=9, color=INK)
for x, name, scores, color in ((0, "Gym", gym, GYM), (1, "Arena", None, INK), (2, "Labels", lab, GRAY)):
    ax.text(x, -.05, name, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=color)
    if scores is not None:  # each ranking's agreement with the people, written under the gap it spans
        rho = spearmanr(scores, [human[m] for m in arena_models])[0]
        ax.text(.22 if x == 0 else 1.78, 9.0, f"ρ = {rho:.2f}".replace("0.", "."), ha="center", va="top", fontsize=12,
                fontweight="bold", color=color)
ax.set_ylim(9.9, -.5), ax.set_xlim(-1.3, 3.3)
ax.axis("off")
save(fig, "humans")
