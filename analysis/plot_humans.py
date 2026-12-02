"""Figure: the ranking people give in MTEB Arena against the gym's and against MTEB's labels, on the 8 models in both.

The human ranking: Bradley-Terry strengths fitted to all of the Arena's retrieval votes (15 models; a tie or "both bad"
counts as half a win for each side), as Chatbot Arena ranks models. The gym: mean score over the 28 tasks with
generated queries (JEV-27B). MTEB's labels: mean nDCG@10 over the same 28 tasks. rho: Spearman correlation."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr

from common import GENERATOR, JUDGE, TASKS, arena_battles, labels, ratings, records
from plots import paper_style, BLUE, GRAY, INK, save

IN_BOTH = {"intfloat/e5-mistral-7b-instruct": "e5-mistral-7b", "Alibaba-NLP/gte-Qwen2-7B-instruct": "gte-Qwen2-7B",
           "intfloat/multilingual-e5-large-instruct": "multilingual-e5-large",
           "nomic-ai/nomic-embed-text-v1.5": "nomic-embed-v1.5", "BAAI/bge-large-en-v1.5": "bge-large-v1.5",
           "mixedbread-ai/mxbai-embed-large-v1": "mxbai-embed-large", "BM25": "BM25",
           "sentence-transformers/all-MiniLM-L6-v2": "all-MiniLM-L6-v2"}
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
# labels' on the right; a line joins each model's two ranks
paper_style()
fig, ax = plt.subplots(figsize=(3.0, 2.1))
gym_rank = rankdata([-s for s in gym])
lab_rank = rankdata([-s for s in lab])
for m, h, g, l in zip(arena_models, by_human, gym_rank, lab_rank):
    ax.plot([0, 1], [g, h], color=BLUE, lw=.9, marker="o", ms=2.5)
    ax.plot([1, 2], [h, l], color=GRAY, lw=.9, marker="o", ms=2.5)
    ax.text(1, h - .28, IN_BOTH[m], ha="center", va="bottom", fontsize=5.8, color=INK,
            bbox=dict(boxstyle="square,pad=.05", fc="white", ec="none"))
for x, name, scores, color in ((0, "MTEB Gym", gym, BLUE), (1, "People\n(Arena votes)", None, INK),
                               (2, "MTEB's labels", lab, GRAY)):
    ax.text(x, .1, name, ha="center", va="bottom", fontsize=7, fontweight="bold", color=color)
    if scores is not None:
        rho = spearmanr(scores, [human[m] for m in arena_models])[0]
        ax.text(x, 9.05, f"$\\rho$ = {rho:.2f}", ha="center", va="top", fontsize=7, color=color)
ax.set_ylim(9.4, -.4), ax.set_xlim(-.25, 2.25)
ax.set_yticks(range(1, 9)), ax.set_xticks([])
ax.spines[["bottom"]].set_visible(False)
ax.set_ylabel("Rank")
save(fig, "humans")
