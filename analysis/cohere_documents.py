"""Single documents in the blind study of Schmidt et al.: does a method's score rank the documents that annotators
rate useful above the others?

The unit is a (query, document) pair among the 2,268 documents shown in the 311 analysed contests (attention checks
left out). A document's human grade is the mean over its annotators (an annotator who graded it twice counts once);
it is useful when that mean is at least 2, as in Schmidt et al. AUC: the probability that a method scores a random
useful document above a random other one (ties count half; chance .5), with a 95% interval from 2,000 bootstrap
resamples of queries. Methods: the tasks' relevance labels (qrel), RCP-nDCG's gain (pass_prob, from the release), and
the gym judge's expected grade (JEV-27B, 0-5; JEV-27B-VL on ViDoRe pages; data/cohere/).

Writes tables/cohere_documents.csv and figures/document_grades.pdf: (a) share of documents rated useful by the gym's
grade, with the labels' two values for comparison; (b) the AUCs. Schmidt et al. report .910 for RCP and .651 for
the labels; we get .910 and .656."""

import glob
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from cohere_humans import REPO, REVISION
from common import DATA, interval, save_csv
from plots import GYM, GRAY, INK, RCP, paper_style, save


def load(name):
    return pd.read_parquet(hf_hub_download(REPO, f"human_study/{name}.parquet", repo_type="dataset", revision=REVISION))


def auc(score, label):
    """Mann-Whitney AUC with tie-averaged ranks."""
    from scipy.stats import rankdata
    n1, n0 = label.sum(), (~label).sum()
    return float((rankdata(score)[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


contests, shown, grades = load("contests"), load("contest_documents"), load("grades")
contests = contests[contests.in_analysis].set_index("contest_id")
shown = shown[shown.contest_id.isin(contests.index) & ~shown.is_trap]
grades = grades[grades.counted & grades.contest_id.isin(contests.index)]


def query(cid):
    return f"{contests.suite[cid]}|{contests.dataset[cid]}|{contests.query_id[cid]}"


grades = grades.assign(q=grades.contest_id.map(query))
human = grades.groupby(["q", "doc_id", "annotator"]).grade.mean().groupby(["q", "doc_id"]).mean().rename("human")
shown = shown.assign(q=shown.contest_id.map(query))
docs = shown.groupby(["q", "doc_id"]).agg(qrel=("qrel", "max"), rcp=("pass_prob", "mean"))
gym = {}
for f in glob.glob(str(DATA / "cohere" / "*.jsonl")):
    for line in open(f):
        r = json.loads(line)
        if r["contest_id"] in contests.index:
            for doc, g in (r.get("grades") or {}).items():
                gym.setdefault((query(r["contest_id"]), doc), []).append(g)
docs["gym"] = [np.mean(gym[k]) for k in docs.index]
d = docs.join(human, how="inner").reset_index()
useful = (d.human >= 2).to_numpy()
assert len(d) == 2268, len(d)

METHODS = {"Labels": ("qrel", GRAY), "MTEB Gym": ("gym", GYM), "RCP-nDCG": ("rcp", RCP)}
rng = np.random.default_rng(0)
queries = d.q.unique()
rows_of = {q: np.flatnonzero(d.q.to_numpy() == q) for q in queries}
rows = []
for name, (col, _) in METHODS.items():
    s = d[col].to_numpy()
    if col == "qrel":
        s = (s > 0).astype(float)   # a positive label or none, as Schmidt et al. score the labels
    boot = []
    for _ in range(2000):
        ix = np.concatenate([rows_of[q] for q in rng.choice(queries, len(queries))])
        boot.append(auc(s[ix], useful[ix]))
    rows.append({"Method": name, "AUC": auc(s, useful), "95% CI": interval(*np.percentile(boot, [2.5, 97.5])),
                 "Documents": len(d)})
    print(rows[-1])
from scipy.stats import spearmanr  # noqa: E402
per_query = d.groupby("q")[["human", "qrel", "gym", "rcp"]].mean()
for r in rows:  # Schmidt et al.'s Figure 4a: a query's mean score against its annotators' mean grade
    r["Per-query Spearman"] = float(spearmanr(per_query[METHODS[r["Method"]][0]], per_query.human)[0])
    print(r["Method"], "per query", round(r["Per-query Spearman"], 3))
save_csv("cohere_documents", rows)

paper_style()
fig, (a, b) = plt.subplots(1, 2, figsize=(3.03, 1.85), layout="constrained", gridspec_kw=dict(width_ratios=[1.75, 1]))
# (a): the share annotators rate useful, for documents grouped by the gym's grade and by the labels
edges = [0, 1, 2, 3, 4, 5.01]
share, n = [], []
for lo, hi in zip(edges, edges[1:]):
    m = (d.gym >= lo) & (d.gym < hi)
    share.append(100 * useful[m].mean()), n.append(int(m.sum()))
print("documents per grade bin:", n, [round(v) for v in share])
lab = [100 * useful[d.qrel.to_numpy() <= 0].mean(), 100 * useful[d.qrel.to_numpy() > 0].mean()]
print("useful among unlabelled / labelled:", [round(v, 1) for v in lab], "qrel values:", sorted(set(d.qrel)))
xs = list(range(5)) + [6.2, 7.5]
vals = share + lab
cols = [GYM] * 5 + [GRAY] * 2
a.bar(xs, vals, width=.84, color=cols)
for x, v in zip(xs, vals):
    a.text(x, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color=INK)
# the grade bars are bins, so their ticks sit on the bin edges
a.set_xticks([-.5, .5, 1.5, 2.5, 3.5, 4.5, 6.2, 7.5], ["0", "1", "2", "3", "4", "5", "no", "yes"])
a.text(2, -21, "Gym's grade", ha="center", va="top", fontsize=9, color=GYM, transform=a.transData, clip_on=False)
a.text(6.85, -21, "Labelled", ha="center", va="top", fontsize=9, color=GRAY, transform=a.transData, clip_on=False)
a.set_xlim(-.7, 8.1), a.set_ylim(0, 105)
a.set_yticks([0, 50, 100])
a.set_ylabel("Rated useful (%)")
a.set_title("(a) Useful documents", loc="left")

# (b): each method named above its bar, so the panel needs no tick labels on the left
names = list(METHODS)
vals = [r["AUC"] for r in rows]
for i, (name, v) in enumerate(zip(names, vals)):
    y = -1.15 * i
    b.barh(y, v - .5, left=.5, color=METHODS[name][1], height=.55)
    b.text(.505, y + .33, name.replace("MTEB Gym", "Gym"), fontsize=9, color=INK, va="bottom")
    b.text(v + .012, y, f"{v:.2f}".lstrip("0"), va="center", fontsize=10, fontweight="bold", color=INK)
b.set_xlim(.5, 1.08), b.set_xticks([.5, .75, 1], [".5", ".75", "1"])
b.set_ylim(-2.65, .95), b.set_yticks([])
b.spines["left"].set_visible(False)
b.set_xlabel("(.5 is chance)")
b.set_title("(b) AUC", loc="left")
save(fig, "document_grades")
