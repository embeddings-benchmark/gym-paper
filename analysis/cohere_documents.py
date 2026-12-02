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
from plots import BLUE, GRAY, INK, ORANGE, paper_style, save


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

METHODS = {"Labels": ("qrel", GRAY), "MTEB Gym": ("gym", BLUE), "RCP-nDCG": ("rcp", ORANGE)}
rng = np.random.default_rng(0)
queries = d.q.unique()
rows_of = {q: np.flatnonzero(d.q.to_numpy() == q) for q in queries}
rows = []
for name, (col, _) in METHODS.items():
    s = d[col].to_numpy()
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
fig, (a, b) = plt.subplots(1, 2, figsize=(3.0, 1.75), layout="constrained", gridspec_kw=dict(width_ratios=[1.2, 1]))
edges = [0, 1, 2, 3, 4, 5.01]
mid, share, n = [], [], []
for lo, hi in zip(edges, edges[1:]):
    m = (d.gym >= lo) & (d.gym < hi)
    mid.append(d.gym[m].mean()), share.append(100 * useful[m].mean()), n.append(int(m.sum()))
a.plot(mid, share, color=BLUE, marker="o", ms=4, lw=1.5, zorder=3)
print("documents per grade bin:", n, [round(s) for s in share])
a.text(mid[0], share[0] + 7, f"{share[0]:.0f}%", fontsize=8, color=BLUE, ha="center", va="bottom")
a.text(mid[-1] - .2, share[-1] + 1, f"Gym {share[-1]:.0f}%", fontsize=8.5, color=BLUE, ha="right", va="bottom")
for v in (0, 1):  # the labels separate only two groups: dashed lines, named on the left where the curve is low
    y = 100 * useful[d.qrel.to_numpy() == v].mean()
    a.axhline(y, color=GRAY, lw=.9, ls=(0, (3, 2)), zorder=1)
    a.text(-.15, y + 2, f"{'labelled' if v else 'others'} {y:.0f}%", fontsize=7.5, color=GRAY, ha="left",
           va="bottom")
a.set_xlim(-.25, 5.25), a.set_ylim(0, 105)
a.set_xticks(range(6))
a.set_yticks([0, 50, 100])
a.set_xlabel("Gym's grade (0–5)")
a.set_ylabel("Rated useful (%)")
a.set_title("(a) Useful by grade", loc="left")

# (b): each method named above its bar, so the panel needs no tick labels on the left
names = list(METHODS)
vals = [r["AUC"] for r in rows]
for i, (name, v) in enumerate(zip(names, vals)):
    y = -1.15 * i
    b.barh(y, v - .5, left=.5, color=METHODS[name][1], height=.55)
    b.text(.505, y + .33, name, fontsize=8.5, color=INK, va="bottom")
    b.text(v + .012, y, f"{v:.2f}".lstrip("0"), va="center", fontsize=8.5, color=INK)
b.set_xlim(.5, 1.06), b.set_xticks([.5, .75, 1], [".5", ".75", "1"])
b.set_ylim(-2.65, .95), b.set_yticks([])
b.spines["left"].set_visible(False)
b.set_xlabel("AUC (useful vs. not)")
b.set_title("(b) Ranking them", loc="left")
save(fig, "document_grades")
