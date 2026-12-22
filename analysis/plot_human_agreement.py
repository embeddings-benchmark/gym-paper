"""Figure: agreement with people, in the style of Schmidt et al.'s Figure 7.

(a) The blind study of Schmidt et al.: the share of contests (two rerankers' top-5 lists, three annotators) whose
majority verdict sides with a method's choice, by that method's margin between the two lists (its nDCG@5
difference), with 95% intervals clustered by query and the number of contests per band. A method that tracks people
should agree more often as its margin grows. Labels: the tasks' own relevance labels; RCP-nDCG: Schmidt et al.'s
method (Qwen3.5-397B); Gym: JEV-27B pointwise grades.
(b) TREC DL, every pair of our 28 models, oriented so that NIST's labels favour the first; blue: pairs NIST
separates significantly (paired t-test, Holm).

Drawn at its printed size (full text width), so 8pt here is 8pt in the paper."""

import glob
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from cohere_humans import REPO, REVISION, clustered_rate
from common import DATA
from plots import GYM, GRAY, INK, LIGHT, RCP, paper_style, save

paper_style()
contests = pd.read_parquet(hf_hub_download(REPO, "human_study/contests.parquet", repo_type="dataset", revision=REVISION))
judge = pd.DataFrame([json.loads(line) for f in sorted(glob.glob(str(DATA / "cohere" / "*.jsonl")))
                      for line in open(f)])
d = contests.merge(judge, on="contest_id")
d = d[d.human_verdict.isin(["A", "B"])]
cluster = (d.suite + "|" + d.dataset + "|" + d.query_id.astype(str)).to_numpy()
verdict = d.human_verdict.to_numpy()
METHODS = {  # name: (signed margin, A minus B), color
    "Gym": ((d.pointwise_a - d.pointwise_b).to_numpy(), GYM),
    "RCP-nDCG": (d.d_rcp_shown.to_numpy(), RCP),
    "Labels": (d.d_ndcg_shown.to_numpy(), GRAY),
}
BANDS = [0, .02, .05, .10, .20, np.inf]
LABELS = ["<.02", ".02–.05", ".05–.1", ".1–.2", "≥.2"]

fig, a = plt.subplots(figsize=(3.03, 2.05), layout="constrained")
x = np.arange(len(LABELS))
ends = []  # (last rate, name, color), labelled after all lines are drawn
for k, (name, (margin, color)) in enumerate(METHODS.items()):
    pick = np.where(margin > 0, "A", "B")
    rates, lows, highs, ns = [], [], [], []
    for lo, hi in zip(BANDS, BANDS[1:]):
        m = (np.abs(margin) >= lo) & (np.abs(margin) < hi) & (margin != 0)
        p, low, high = clustered_rate(pick[m] == verdict[m], cluster[m]) if m.sum() > 1 else (np.nan,) * 3
        rates.append(100 * p), lows.append(100 * low), highs.append(100 * high), ns.append(int(m.sum()))
    a.fill_between(x, lows, highs, color=color, alpha=.12, lw=0)
    a.plot(x, rates, color=color, marker="o", ms=3.5, lw=1.3, label=name)
    ends.append((rates[-1], name, color))
    for i, n in enumerate(ns):
        a.text(i, 23 - 8.5 * k, f"{n}", ha="center", va="center", fontsize=9, color=color)
    print(name, [f"{r:.0f}" for r in rates], ns)
a.text(-.38, 23 - 8.5, "n", fontsize=9, color=INK, ha="right", va="center")
placed = []  # end labels, pushed apart so they never overlap
for rate, name, color in sorted(ends, reverse=True):
    y = min([rate] + [p - 10 for p in placed])
    placed.append(y)
    a.text(x[-1] + .16, y, f"{rate:.0f}%", color=color, va="center", fontsize=10, fontweight="bold", zorder=5,
           bbox=dict(fc="white", ec="none", pad=.8) if abs(y - 50) < 6 else None)
a.axhline(50, color=INK, lw=.6, ls=(0, (2, 2)))
a.set_xticks(x, LABELS, fontsize=9)
a.set_xlim(-.65, len(LABELS) - .2), a.set_ylim(0, 102)
a.set_yticks([50, 75, 100])
a.set_xlabel("Margin between the two lists (nDCG@5)")
a.set_ylabel("Annotators agree (%)")
fig.legend(loc="outside upper center", ncol=3, handlelength=1.3, columnspacing=1.2, handletextpad=.4, fontsize=9)
save(fig, "blind_margin")

fig, b = plt.subplots(figsize=(3.03, 2.05), layout="constrained")

pairs = json.loads((DATA / "trec_dl" / "pair_gaps.json").read_text())
for sig in (False, True):
    pts = [p for p in pairs if p["holm"] == sig]
    b.scatter([100 * p["nist_gap"] for p in pts], [100 * p["gym_real_pointwise"] for p in pts],
              s=9 if sig else 6, color=GYM if sig else LIGHT, edgecolor="white" if sig else "none", lw=.3,
              zorder=3 if sig else 2, label="NIST-significant" if sig else "not significant")
b.axhline(0, color=INK, lw=.6)
b.axhspan(-10, 0, color="#f0eeef", lw=0, zorder=0)  # where the gym would pick the other model
right = sum(p["gym_real_pointwise"] > 0 for p in pairs if p["holm"])
total = sum(p["holm"] for p in pairs)
b.text(29.5, 6, f"Gym agrees on\n{'all ' if right == total else ''}{right} of {total}\nsignificant pairs", ha="right",
       va="center", fontsize=10, fontweight="bold", color=GYM, linespacing=1.15)
b.legend(loc="upper left", fontsize=9, handletextpad=.1, borderaxespad=.2, markerscale=1.3)
b.set_xlabel("NIST's gap (nDCG@10 × 100)")
b.set_ylabel("Gym's gap (× 100)")
b.set_xlim(0, None), b.set_ylim(-6, None)
save(fig, "trec_pairs")
