"""Cohere's human study: how often each metric prefers the top-5 list that people preferred.

Cohere's RCP-nDCG paper released a blind study (fabianschmidt-cohere/rcp-ndcg-external-validation): two rerankers'
top-5 lists for one query, shown side by side to three annotators, who pick the better list. Each metric picks the
list with the higher nDCG@5 over the shown documents: the task's own labels, RCP-nDCG (Qwen3.5-397B, from the
release), and Gym's judge JEV-27B (pointwise grades or pairwise verdicts; JEV-27B-VL on the ViDoRe page images).
The judge outputs are in data/cohere/ (six ArguAna contests judged in a second run), made by the scripts in
rcp-baseline/human.

Counted: contests with a majority verdict for one list, where the metric prefers one list. 95% intervals clustered
by query, as in Cohere's own analysis (experiments/human_study.py)."""

import json
import math

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from common import DATA, interval, save_csv, write

REPO, REVISION = "fabianschmidt-cohere/rcp-ndcg-external-validation", "8c8dda6ece90906d490c31b03ce9a8bb56cbd871"


def clustered_rate(hits, clusters):
    """Share of hits with a normal 95% interval clustered by query (Cohere's clustered_rate)."""
    hits = np.asarray(hits, float)
    p, n = hits.mean(), len(hits)
    resid = pd.Series(hits - p).groupby(np.asarray(clusters)).sum().to_numpy()
    g = len(resid)
    half = 1.96 * math.sqrt(g / (g - 1) * float((resid**2).sum()) / n**2)
    return p, max(0.0, p - half), min(1.0, p + half)


contests = pd.read_parquet(hf_hub_download(REPO, "human_study/contests.parquet", repo_type="dataset", revision=REVISION))
judge = pd.DataFrame([json.loads(line) for name in ("jev27b_contests.jsonl", "jev27b_arguana6.jsonl", "jev27bvl_vidore.jsonl")
                      for line in open(DATA / "cohere" / name)])
d = contests.merge(judge, on="contest_id")
d["cluster"] = d.suite + "|" + d.dataset + "|" + d.query_id.astype(str)


def side(x, eps=1e-9):
    return np.where(x > eps, "A", np.where(x < -eps, "B", "tie"))


METHODS = {
    "Labels": d.ndcg_winner_shown.to_numpy(),
    "RCP-nDCG": d.rcp_winner_shown.to_numpy(),
    "Gym pointwise": side(d.pointwise_a - d.pointwise_b),
    "Gym pairwise": side(d.pairwise_score_a - 0.5),
}
SUITES = {"All": d.suite.notna(), "NanoBEIR": d.suite == "nanomteb", "BRIGHT": d.suite == "bright",
          "ViDoRe": d.suite == "vidore"}
verdict = d.human_verdict.to_numpy()
decided = np.isin(verdict, ["A", "B"])

rows = []
for name, picks in METHODS.items():
    row = {"Metric": name}
    for suite, inside in SUITES.items():
        m = decided & inside.to_numpy() & np.isin(picks, ["A", "B"])
        p, low, high = clustered_rate(picks[m] == verdict[m], d.cluster.to_numpy()[m])
        row[suite] = p
        if suite == "All":
            row["95% CI"], row["Contests"] = interval(low, high), str(int(m.sum()))
    rows.append(row)
    print(row)

# where the labels and RCP-nDCG pick different lists: who sides with the people
flip = decided & np.isin(METHODS["Labels"], ["A", "B"]) & np.isin(METHODS["RCP-nDCG"], ["A", "B"]) \
    & (METHODS["Labels"] != METHODS["RCP-nDCG"])
print(f"labels and RCP-nDCG disagree on {int(flip.sum())} decided contests; right on:",
      {n: int((w[flip] == verdict[flip]).sum()) for n, w in METHODS.items()})

save_csv("cohere_humans_by_suite", rows)
# Cohere's own headline test: of the contests where exactly one of two methods picks the annotators' list, how many
# go to each (a tie counts as not picking it)
heads = []
for a, b in (("Gym pointwise", "Labels"), ("Gym pairwise", "Labels"), ("RCP-nDCG", "Labels"), ("Gym pointwise", "RCP-nDCG")):
    ra, rb = decided & (METHODS[a] == verdict), decided & (METHODS[b] == verdict)
    one = ra != rb
    p, low, high = clustered_rate(ra[one], d.cluster.to_numpy()[one])
    print(f"exactly one of {a} / {b} right: {int(one.sum())} contests, {a} in {p:.1%} [{low:.1%}, {high:.1%}]")
    heads.append({"A": a, "B": b, "Contests": int(one.sum()), "A wins": p, "low": low, "high": high})
save_csv("cohere_head_to_head", heads)

write("cohere_humans", [{"Method": r["Metric"], "Contests": r["Contests"], "Agreement": r["All"], "95% CI": r["95% CI"]}
                        for r in rows],
      "How often the annotators' majority sides with each method's choice of top-5 list in the blind study of "
      "\\citet{schmidt2026rcp}, on NanoBEIR, BRIGHT and ViDoRe queries. Labels are the tasks' own relevance labels. "
      "The 95\\% interval is clustered by query. Most contests were drawn where RCP-nDCG and the labels disagree, "
      "which lowers the labels' agreement (84\\% on the other contests). In the 169 contests where only one of the labels and the gym (pointwise) "
      "matches the majority, it is the gym in 76\\% (95\\% CI 69--82\\%).",
      rules=(2,))
