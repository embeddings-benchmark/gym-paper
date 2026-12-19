"""TREC Deep Learning: how closely Gym's leaderboard of 28 models matches the leaderboard from NIST's expert labels.

The 97 judged queries of TREC DL 2019 and 2020 (passage task), searched over a sub-corpus of MS MARCO passages
that holds every NIST-judged passage. NIST: each model's nDCG@10 over the NIST labels. Gym: JEV-27B pointwise grades
or pairwise verdicts, on the same real queries or on 100 queries DeepSeek-V4-Flash wrote from the sub-corpus.
Reference: NIST's leaderboard on the DL19 queries against its leaderboard on the DL20 queries, i.e. how much two
expert-labelled query sets agree with each other. Significant: of the model pairs whose NIST scores differ
significantly (paired t-test, Holm), how many the gym orders as NIST does.

data/trec_dl/agreement.json is made by rcp-baseline/trecdl/final_results.py; data/trec_dl/models.json lists the models."""

import json

from common import DATA, write

r = json.loads((DATA / "trec_dl" / "agreement.json").read_text())
sig = json.loads((DATA / "trec_dl" / "significant_pairs.json").read_text())  # from rcp-baseline/trecdl/significant_pairs.py
assert r["n_models"] == len(json.loads((DATA / "trec_dl" / "models.json").read_text()))
ROWS = (("original", "pointwise", "real pointwise"), ("original", "pairwise", "real pairwise"),
        ("synthetic", "pointwise", "generated pointwise"), ("synthetic", "pairwise", "generated pairwise"))
rows = [{"Gym": f"{q}, {j}", "Same order": r[k]["pairs_in_same_order"], "$\\tau$": r[k]["kendall"],
         "Significant": f"{sig[k + ' Holm']['same_order']}/{sig[k + ' Holm']['pairs']}"} for q, j, k in ROWS]
ref = r["NIST DL19 vs NIST DL20"]
rows.append({"Gym": "NIST 2019 vs 2020", "Same order": ref["pairs_in_same_order"],
             "$\\tau$": ref["kendall"], "Significant": ""})
write("trec_dl", rows,
      f"Agreement between the gym's ranking of {r['n_models']} models and the ranking from NIST's expert labels on "
      f"TREC DL 2019--2020 ({r['n_real_queries']} queries). Same order is the share of the "
      f"{r['n_models'] * (r['n_models'] - 1) // 2} model pairs that both rankings order the same way. The last row "
      "Significant counts the pairs ordered as NIST does among those whose NIST scores differ significantly (paired "
      "t-test over queries, Holm-corrected, $p < .05$). The last row compares NIST's ranking on the 2019 queries with its ranking on the 2020 queries.", rules=(4,))
