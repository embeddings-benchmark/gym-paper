"""Agreement with Cohere's human annotators on the 205 rebuilt text contests (NanoBEIR + BRIGHT top-5 lists).

A metric "hits" when the side it prefers is the human majority verdict; contests with a tie verdict or where the
metric prefers neither side are left out (as in Cohere's human_study.py). 95% CIs clustered by query, their code."""
import glob, json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/data/home/niklas/adnan/refs/rcp-ndcg/experiments")
from human_study import clustered_rate

R = "/data/home/niklas/adnan/refs/rcp-ndcg/experiments/data/rcp-ndcg-external-validation/"
c = pd.read_parquet(glob.glob(R + "*/human_study/contests.parquet")[0])
j = pd.DataFrame([json.loads(l) for p in (sys.argv[1:] or ["jev27b_contests.jsonl"]) for l in open(p)])
d = c.merge(j, on="contest_id")
d["cluster"] = d.suite + "|" + d.dataset + "|" + d.query_id.astype(str)
side = lambda x, eps=1e-9: np.where(x > eps, "A", np.where(x < -eps, "B", "tie"))
methods = {
    "qrel-nDCG@5 (human labels)": d.ndcg_winner_shown.to_numpy(),
    "RCP-nDCG@5 (Qwen3.5-397B)": d.rcp_winner_shown.to_numpy(),
    "Gym pointwise, JEV-27B": side(d.pointwise_a - d.pointwise_b),
    "Gym pairwise, JEV-27B": side(d.pairwise_score_a - 0.5),
}
v = d.human_verdict.to_numpy()
rows = []
for suite in ("all", "text", "nanomteb", "bright", "vidore"):
    m0 = np.isin(v, ["A", "B"]) & (np.ones(len(d), bool) if suite == "all" else (d.suite != "vidore").to_numpy() if suite == "text" else (d.suite == suite).to_numpy())
    for name, w in methods.items():
        m = m0 & np.isin(w, ["A", "B"])
        k, n, p, lo, hi = clustered_rate(w[m] == v[m], d.cluster.to_numpy()[m])
        rows.append({"suite": suite, "method": name, "hits": k, "decided": n, "rate": round(p, 1), "ci": f"[{lo:.1f}, {hi:.1f}]"})
out = pd.DataFrame(rows)
print(out.to_string(index=False))
print("\ncontests", len(d), "human-decided", int(np.isin(v, ["A", "B"]).sum()),
      "| grades parsed", d.grades_ok.mean(), "| pairwise parsed", d.pairwise_ok.map(all).mean())
# where RCP and qrels disagree (the study's design target): who do Gym's judges side with, and are they right?
flip = np.isin(v, ["A", "B"]) & np.isin(methods["RCP-nDCG@5 (Qwen3.5-397B)"], ["A", "B"]) & np.isin(methods["qrel-nDCG@5 (human labels)"], ["A", "B"]) & (methods["RCP-nDCG@5 (Qwen3.5-397B)"] != methods["qrel-nDCG@5 (human labels)"])
print("\nRCP-vs-qrel disagreements decided by humans:", int(flip.sum()))
for name, w in methods.items():
    print(f"  {name:32s} right on {int((w[flip] == v[flip]).sum())}/{int(flip.sum())}")
out.to_csv("human_agreement.csv", index=False)
