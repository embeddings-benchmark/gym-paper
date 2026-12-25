"""TREC DL: on the model pairs whose NIST nDCG@10 differs significantly (paired t-test over the 97 queries,
p < .05; also with Holm correction), how often does Gym order the pair as NIST does? Cohere's RCP paper reports
this test for RCP-nDCG. Reuses the tables of final_results.py (imported without its bootstrap)."""
import itertools, json, sys
import numpy as np
from scipy.stats import ttest_rel
src = open(__file__.replace("significant_pairs.py", "final_results.py")).read().split("out = {}")[0]
exec(src)  # nist, point, models, real_q, gen_q, pairwise_board

boards = {"real pointwise": point["own"].mean(0), "real pairwise": pairwise_board("own", real_q),
          "generated pointwise": point["gen"].mean(0), "generated pairwise": pairwise_board("gen", gen_q)}
pairs = list(itertools.combinations(range(len(models)), 2))
p = np.array([ttest_rel(nist[:, i], nist[:, j]).pvalue for i, j in pairs])
order = np.argsort(p); m = len(p); holm = np.zeros(m, bool)
for r, k in enumerate(order):  # Holm step-down
    if p[k] <= .05 / (m - r): holm[k] = True
    else: break
sig = {"p<.05": p < .05, "Holm": holm}
out = {}
for name, b in boards.items():
    for s, mask in sig.items():
        idx = [k for k in range(m) if mask[k]]
        agree = [np.sign(nist.mean(0)[pairs[k][0]] - nist.mean(0)[pairs[k][1]]) == np.sign(b[pairs[k][0]] - b[pairs[k][1]]) for k in idx]
        wrong = [f"{models[pairs[k][0]]} vs {models[pairs[k][1]]}" for k, a in zip(idx, agree) if not a]
        out[f"{name} {s}"] = dict(pairs=len(idx), same_order=int(sum(agree)), reversed=wrong)
        print(f"{name:20} {s:6} {sum(agree)}/{len(idx)}", wrong[:4])
(H / "significant_pairs.json").write_text(json.dumps(out, indent=1))

# every pair, oriented so NIST's winner comes first: NIST's and the gym's score gaps, and NIST's significance
nb = nist.mean(0)
rows = []
for k, (i, j) in enumerate(pairs):
    a, b = (i, j) if nb[i] >= nb[j] else (j, i)
    rows.append(dict(first=models[a], second=models[b], nist_gap=float(nb[a] - nb[b]), p=float(p[k]),
                     holm=bool(holm[k]), **{f"gym_{n.replace(' ', '_')}": float(bd[a] - bd[b]) for n, bd in boards.items()}))
(H / "pair_gaps.json").write_text(json.dumps(rows, indent=1))
print("wrote pair_gaps.json", len(rows))
