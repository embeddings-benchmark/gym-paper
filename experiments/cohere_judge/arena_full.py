"""MTEB Arena, all retrieval votes, JEV-27B (grades ga/gb and pairwise pa from gym-paper/data/arena).

1. A/B votes, documents differ (the paper's measure): agreement, 95% CI from a bootstrap clustered by query.
2. Ties: are the judge's two grades closer on tie votes than on A/B votes? (AUC of -|ga-gb|.)
3. Both bad: are the judge's grades lower on both-bad votes than on the others? (AUC of -max(ga, gb).)
4. Three-way: A / B / tie read from the grades with a tie band chosen on half the battles, scored on the other half.
Baselines beside the judge: word overlap, document length, two embedding models."""
import json, collections, numpy as np
from scipy.stats import rankdata, mannwhitneyu
A = "/data/home/niklas/adnan/gym-paper/data/arena/"
rng = np.random.default_rng(0)
def auc(s, y):
    y = np.asarray(y, bool); r = rankdata(s); n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def cboot(stat, clusters, n=2000):
    """95% interval of stat(idx) over a bootstrap of query clusters (Poisson weights per cluster, vectorised)."""
    _, inv = np.unique(clusters, return_inverse=True)
    W = rng.poisson(1.0, (n, inv.max() + 1))[:, inv]
    ar = np.arange(len(clusters))
    vals = [stat(np.repeat(ar, w)) for w in W]
    return np.percentile(vals, [2.5, 97.5])
# the query of each battle, to cluster repeated queries
import glob
from huggingface_hub import snapshot_download
f = snapshot_download("mteb/arena-results", repo_type="dataset", allow_patterns=["data/retrieval_battle-*.jsonl"])
Q = {}
for p in glob.glob(f"{f}/data/retrieval_battle-*.jsonl"):
    for l in open(p, errors="replace"):
        if l.strip():
            r = json.loads(l); Q[f"{r.get('0_conv_id')}__{r.get('1_conv_id')}__{r['type']}"] = r["0_prompt"]
base = {b["id"]: b for b in map(json.loads, open(A + "baselines.jsonl"))}
for judge in ("JEV-27B", "AutoTrust-JEV-27B-v1.1", "JEV-35B"):
    B = list({b["id"]: b for b in map(json.loads, open(A + f"{judge}.jsonl"))}.values())
    q = np.array([Q[b["id"]] for b in B]); vote = np.array([b["vote"] for b in B])
    ga, gb, pa = (np.array([b[k] for b in B]) for k in ("ga", "gb", "pa")); same = np.array([b["same"] for b in B])
    print(f"\n=== {judge}: {len(B)} votes {dict(collections.Counter(vote))}, identical documents {same.sum()}")
    m = np.isin(vote, ["A", "B"]) & ~same
    for name, s in (("pointwise", ga - gb), ("pairwise", pa - 0.5)):
        k = m & (s != 0); hit = (s[k] > 0) == (vote[k] == "A")
        lo, hi = cboot(lambda i: hit[i].mean(), q[k])
        print(f"  A/B agreement {name:9s} {hit.mean():.3f} [{lo:.3f}, {hi:.3f}]  n={k.sum()}  (query clusters {len(set(q[k]))})")
    if judge == "JEV-27B":
        for bname in ("overlap", "length", "all-MiniLM-L6-v2", "Qwen3-Embedding-0.6B"):
            s = np.array([base[b["id"]][bname][0] - base[b["id"]][bname][1] if b["id"] in base else 0 for b in B])
            k = m & (s != 0); hit = (s[k] > 0) == (vote[k] == "A")
            lo, hi = cboot(lambda i: hit[i].mean(), q[k])
            print(f"  baseline {bname:22s} {hit.mean():.3f} [{lo:.3f}, {hi:.3f}]  n={k.sum()}")
    # ties: documents differ, vote tie vs A/B
    k = ~same & np.isin(vote, ["A", "B", "tie"]); y = vote[k] == "tie"; s = -np.abs(ga - gb)[k]
    lo, hi = cboot(lambda i: auc(s[i], y[i]), q[k])
    print(f"  ties: AUC of grade closeness {auc(s, y):.3f} [{lo:.3f}, {hi:.3f}]; mean |ga-gb| tie {np.abs(ga-gb)[k][y].mean():.2f} vs A/B {np.abs(ga-gb)[k][~y].mean():.2f}; p={mannwhitneyu(s[y], s[~y]).pvalue:.1e}")
    # both bad: all votes
    y = vote == "both_bad"; s = -np.maximum(ga, gb)
    lo, hi = cboot(lambda i: auc(s[i], y[i]), q)
    print(f"  both bad: AUC of low best grade {auc(s, y):.3f} [{lo:.3f}, {hi:.3f}]; mean best grade both-bad {np.maximum(ga,gb)[y].mean():.2f} vs others {np.maximum(ga,gb)[~y].mean():.2f}; p={mannwhitneyu(s[y], s[~y]).pvalue:.1e}")
    # three-way with a tie band fitted on a random half of query clusters, scored on the other half
    k = ~same & np.isin(vote, ["A", "B", "tie"]); uq = np.array(sorted(set(q[k]))); fit = set(rng.choice(uq, len(uq) // 2, replace=False))
    tr = np.array([x in fit for x in q]) & k; te = ~np.array([x in fit for x in q]) & k
    pred = lambda d, t: np.where(d > t, "A", np.where(d < -t, "B", "tie"))
    d = ga - gb; best = max(np.linspace(0, 2, 81), key=lambda t: (pred(d[tr], t) == vote[tr]).mean())
    acc = (pred(d[te], best) == vote[te]).mean(); majority = max(collections.Counter(vote[te]).values()) / te.sum()
    print(f"  three-way A/B/tie (held-out half): {acc:.3f} with tie band {best:.2f}; majority class {majority:.3f}, chance .333")
