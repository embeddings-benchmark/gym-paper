"""TREC DL: how closely Gym's leaderboard of the 28 models matches the NIST experts' leaderboard, with 95% intervals.

Per query: each model's NIST nDCG@10 (graded labels, linear gain as trec_eval) on the 97 real queries; Gym's
pointwise nDCG@10 over JEV-27B grades (as mteb_gym.rank.rate_pointwise), and Gym's pairwise verdicts (Bradley-Terry
as mteb_gym.rank.rate). Kendall tau and Spearman between the two leaderboards; intervals resample queries (1,000 draws).
On the real queries one resample is shared by NIST and Gym, as both score the same queries; on the generated queries
the two query sets are resampled independently. Reference: NIST's own ranking on the DL19 queries against the DL20
queries. Writes final_results.json."""
import glob, json, sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, "/data/home/niklas/adnan/MTEB-gym")
from mteb_gym.rank import _ratings, ndcg_per_query  # noqa: E402

H = Path(__file__).resolve().parent
C = H / "cache"
B, RNG = 1000, np.random.default_rng(0)

qrels = defaultdict(dict)
for line in open(H / "data" / "qrels.jsonl"):
    r = json.loads(line)
    qrels[r["query_id"]][r["doc_id"]] = r["score"]

folders = sorted(glob.glob(str(C / "predictions" / "corpus" / "*@*")))
models = [Path(f).name.split("@")[0] for f in folders]


def top10(folder, kind):
    (f,) = glob.glob(f"{folder}/local_corpus_*-{kind}-*/corpus_predictions.json")
    run = json.load(open(f))["default"]["test"]
    return {q: [d for d, _ in sorted(s.items(), key=lambda x: -x[1])[:10]] for q, s in run.items()}


own = {m: top10(f, "own") for m, f in zip(models, folders)}
gen = {m: top10(f, "deepseek") for m, f in zip(models, folders)}
real_q = sorted(qrels)
gen_q = sorted(next(iter(gen.values())))


def nist_ndcg(docs, rel):
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return sum(rel.get(d, 0) / np.log2(i + 2) for i, d in enumerate(docs)) / idcg if idcg else 0.0


nist = np.array([[nist_ndcg(own[m][q], qrels[q]) for m in models] for q in real_q])  # queries x models

grades, verdicts = defaultdict(dict), defaultdict(list)
for f in glob.glob(str(C / "grades" / "*" / "*.jsonl")):
    for line in open(f):
        g = json.loads(line)
        grades["own" if "-own-" in g["query_set"] else "gen"][(g["qid"], g["doc_id"])] = g["grade"]
for f in glob.glob(str(C / "verdicts" / "*" / "*.jsonl")):
    for line in open(f):
        v = json.loads(line)
        if v.get("judge") == "autotrust/JEV-27B":
            verdicts["own" if "-own-" in v["query_set"] else "gen"].append(
                SimpleNamespace(qid=v["qid"], model_a=v["model_a"].replace("/", "_"),
                                model_b=v["model_b"].replace("/", "_"), score_a=v["score_a"]))


def pointwise_table(arm, lists, qids):
    by_q = defaultdict(dict)
    for (q, d), g in grades[arm].items():
        by_q[q][d] = g
    return np.array([[ndcg_per_query(lists[m][q], by_q[q], list(by_q[q].values()), 10) for m in models] for q in qids])


point = {"own": pointwise_table("own", own, real_q), "gen": pointwise_table("gen", gen, gen_q)}
vq = {arm: defaultdict(list) for arm in verdicts}
for arm, vs in verdicts.items():
    for v in vs:
        vq[arm][v.qid].append(v)


def pairwise_board(arm, qids):
    return _ratings([v for q in qids for v in vq[arm].get(q, [])], models, warn=False)


def stats(a, b):
    return kendalltau(a, b).statistic, spearmanr(a, b).statistic


def interval(xs):
    return [round(float(np.percentile(xs, 2.5)), 3), round(float(np.percentile(xs, 97.5)), 3)]


out = {}
nist_board = nist.mean(0)
for arm, qids in (("own", real_q), ("gen", gen_q)):
    for judging in ("pointwise", "pairwise"):
        board = point[arm].mean(0) if judging == "pointwise" else pairwise_board(arm, qids)
        tau, rho = stats(nist_board, board)
        taus, rhos = [], []
        for _ in range(B):
            ri = RNG.integers(0, len(real_q), len(real_q))
            gi = ri if arm == "own" else RNG.integers(0, len(qids), len(qids))
            nb = nist[ri].mean(0)
            gb = point[arm][gi].mean(0) if judging == "pointwise" else pairwise_board(arm, [qids[i] for i in gi])
            t, r = stats(nb, gb)
            taus.append(t), rhos.append(r)
        pairs = (1 + tau) / 2
        key = f"{'real' if arm == 'own' else 'generated'} {judging}"
        out[key] = dict(kendall=round(tau, 3), kendall_ci=interval(taus), spearman=round(rho, 3),
                        spearman_ci=interval(rhos), pairs_in_same_order=round(pairs, 3))
        print(f"{key:20} tau {tau:.2f} {interval(taus)}  rho {rho:.2f} {interval(rhos)}  same order {pairs:.0%}")

d19 = [i for i, q in enumerate(real_q) if q.startswith("dl19")]
d20 = [i for i, q in enumerate(real_q) if q.startswith("dl20")]
tau = kendalltau(nist[d19].mean(0), nist[d20].mean(0)).statistic
taus = [kendalltau(nist[RNG.choice(d19, len(d19))].mean(0), nist[RNG.choice(d20, len(d20))].mean(0)).statistic
        for _ in range(B)]
out["NIST DL19 vs NIST DL20"] = dict(kendall=round(tau, 3), kendall_ci=interval(taus),
                                     pairs_in_same_order=round((1 + tau) / 2, 3))
print(f"{'NIST 19 vs 20':20} tau {tau:.2f} {interval(taus)}  same order {(1 + tau) / 2:.0%}")
out["n_models"], out["n_real_queries"], out["n_generated_queries"] = len(models), len(real_q), len(gen_q)
(H / "final_results.json").write_text(json.dumps(out, indent=1))
