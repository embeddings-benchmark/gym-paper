"""Judge Cohere's human-study contests with Gym's own judges and a served JEV-27B decision model.

Pointwise: PointwiseJudge grades every shown document (expected grade 0-5); each side's score is nDCG@5 over its list
with the ideal from both lists' grades (Cohere's "shared ideal"). Pairwise: PairwiseJudge.judge_pair, both orders
averaged, score_a = mean of P(A) + P(tie)/2.

    python judge_contests.py items.jsonl out.jsonl http://127.0.0.1:PORT/v1
"""
import json, math, sys
from concurrent.futures import ThreadPoolExecutor

from mteb_gym.judge import PairwiseJudge, PointwiseJudge
from mteb_gym.models.jev_wrapper import JevServer
from mteb_gym.retrieval import Ranked

items_path, out_path, url = sys.argv[1:4]
client = JevServer("autotrust/JEV-27B", None, url)
items = [json.loads(l) for l in open(items_path)]

def ndcg5(ids, grades, pool):
    ideal = sorted((grades[d] for d in pool), reverse=True)[:5]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return sum(grades[d] / math.log2(i + 2) for i, d in enumerate(ids[:5])) / idcg if idcg > 0 else 0.0

def one(it):
    point = PointwiseJudge(client, it["instruction"])
    pair = PairwiseJudge(client, it["instruction"])
    docs = dict(it["a"] + it["b"])
    grades = {d: point.grade(it["query_id"], it["query"], d, t) for d, t in docs.items()}
    g = {d: x.grade for d, x in grades.items()}
    ra = Ranked(it["query_id"], it["query"], [d for d, _ in it["a"]], [t for _, t in it["a"]])
    rb = Ranked(it["query_id"], it["query"], [d for d, _ in it["b"]], [t for _, t in it["b"]])
    v = pair.judge_pair(ra, rb, "A", "B")
    return {"contest_id": it["contest_id"], "grades": g, "grades_ok": all(x.parsed_ok for x in grades.values()),
            "pointwise_a": ndcg5(ra.doc_ids, g, docs), "pointwise_b": ndcg5(rb.doc_ids, g, docs),
            "pairwise_score_a": v.score_a, "pairwise_ok": v.parsed_ok, "pairwise_probs": v.probabilities}

with open(out_path, "w") as f, ThreadPoolExecutor(32) as pool:
    for n, r in enumerate(pool.map(one, items), 1):
        f.write(json.dumps(r) + "\n"); f.flush()
        if n % 25 == 0: print(n, "contests judged", flush=True)
print("done", len(items))
