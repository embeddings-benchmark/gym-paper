"""Judge the ViDoRe contests (page images) with JEV-27B-VL through its /v1/decide route, with Gym's prompts.

The state is Gym's state with each document's text replaced by its page image:
  pointwise: "Retrieval task: ...\nQuery: q\nDocument: " <page>                      question: TASK_GRADE_QUESTION
  pairwise:  "...Query: q\n\nSystem A results:\n  1. " <page> "\n  2. " <page> ...   question: PAIR_QUESTION
Pairwise in both orders, score_a = mean of P(A) + P(tie)/2, as Gym's PairwiseJudge. Same output as judge_contests.py.

    python judge_contests_vl.py items.jsonl out.jsonl http://127.0.0.1:PORT
"""
import base64, json, math, mimetypes, sys, time
from concurrent.futures import ThreadPoolExecutor
import requests
from mteb_gym.judge import GRADE_QUESTION, PAIR_QUESTION, TASK_GRADE_QUESTION, _PAIR_OPTIONS

items_path, out_path, url = sys.argv[1:4]
items = [json.loads(l) for l in open(items_path)]
items = [it for it in items if isinstance(it["a"][0][1], dict)]
def image(path):
    return {"image": f"data:{mimetypes.guess_type(path)[0] or 'image/png'};base64," + base64.b64encode(open(path, "rb").read()).decode()}
def decide(kind, state, question, options=None):
    body = {"kind": kind, "state": state, "question": question, **({"options": options} if options else {})}
    for attempt in range(6):
        try:
            r = requests.post(url + "/v1/decide", json=body, timeout=900); r.raise_for_status(); r = r.json()
            return dict(zip(r["options"], r["probabilities"]))
        except Exception as e:
            err = e; time.sleep(5 * (attempt + 1))
    raise RuntimeError(err)
def task(it):
    return f"Retrieval task: {it['instruction']}\n" if it["instruction"] else ""
def lists(it, first, second):
    s = [task(it) + f"Query: {it['query']}\n\nSystem A results:\n"]
    for i, (_, d) in enumerate(first):
        s += [f"  {i + 1}. ", image(d["image"]), "\n"]
    s += ["\nSystem B results:\n"]
    for i, (_, d) in enumerate(second):
        s += [f"  {i + 1}. ", image(d["image"]), "\n" if i + 1 < len(second) else ""]
    return s
def ndcg5(ids, g, pool):
    ideal = sorted((g[d] for d in pool), reverse=True)[:5]; idcg = sum(x / math.log2(i + 2) for i, x in enumerate(ideal))
    return sum(g[d] / math.log2(i + 2) for i, d in enumerate(ids[:5])) / idcg if idcg > 0 else 0.0
def one(it):
    q = TASK_GRADE_QUESTION if it["instruction"] else GRADE_QUESTION
    docs = dict(it["a"] + it["b"])
    g = {}
    for d, doc in docs.items():
        p = decide("score", [task(it) + f"Query: {it['query']}\nDocument: ", image(doc["image"])], q)
        g[d] = sum(int(k) * v for k, v in p.items())
    ab = decide("choice", lists(it, it["a"], it["b"]), PAIR_QUESTION, _PAIR_OPTIONS)
    ba = decide("choice", lists(it, it["b"], it["a"]), PAIR_QUESTION, _PAIR_OPTIONS)
    score_a = ((ab["System A"] + ab["Tie"] / 2) + (ba["System B"] + ba["Tie"] / 2)) / 2
    ia, ib = [d for d, _ in it["a"]], [d for d, _ in it["b"]]
    return {"contest_id": it["contest_id"], "grades": g, "grades_ok": True, "pointwise_a": ndcg5(ia, g, docs),
            "pointwise_b": ndcg5(ib, g, docs), "pairwise_score_a": score_a, "pairwise_ok": [True, True], "pairwise_probs": [ab, ba]}
with open(out_path, "w") as f, ThreadPoolExecutor(8) as pool:
    for n, r in enumerate(pool.map(one, items), 1):
        f.write(json.dumps(r) + "\n"); f.flush()
        if n % 10 == 0: print(n, "contests judged", flush=True)
print("done", len(items))
