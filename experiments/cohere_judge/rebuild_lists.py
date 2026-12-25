"""Rebuild the two top-5 lists shown in each text contest of Cohere's human study, from the released reranker runs,
and check them against the documents the annotators graded."""
import glob, sys
import pandas as pd
R = "/data/home/niklas/adnan/refs/rcp-ndcg/experiments/data/"
c = pd.read_parquet(glob.glob(R + "rcp-ndcg-external-validation/*/human_study/contests.parquet")[0])
c = c[c.in_analysis & c.suite.isin(["nanomteb", "bright"])]
g = pd.read_parquet(glob.glob(R + "rcp-ndcg-external-validation/*/human_study/grades.parquet")[0])
NAME = {"CTXL-RR-2B": "ctxl-rerank-v2-instruct-multilingual-2b", "CTXL-RR-6B": "ctxl-rerank-v2-instruct-multilingual-6b",
        "Jina-RR-v3": "jina-reranker-v3", "Qwen3-RR-4B": "Qwen3-Reranker-4B", "Qwen3-RR-8B": "Qwen3-Reranker-8B",
        "RR4-Pro": "rerank-v4.0-pro", "Voyage2.5": "rerank-2.5", "zerank-1": "zerank-1", "zerank-1-sm": "zerank-1-small",
        "zerank-2": "zerank-2"}
def run_file(suite, ds):
    if suite == "nanomteb":
        f = glob.glob(R + f"rcp-ndcg-nanobeir/*/provenance/runs/{ds}*Retrieval.parquet")
    else:
        f = glob.glob(R + f"rcp-ndcg-bright/*/provenance/runs/{ds.lower().replace(' ', '_')}.parquet")
    assert len(f) == 1, (suite, ds, f); return f[0]
runs = {}
ok = bad = 0
rows = []
for _, r in c.iterrows():
    f = run_file(r.suite, r.dataset)
    if f not in runs:
        runs[f] = pd.read_parquet(f).astype({"query-id": str, "corpus-id": str})
    d = runs[f]
    def top(sys_):
        x = d[(d.model == NAME[sys_]) & (d["query-id"] == str(r.query_id))].sort_values("rank_by_score")
        return [i for i in x["corpus-id"].tolist() if i != str(r.query_id)][:5]
    a, b = top(r.system_a), top(r.system_b)
    graded = set(g[(g.contest_id == r.contest_id) & ~g.is_trap_doc].doc_id)
    shown = set(a) | set(b)
    if shown == graded: ok += 1
    else:
        bad += 1
        if bad <= 5: print("mismatch", r.contest_id, len(shown), len(graded), len(shown & graded))
    rows.append({"contest_id": r.contest_id, "list_a": a, "list_b": b, "match": shown == graded})
print("match", ok, "mismatch", bad)
pd.DataFrame(rows).to_parquet("/data/home/niklas/adnan/rcp-baseline/human/lists.parquet")
