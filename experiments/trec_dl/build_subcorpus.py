"""TREC DL 2019+2020 subcorpus: every NIST-judged passage plus BM25's top 1000 per query, over the full
MS MARCO v1 passage corpus (8.8M). Writes corpus.jsonl (id, text), queries.jsonl, qrels.jsonl (graded 0-3)."""
import json, sys, time
from pathlib import Path
from huggingface_hub import hf_hub_download
import bm25s, Stemmer, numpy as np

OUT = Path(__file__).resolve().parent / "data"; OUT.mkdir(exist_ok=True)
SRC = {"dl19": ("whybe-choi/trec-dl-2019", "cbb055c2528c544edf84db8ec6aef1885ec8cfda"),
       "dl20": ("whybe-choi/trec-dl-2020", "83d7d3532f3fa653f132da188bbaa852d959d6f9")}
K = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

queries, qrels = {}, {}
for tag, (repo, rev) in SRC.items():
    for l in open(hf_hub_download(repo, "queries.jsonl", repo_type="dataset", revision=rev)):
        r = json.loads(l); queries[f"{tag}-{r['_id'] if '_id' in r else r['id']}"] = r["text"]
    for l in open(hf_hub_download(repo, "qrels/test.jsonl", repo_type="dataset", revision=rev)):
        r = json.loads(l)
        q = f"{tag}-{r.get('query-id', r.get('query_id'))}"; d = str(r.get("corpus-id", r.get("corpus_id")))
        qrels.setdefault(q, {})[d] = int(r["score"])
queries = {q: t for q, t in queries.items() if q in qrels}   # only the judged queries
log(len(queries), "judged queries;", sum(len(v) for v in qrels.values()), "judgements")

ids, texts = [], []
for l in open(hf_hub_download(*SRC["dl19"][:1], "corpus.jsonl", repo_type="dataset", revision=SRC["dl19"][1])):
    r = json.loads(l); ids.append(str(r.get("_id", r.get("id")))); texts.append(((r.get("title") or "") + " " + r["text"]).strip())
log(len(ids), "passages loaded")

stem = Stemmer.Stemmer("english")
retriever = bm25s.BM25()
retriever.index(bm25s.tokenize(texts, stopwords="en", stemmer=stem, show_progress=False), show_progress=False)
log("indexed")
qids = sorted(queries)
res, _ = retriever.retrieve(bm25s.tokenize([queries[q] for q in qids], stopwords="en", stemmer=stem, show_progress=False), k=K, show_progress=False, n_threads=16)
keep = set()
for q, row in zip(qids, res):
    keep.update(ids[i] for i in row)
judged = {d for v in qrels.values() for d in v}
keep |= judged
log(len(keep), "passages kept;", len(judged), "judged;", len(judged - {ids[i] for row in res for i in row}), "judged outside BM25 top", K)

with open(OUT / "corpus.jsonl", "w") as f:
    for i, t in zip(ids, texts):
        if i in keep: f.write(json.dumps({"id": i, "text": t}) + "\n")
with open(OUT / "queries.jsonl", "w") as f:
    for q in qids: f.write(json.dumps({"id": q, "text": queries[q]}) + "\n")
with open(OUT / "qrels.jsonl", "w") as f:
    for q in qids:
        for d, s in qrels[q].items(): f.write(json.dumps({"query_id": q, "doc_id": d, "score": s}) + "\n")
log("written to", OUT)
