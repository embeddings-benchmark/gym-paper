"""All 311 analysed contests of Cohere's human study, from their table of displayed documents (contest_documents:
each document's rank in list A and list B). The attention-check document is left out, as in their scoring.
Text documents as Gym's judges see them ("title text"); ViDoRe pages as image files under pages/."""
import glob, json, os
import pandas as pd, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
R = "fabianschmidt-cohere/rcp-ndcg-external-validation"
H = "/data/home/niklas/adnan/rcp-baseline/human/"
cd = pd.read_parquet(hf_hub_download(R, "human_study/contest_documents.parquet", repo_type="dataset"))
c = pd.read_parquet(hf_hub_download(R, "human_study/contests.parquet", repo_type="dataset"))
c = c[c.in_analysis]
cd = cd[cd.contest_id.isin(c.contest_id) & ~cd.is_trap]
NANO = {"NanoFiQA": "NanoFiQA2018Retrieval"}
def text_corpus(suite, ds, cache={}):
    repo, path = (("fabianschmidt-cohere/rcp-ndcg-nanobeir", f"{NANO.get(ds, ds + 'Retrieval')}/corpus.parquet") if suite == "nanomteb"
                  else ("fabianschmidt-cohere/rcp-ndcg-bright", f"{ds.lower().replace(' ', '_')}/corpus.parquet"))
    if path not in cache:
        d = pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset"))
        cache[path] = {str(i): ((t or "") + " " + (x or "")).strip() for i, t, x in zip(d.id, d.title, d.text)}
    return cache[path]
# ViDoRe pages: save only the shown ones
need = {(r.dataset, "corpus-test-" + str(d)) for r in c[c.suite == "vidore"].itertuples() for d in cd[cd.contest_id == r.contest_id].doc_id}
os.makedirs(H + "pages", exist_ok=True)
for ds in sorted({d for d, _ in need}):
    files = [f for f in __import__("huggingface_hub").list_repo_files("fabianschmidt-cohere/rcp-ndcg-vidore-v3", repo_type="dataset") if f.startswith(f"corpus/{ds}/")]
    want = {i for d, i in need if d == ds}
    for f in files:
        t = pq.read_table(hf_hub_download("fabianschmidt-cohere/rcp-ndcg-vidore-v3", f, repo_type="dataset"), columns=["id", "image"])
        for i, im in zip(t.column("id").to_pylist(), t.column("image").to_pylist()):
            if str(i) in want:
                ext = os.path.splitext(im.get("path") or "x.png")[1] or ".png"
                open(H + f"pages/{ds}__{i}{ext}", "wb").write(im["bytes"])
    print(ds, "pages", len(want), flush=True)
pages = {os.path.basename(p).rsplit(".", 1)[0]: p for p in glob.glob(H + "pages/*")}
n = 0
with open(H + "items_all.jsonl", "w") as f:
    for r in c.itertuples():
        x = cd[cd.contest_id == r.contest_id]
        side = lambda col: [str(d) for d in x.dropna(subset=[col]).sort_values(col).doc_id]
        a, b = side("rank_a"), side("rank_b")
        if r.suite == "vidore":
            doc = lambda d: {"image": pages[f"{r.dataset}__corpus-test-{d}"]}
        else:
            docs = text_corpus(r.suite, r.dataset); doc = lambda d: docs[d]
        f.write(json.dumps({"contest_id": r.contest_id, "suite": r.suite, "dataset": r.dataset, "query_id": str(r.query_id),
                            "query": r.query, "instruction": r.instruction or None,
                            "a": [[d, doc(d)] for d in a], "b": [[d, doc(d)] for d in b]}) + "\n"); n += 1
print(n, "contests")
# the 205 rebuilt earlier must be the same lists
old = {json.loads(l)["contest_id"]: json.loads(l) for l in open(H + "items.jsonl")}
new = {json.loads(l)["contest_id"]: json.loads(l) for l in open(H + "items_all.jsonl")}
same = sum(old[k]["a"] == new[k]["a"] and old[k]["b"] == new[k]["b"] for k in old)
print("earlier rebuild identical on", same, "of", len(old))
