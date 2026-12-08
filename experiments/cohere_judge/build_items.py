"""One row per text contest of Cohere's human study whose shown lists we rebuild exactly: the query, the task
sentence, and both top-5 lists with their documents as Gym's judges see them ("title text")."""
import glob, json
import pandas as pd
from huggingface_hub import hf_hub_download

R = "/data/home/niklas/adnan/refs/rcp-ndcg/experiments/data/"
c = pd.read_parquet(glob.glob(R + "rcp-ndcg-external-validation/*/human_study/contests.parquet")[0]).set_index("contest_id")
lists = pd.read_parquet("/data/home/niklas/adnan/rcp-baseline/human/lists.parquet")
lists = lists[lists.match]
NANO = {"NanoFiQA": "NanoFiQA2018Retrieval"}
corpora = {}
def corpus(suite, ds):
    if suite == "nanomteb":
        repo, path = "fabianschmidt-cohere/rcp-ndcg-nanobeir", f"{NANO.get(ds, ds + 'Retrieval')}/corpus.parquet"
    else:
        repo, path = "fabianschmidt-cohere/rcp-ndcg-bright", f"{ds.lower().replace(' ', '_')}/corpus.parquet"
    if (repo, path) not in corpora:
        d = pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset"))
        corpora[(repo, path)] = {str(i): ((t or "") + " " + (x or "")).strip() for i, t, x in zip(d.id, d.title, d.text)}
    return corpora[(repo, path)]
with open("/data/home/niklas/adnan/rcp-baseline/human/items.jsonl", "w") as f:
    for _, l in lists.iterrows():
        r = c.loc[l.contest_id]
        docs = corpus(r.suite, r.dataset)
        f.write(json.dumps({"contest_id": l.contest_id, "suite": r.suite, "dataset": r.dataset, "query_id": str(r.query_id),
                            "query": r.query, "instruction": r.instruction or None,
                            "a": [[d, docs[d]] for d in l.list_a], "b": [[d, docs[d]] for d in l.list_b]}) + "\n")
print(len(lists), "contests")
