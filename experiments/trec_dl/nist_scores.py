"""Each model's nDCG@10 on the 97 TREC DL questions against the NIST labels (graded 0-3), from the gym's prediction
files on the real questions, with mteb's metric code. Writes nist_scores.json {model: {all, dl19, dl20}}."""
import glob, json
from pathlib import Path
from mteb._evaluators.retrieval_metrics import calculate_retrieval_scores
H = Path(__file__).resolve().parent
qrels = {}
for l in open(H / "data" / "qrels.jsonl"):
    r = json.loads(l); qrels.setdefault(r["query_id"], {})[r["doc_id"]] = r["score"]
out = {}
for f in glob.glob(str(H / "cache" / "predictions" / "corpus" / "*" / "*-own-*" / "corpus_predictions.json")):
    model = Path(f).parts[-3]   # <model>@<revision> folder
    run = json.load(open(f))
    run = run["default"]["test"]
    row = {}
    for tag in ("all", "dl19", "dl20"):
        qs = [q for q in run if tag == "all" or q.startswith(tag)]
        row[tag] = float(calculate_retrieval_scores({q: run[q] for q in qs}, {q: qrels[q] for q in qs}, [10]).ndcg["NDCG@10"])
    out[model] = row
(H / "nist_scores.json").write_text(json.dumps(out, indent=1))
for m, r in sorted(out.items(), key=lambda x: -x[1]["all"]): print(f"{m:60s} {r['all']:.3f}  dl19 {r['dl19']:.3f}  dl20 {r['dl20']:.3f}")
