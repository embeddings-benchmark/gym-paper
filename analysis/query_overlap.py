"""How much of each query is copied from the documents it is about: generated queries against the documents the
generator was shown, original queries against their relevant documents (positive qrels).

Overlap is word n-gram containment, as in MTEB-gym PR #121: the share of the query's word n-grams (n = 1..4,
case and punctuation ignored) that occur in a document; the maximum over the query's documents. High overlap means
a query can be matched by its words alone, which favours BM25. Also the mean number of words per query. Writes
data/query_overlap.csv (all n, words) and tables/query_overlap.tex (words, n = 1, 2)."""
import ast, csv, glob, json, random, re, sys
from pathlib import Path

import mteb

from common import save_csv
from plots import NAMES

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/data/home/niklas/adnan/gym-runs-hf/queries")
TASKS = (ROOT / "data" / "tasks.txt").read_text().split()
N = (1, 2, 3, 4)
SAMPLE = 300  # original queries per task (seeded), enough for a stable mean


def words(t):
    return re.findall(r"\w+", t.casefold())


def grams(w, n):
    return [tuple(w[i : i + n]) for i in range(len(w) - n + 1)]


def containment(query, docs):
    q = words(query)
    best = {}
    for n in N:
        qg = grams(q, n)
        if not qg:
            best[n] = 0.0
            continue
        best[n] = max(sum(g in s for g in qg) / len(qg) for s in ({*grams(words(d), n)} for d in docs)) if docs else 0.0
    return best


def _records(x):
    """{id: text} from a datasets.Dataset of rows or a dict of id -> text / row."""
    if isinstance(x, dict):
        return {k: v if isinstance(v, str) else " ".join(str(f) for f in v.values() if isinstance(f, str)).strip()
                for k, v in x.items()}
    return {r["id"]: r["text"] if isinstance(r["text"], str) else " ".join(r["text"]) for r in x} if "title" not in x.column_names \
        else {r["id"]: ((r["title"] or "") + " " + r["text"]).strip() for r in x}


def load(task):
    """Corpus, queries and qrels of the task's first subset and split, from either mteb layout."""
    t = mteb.get_task(task)
    t.load_data()
    if t.dataset is not None:
        sp = t.dataset[next(iter(t.dataset))]
        sp = sp[next(iter(sp))]
        return _records(sp["corpus"]), _records(sp["queries"]), sp["relevant_docs"]
    subset, split = t.hf_subsets[0], t.metadata.eval_splits[0]

    def pick(x):  # either {split: ...} or {subset: {split: ...}}
        x = x[subset] if subset in x else x
        return x[split] if split in x else x

    return _records(pick(t.corpus)), _records(pick(t.queries)), pick(t.relevant_docs)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


rows = []
done = set()
if not sys.argv[1:] and (ROOT / "data" / "query_overlap.csv").exists():  # resume: keep the tasks already measured
    with open(ROOT / "data" / "query_overlap.csv") as fh:
        rows = [{k: (v if k == "task" else float(v)) for k, v in r.items()} for r in csv.DictReader(fh)]
    done = {r["task"] for r in rows}
for task in [t for t in (sys.argv[1:] or TASKS) if t not in done]:
    text, queries, qrels = load(task)
    rel = {q: [d for d, s in ds.items() if s > 0 and d in text] for q, ds in qrels.items()}
    orig = [q for q in sorted(rel) if rel[q] and q in queries]
    random.Random(0).shuffle(orig)
    o = [containment(queries[q], [text[d] for d in rel[q]]) for q in orig[:SAMPLE]]
    (f,) = [x for x in glob.glob(str(RUNS / task / "*.json")) if "DeepSeek-V4-Flash" in x]
    gq = json.load(open(f))["queries"]
    seeds = lambda s: s if isinstance(s, list) else ast.literal_eval(s)
    g = [containment(q["text"], [text[d] for d in seeds(q["seed_doc_ids"]) if d in text]) for q in gq]
    row = {"task": task, "n_original": len(o), "n_generated": len(g),
           "original_words": round(mean([len(words(queries[q])) for q in orig[:SAMPLE]]), 1),
           "generated_words": round(mean([len(words(q["text"])) for q in gq]), 1)}
    for n in N:
        row[f"original_{n}gram"] = round(mean([x[n] for x in o]), 3)
        row[f"generated_{n}gram"] = round(mean([x[n] for x in g]), 3)
    rows.append(row)
    print(json.dumps(row), flush=True)

out = ROOT / "data" / "query_overlap.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(), w.writerows(rows)
print("wrote", out)

table = [{"Task": NAMES.get(r["task"], r["task"]), "Real w.": r["original_words"], "Gen. w.": r["generated_words"],
          "Real 1": r["original_1gram"], "Gen. 1": r["generated_1gram"],
          "Real 2": r["original_2gram"], "Gen. 2": r["generated_2gram"]} for r in rows]
table.append({"Task": "Mean", **{k: sum(r[k] for r in table) / len(table) for k in list(table[0])[1:]}})
save_csv("query_overlap", table)


def cells(r):
    shares = [f"{r[k]:.2f}".lstrip("0") for k in ("Real 1", "Gen. 1", "Real 2", "Gen. 2")]
    return " & ".join([r["Task"], f"{r['Real w.']:.0f}", f"{r['Gen. w.']:.0f}", *shares]) + r" \\"


# seven columns in one text column: grouped heads, small type, tight spacing, shares to two places
tex = [r"\begin{table}[!tb]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{1.8pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
       r"& \multicolumn{2}{c}{\textbf{Length}} & \multicolumn{2}{c}{\textbf{Words}} & \multicolumn{2}{c}{\textbf{Phrases}} \\",
       r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
       r"\textbf{Task} & Orig. & Syn. & Orig. & Syn. & Orig. & Syn. \\", r"\midrule",
       *[cells(r) for r in table[:-1]], r"\midrule", cells(table[-1]), r"\bottomrule", r"\end{tabular}",
       r"\caption{Length of the queries and how much of each is copied from its documents, for the original (Orig.) and "
       r"the synthetic (Syn.) queries. Length: mean number of words per query. Words and phrases: mean "
       r"share of a query's words, or of its two-word phrases, that occur in one of its documents, taking the highest "
       r"share over its documents. Original queries are compared with their relevant documents (up to 300 queries per "
       r"task), and synthetic queries with the documents the query writer read.}",
       r"\label{tab:query_overlap}", r"\end{table}"]
(ROOT / "tables" / "query_overlap.tex").write_text("\n".join(tex) + "\n")
print("\n".join(tex))
