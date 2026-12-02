"""Figure: small judges, any query writer and few judgments give the same overall ranking.

Agreement of the gym's overall ranking (mean over the 28 tasks) with MTEB's labels, in four panels:
(a) judges of 4B to 35B parameters, on generated (DeepSeek-V4-Flash) and original queries;
(b) the four query writers (DS: DeepSeek-V4-Flash, MM: MiniMax-M2.7, Q27B: Qwen3.8-27B, Q4B: Qwen3.5-4B), JEV-27B judging, against the original queries (dashed);
(c) queries per task (mean of 20 random draws, band: 2.5th to 97.5th percentile);
(d) documents the judge grades per model and query.
Reads the records (as main_table.py) and tables/num_queries_overall.csv, tables/num_documents_overall.csv (from
num_queries.py and num_documents.py). Drawn at its printed size, full text width. Replaces small_models and how_much."""

import csv

import matplotlib.pyplot as plt

from common import GENERATOR, JUDGE, TABLES, TASKS, overall_agreement, ratings, records
from plots import BLUE, ORANGE, paper_style, save

paper_style()
R = records()


def overall(key):
    return overall_agreement({t: ratings(R[key][t]) for t in TASKS})


def read(name):
    out = {}
    for r in csv.DictReader(open(TABLES / f"{name}_overall.csv")):
        out.setdefault(r["queries"], []).append({k: float(v) for k, v in r.items() if k != "queries"})
    return out


SERIES = (("original", ORANGE, "s", "Original queries"), (GENERATOR, BLUE, "o", "Generated queries"))
JUDGES = [("4B", "decider-4b"), ("9B", "JEV-9B"), ("27B", "JEV-27B"), ("35B", "JEV-35B")]
WRITERS = [("DS", "DeepSeek-V4-Flash"), ("MM", "MiniMax-M2.7"), ("Q27B", "Qwen3.8-27B"), ("Q4B", "Qwen3.5-4B")]

fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.85), sharey=True, gridspec_kw=dict(wspace=.22))
a, b, c, d = axes
for queries, color, marker, _ in SERIES:
    a.plot(range(4), [overall((j, "pointwise", queries)) for _, j in JUDGES], color=color, marker=marker)
a.set_xticks(range(4), [size for size, _ in JUDGES])
a.set_xlabel("Judge size")
a.set_title("(a) Judge", loc="left")

b.axhline(overall((JUDGE, "pointwise", "original")), color=ORANGE, lw=1, ls=(0, (3, 2)))
b.plot(range(4), [overall((JUDGE, "pointwise", w)) for _, w in WRITERS], color=BLUE, marker="o", ls="none")
b.set_xticks(range(4), [name for name, _ in WRITERS])
b.set_xlabel("Query writer")
b.set_title("(b) Query writer", loc="left")

for ax, name, xlabel, title in ((c, "num_queries", "Queries per task", "(c) Queries"),
                                (d, "num_documents", "Documents judged per list", "(d) Documents")):
    data = read(name)
    for queries, color, marker, _ in SERIES:
        rows = data[queries]
        xs = [r["n"] for r in rows]
        if "low" in rows[0]:
            ax.fill_between(xs, [r["low"] for r in rows], [r["high"] for r in rows], color=color, alpha=.15, lw=0)
        ax.plot(xs, [r["agreement"] for r in rows], color=color, marker=marker)
    ax.set_xscale("log")
    ax.set_xticks(xs, [str(int(x)) for x in xs])
    ax.minorticks_off()
    ax.invert_xaxis()  # fewer judgments to the right
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")

a.set_ylim(.85, 1.0)
a.set_yticks([.85, .90, .95, 1.0], [".85", ".90", ".95", "1"])
a.set_ylabel("Agreement, overall")
for queries, color, marker, label in SERIES:
    a.plot([], [], color=color, marker=marker, label=label)
a.legend(loc="lower left", fontsize=7.5, handlelength=1.4, borderaxespad=.2)
save(fig, "cost")
