"""Main table: how well the gym's ranking of the 28 models agrees with each task's labels.

JEV-27B judges. Queries are the task's own or written by DeepSeek-V4-Flash. Agreement is the Spearman correlation per
task, averaged over the 28 tasks, with a 95% bootstrap interval over tasks.

Third judging method: RCP-nDCG (Schmidt et al.), run with its own recipe unchanged (gpt-oss-120b, listwise tournament
and rubric, calibration) on the pools of the tasks' own queries; each model's mean RCP-nDCG@10 per task is in
data/rcp/ratings.json (from rcp-baseline)."""

import json

from common import DATA, GENERATOR, TABLES, JUDGE, TASKS, agreement, interval, mean_ci, overall_agreement, ratings, records, write

R = records()
SETTINGS = [(judging, queries) for judging in ("pointwise", "pairwise") for queries in ("original", GENERATOR)]
NAMES = {"original": "original", GENERATOR: "generated"}

per_task = {s: {t: agreement(ratings(R[(JUDGE, *s)][t]), t) for t in TASKS} for s in SETTINGS}

rows = []
for judging, queries in SETTINGS:
    mean, low, high = mean_ci(list(per_task[(judging, queries)].values()))
    overall = overall_agreement({t: ratings(R[(JUDGE, judging, queries)][t]) for t in TASKS})
    rows.append({"Judging": judging, "Queries": NAMES[queries], "Overall": overall, "Per task": mean,
                 "95% CI": interval(low, high)})
rcp = json.loads((DATA / "rcp" / "ratings.json").read_text())
rcp_task = [agreement(rcp[t], t) for t in TASKS]
mean, low, high = mean_ci(rcp_task)
rows.append({"Judging": "RCP-nDCG", "Queries": "original", "Overall": overall_agreement({t: rcp[t] for t in TASKS}),
             "Per task": mean, "95% CI": interval(low, high)})
write("main_table", rows, bold={1}, rules={2, 4}, caption="Agreement with the labels' ranking: of the overall ranking over 28 tasks, and on each task averaged over "
      "the 28 (with a 95\\% bootstrap interval over tasks). Gym judges with JEV-27B; RCP-nDCG "
      "\\citep{schmidt2026rcp} with its own recipe (gpt-oss-120b) on the tasks' own queries.")

tex = TABLES / "main_table.tex"  # five columns and a long method name: tighter spacing to fit a column
tex.write_text(tex.read_text().replace(r"\setlength{\tabcolsep}{5pt}", r"\setlength{\tabcolsep}{3.5pt}"))

rows = [{"Task": t} | {f"{j}, {NAMES[q]}": per_task[(j, q)][t] for j, q in SETTINGS} for t in TASKS]
write("main_table_per_task", rows, "Agreement with the labels on each task.", wide=True)
