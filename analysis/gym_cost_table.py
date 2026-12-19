"""data/rcp/gym_cost.csv: the gym's judging time per task, from rcp-baseline/judges_vs_humans/pools_cost/JEV-27B/<task>.json
(judge_pools.py: JEV-27B on one H100 GPU, on the pools RCP-nDCG judged)."""
import glob, json
import pandas as pd
from common import DATA
rows = [json.load(open(f)) for f in sorted(glob.glob("/data/home/niklas/adnan/rcp-baseline/judges_vs_humans/pools_cost/JEV-27B/*.json"))]
cols = ["task", "judge", "queries", "documents", "calls", "seconds", "prompt_tokens", "mean_prompt_tokens", "failed_final", "workers", "gpu"]
pd.DataFrame(rows)[cols].to_csv(DATA / "rcp" / "gym_cost.csv", index=False)
print(len(rows), "tasks")
