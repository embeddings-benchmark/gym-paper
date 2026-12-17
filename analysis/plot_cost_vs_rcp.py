"""Figure: what judging one task costs, and how often annotators side with the result, in the style of Schmidt et al.'s
bar figures (legend above, bold panel titles, light dashed grid, values on the bars).

(a) GPU time to judge one task for 28 models, on the same queries and documents (the tasks' own queries, the union of
the models' top 10), on H100 GPUs. RCP-nDCG: its own recipe with gpt-oss-120b, one replica on two GPUs, its active
judging time over the tournament and rubric steps (data/rcp/cost.csv, from the runs' judgement records). Gym: JEV-27B on one GPU, 32 concurrent requests
(data/rcp/gym_cost.csv, from rcp-baseline/judges_vs_humans/judge_pools.py). Bar: median over tasks; whisker: quartiles.
(b) Share of the contests of the blind study of Schmidt et al. in which the annotators' majority sides with the method
(tables/cohere_humans.csv), with 95% intervals clustered by query.

Drawn at its printed size (one column)."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import DATA, ROOT
from plots import BLUE, GRAY, INK, ORANGE, paper_style, save

paper_style()
rcp = pd.read_csv(DATA / "rcp" / "cost.csv").set_index("task")
gym = pd.read_csv(DATA / "rcp" / "gym_cost.csv").set_index("task")
tasks = [t for t in rcp.index if t in gym.index]
hours = {
    "RCP-nDCG": (rcp.loc[tasks, "judge_seconds"] * rcp.loc[tasks, "replicas"] * rcp.loc[tasks, "gpus_per_replica"] / 3600).to_numpy(),
    "Gym": (gym.loc[tasks, "seconds"] / 3600).to_numpy(),
}
humans = pd.read_csv(ROOT / "tables" / "cohere_humans.csv").set_index("Method")
COLOR = {"Labels": GRAY, "RCP-nDCG": ORANGE, "Gym": BLUE}
GRID = dict(color="#d5d8de", lw=.6, ls=(0, (4, 3)), zorder=0)


def duration(h):
    return f"{h:.1f} h" if h >= 1.5 else f"{60 * h:.0f} min"


fig, (a, b) = plt.subplots(1, 2, figsize=(3.03, 1.55), layout="constrained")

med = {n: float(np.median(v)) for n, v in hours.items()}
for i, name in enumerate(("RCP-nDCG", "Gym")):
    q1, q3 = np.percentile(hours[name], [25, 75])
    a.bar(i, med[name], width=.62, color=COLOR[name], zorder=2)
    a.plot([i, i], [q1, q3], color=INK, lw=.8, zorder=3)
    a.text(i, max(med[name], q3) + .12, duration(med[name]), ha="center", va="bottom", fontsize=9, fontweight="bold")
    print(name, "median", duration(med[name]), "quartiles", duration(q1), duration(q3), "min", duration(hours[name].min()), "max",
          duration(hours[name].max()), "total GPU-hours", round(hours[name].sum(), 1), "tasks", len(hours[name]))
ratio = hours["RCP-nDCG"] / hours["Gym"]
print("ratio of medians", med["RCP-nDCG"] / med["Gym"], "median per-task ratio", np.median(ratio), "min", ratio.min(), "max", ratio.max(),
      "ratio of totals", hours["RCP-nDCG"].sum() / hours["Gym"].sum())
a.text(1, med["RCP-nDCG"] * .5, f"{med['RCP-nDCG'] / med['Gym']:.0f}× less\nGPU time", ha="center", va="center", fontsize=8, color=INK, style="italic", bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4)
a.set_xticks([0, 1]); a.set_xticklabels(["RCP-nDCG", "Gym"]); a.tick_params(axis="x", length=0)
top = np.ceil(np.percentile(hours["RCP-nDCG"], 75)) + 1
a.set_ylim(0, top); a.set_yticks(np.arange(0, top + .1, 2)); a.set_ylabel("GPU-hours per task")
a.yaxis.grid(True, **GRID); a.set_axisbelow(True)
a.set_title("(a) Judging cost", loc="left")

for i, (name, key) in enumerate((("RCP-nDCG", "RCP-nDCG"), ("Gym", "Gym pointwise"))):
    r = humans.loc[key]; rate = 100 * float(r.Agreement); lo, hi = (100 * float(v) for v in r["95% CI"].strip("[]").split(","))
    b.bar(i, rate, width=.62, color=COLOR[name], zorder=2)
    b.plot([i, i], [lo, hi], color=INK, lw=.8, zorder=3)
    b.text(i, hi + 1.5, f"{rate:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
b.axhline(50, color=INK, lw=.8, ls=(0, (1, 2)), zorder=3)
b.text(.5, 52, "chance", ha="center", va="bottom", fontsize=7.5, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=4)
b.set_xticks([0, 1]); b.set_xticklabels(["RCP-nDCG", "Gym"]); b.tick_params(axis="x", length=0)
b.set_ylim(0, 100); b.set_yticks([0, 25, 50, 75, 100]); b.set_ylabel("Contests (%)")
b.yaxis.grid(True, **GRID); b.set_axisbelow(True)
b.set_title("(b) Annotators agree", loc="left")
save(fig, "cost_vs_rcp")
