"""Figure: our own study in two panels of horizontal bars, with every bar named in words (blue is the gym, gray the
labels).

(a) Share of the contests in which a method agrees with the annotators: the labels and the gym on the tasks' own
queries, and the gym on the queries it writes itself (these have no labels).
(b) The contests on the tasks' own queries in which the gym and the labels choose different models, as one bar split
by whose model the annotators choose.

The numbers are read from the paper's study_numbers.tex, so the figure and the text cannot differ:
    python plot_study.py /path/to/study_numbers.tex

Drawn at its printed size (one column)."""

import re
import sys

import matplotlib.pyplot as plt

from plots import BLUE, GRAY, INK, paper_style, save

paper_style()
tex = open(sys.argv[1]).read()
raw = dict(re.findall(r"\\newcommand\{\\(study\w+)\}\{\\interim\{(.*)\}\}", tex))


def number(name):
    return float(re.sub(r"[^0-9.]", "", raw[name].replace(",", "")))


fig, (a, b) = plt.subplots(2, 1, figsize=(3.03, 2.25), gridspec_kw=dict(height_ratios=[5, 1.1], hspace=.85))
fig.subplots_adjust(left=.155, right=.985, top=.925, bottom=.09)
for ax in (a, b):
    ax.set_xlim(0, 100); ax.set_xticks([]); ax.tick_params(axis="y", length=0)
    for side in ("bottom", "left"):
        ax.spines[side].set_visible(False)

# (a) agreement with the annotators: a heading in words over each group of bars
ROWS = [("head", "On the tasks' original queries"), ("Labels", "studyLabelsOrig", GRAY), ("Gym", "studyGymOrig", BLUE),
        ("head", "On the queries the gym writes"), ("Gym", "studyGymGen", BLUE)]
ticks = []
for y, row in enumerate(ROWS):
    if row[0] == "head":
        a.text(0, y + .12, row[1], ha="left", va="center", fontsize=8.5, style="italic", color=INK)
        continue
    name, key, color = row
    a.barh(y, number(key), height=.7, color=color)
    a.text(number(key) - 2, y, f"{number(key):.0f}%", ha="right", va="center", fontsize=9, fontweight="bold", color="white")
    ticks.append((y, name))
a.set_yticks([y for y, _ in ticks], [n for _, n in ticks]); a.set_ylim(len(ROWS) - .45, -.5)
a.set_title("(a) How often each agrees with the annotators", loc="left", x=-.17)

# (b) the contests where the gym and the labels choose different models, split by whose model the annotators choose
gym = number("studyDifferGym")
b.barh(0, gym, height=.7, color=BLUE)
b.barh(0, 100 - gym, left=gym, height=.7, color=GRAY)
b.text(gym / 2, 0, f"the gym's model  {gym:.0f}%", ha="center", va="center", fontsize=9, fontweight="bold", color="white")
b.text(gym + (100 - gym) / 2, 0, f"{100 - gym:.0f}%", ha="center", va="center", fontsize=9, fontweight="bold", color="white")
b.text(100, .62, "the labels' model", ha="right", va="top", fontsize=8.5, color=INK)
b.set_yticks([]); b.set_ylim(.5, -.5)
b.set_title("(b) Where the two pick different models,\nannotators choose", loc="left", x=-.17)
save(fig, "study")
