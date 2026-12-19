"""Figure: our own study as one chart of horizontal bars, with every bar and every group named in words (blue is the
gym, gray the labels).

Each bar is the share of contests in which a method agrees with the annotators, in three groups: all contests on the
tasks' own queries; of these, the contests in which the gym and the labels choose different models (there the two
shares are whose model the annotators choose); and the contests on the queries the gym writes itself, which have no
labels.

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


ROWS = [("head", "On the tasks' original queries"),
        ("Labels", number("studyLabelsOrig"), GRAY), ("Gym", number("studyGymOrig"), BLUE),
        ("head", "Of these, where gym and labels disagree"),
        ("Labels", 100 - number("studyDifferGym"), GRAY), ("Gym", number("studyDifferGym"), BLUE),
        ("head", "On the queries the gym writes (no labels)"),
        ("Gym", number("studyGymGen"), BLUE)]
fig, ax = plt.subplots(figsize=(3.03, 2.35))
fig.subplots_adjust(left=.155, right=.985, top=.915, bottom=.01)
ax.set_xlim(0, 100); ax.set_xticks([]); ax.tick_params(axis="y", length=0)
for side in ("bottom", "left"):
    ax.spines[side].set_visible(False)
ticks, y = [], 0.
for row in ROWS:
    if row[0] == "head":
        y += .35 if ticks else 0  # a little air above each group after the first
        ax.text(0, y + .1, row[1], ha="left", va="center", fontsize=8.5, style="italic", color=INK)
    else:
        name, value, color = row
        ax.barh(y, value, height=.72, color=color)
        ax.text(value - 2, y, f"{value:.0f}%", ha="right", va="center", fontsize=9, fontweight="bold", color="white")
        ticks.append((y, name))
    y += 1
ax.set_yticks([t for t, _ in ticks], [n for _, n in ticks]); ax.set_ylim(y - .45, -.5)
ax.set_title("How often each agrees with the annotators", loc="left", x=-.17)
save(fig, "study")
