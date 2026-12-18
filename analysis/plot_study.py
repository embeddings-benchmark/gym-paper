"""Figure: our own study in two panels, in the style of the other bar figures (bold panel titles, light dashed grid,
values on the bars; blue is the gym, gray the labels).

(a) Share of the contests in which a method agrees with the annotators: the labels and the gym on the tasks' own
queries, and the gym on the queries it writes itself (these have no labels).
(b) The contests on the tasks' own queries in which the gym and the labels choose different models: whose model the
annotators choose, with the 95% interval clustered by query.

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


GRID = dict(color="#d5d8de", lw=.6, ls=(0, (4, 3)), zorder=0)
fig, (a, b) = plt.subplots(1, 2, figsize=(3.03, 1.6), layout="constrained", gridspec_kw=dict(width_ratios=[1.45, 1]))


def bar(ax, x, value, color, interval=None):
    ax.bar(x, value, width=.66, color=color, zorder=2)
    top = value
    if interval:
        ax.plot([x, x], interval, color=INK, lw=.8, zorder=3)
        top = interval[1]
    ax.text(x, top + 1.5, f"{value:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
            color=BLUE if color == BLUE else INK)


def finish(ax, title, ylabel=None):
    ax.set_ylim(0, 108); ax.set_yticks([0, 25, 50, 75, 100]); ax.tick_params(axis="x", length=0)
    ax.yaxis.grid(True, **GRID); ax.set_axisbelow(True)
    ax.set_title(title, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel)


# (a) agreement with the annotators
X = (0, 1, 2.35)
bar(a, X[0], number("studyLabelsOrig"), GRAY)
bar(a, X[1], number("studyGymOrig"), BLUE)
bar(a, X[2], number("studyGymGen"), BLUE)
a.set_xticks(X); a.set_xticklabels(["Labels", "Gym", "Gym"])
for x, text in ((.5, "original queries"), (X[2], "generated")):
    a.annotate(text, (x, 0), xytext=(0, -19), textcoords="offset points", xycoords=("data", "axes fraction"),
               ha="center", va="top", fontsize=8, color=INK, style="italic", annotation_clip=False)
a.set_xlim(-.6, X[2] + .6)
finish(a, "(a) Agree with annotators", "Contests (%)")

# (b) where the gym and the labels choose different models
low, high = (float(v) for v in re.findall(r"\d+", raw["studyDifferCI"]))
gym = number("studyDifferGym")
bar(b, 0, 100 - gym, GRAY, (100 - high, 100 - low))
bar(b, 1, gym, BLUE, (low, high))
b.axhline(50, color=INK, lw=.8, ls=(0, (1, 2)), zorder=3)
b.set_xticks([0, 1]); b.set_xticklabels(["Labels", "Gym"]); b.set_xlim(-.6, 1.6)
b.annotate(f"{raw['studyDiffer']} contests", (.5, 0), xytext=(0, -19), textcoords="offset points",
           xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=8, color=INK, style="italic",
           annotation_clip=False)
finish(b, "(b) Where they differ")
b.set_yticklabels([])
save(fig, "study")
