"""Figure 1: MTEB Gym on one real query (left) and how often people side with it compared with the labels (right).

Left, from mteb/gym-runs: FiQA2018 query q58, written by DeepSeek-V4-Flash from three sampled posts (the one shown,
doc 184070, is the one it is about), and an excerpt of the first result of Qwen3-Embedding-8B and of
all-MiniLM-L6-v2 for it with JEV-27B's grades, then the gym's overall ranking over 28 tasks. Chosen as the generated
query with the clearest gap between the two models among NFCorpus, TREC-COVID, CQADupStack Gaming, FiQA and SciFact.
Right: the blind study of Schmidt et al. (the contests where only one of the gym and the labels matches the
annotators, tables/cohere_head_to_head.csv, from cohere_humans.py), MTEB Arena (Spearman
correlation with the human ranking on 8 models, from plot_humans.py) and TREC DL
(data/trec_dl/significant_pairs.json). Sized to print at full text width with text of about 6.5pt or more; the
script stops if any text leaves its card or touches a grade."""

import csv
import json

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import DATA, TABLES
from plots import GYM, GYM_PALE, GRAY, INK, LIGHT, GYM_DARK, save

SOURCE = "\u201cYou can create\na form that asks\npeople to put\ndown their\nfinancial info\u2026\u201d"
QUERY = "How can a\nlandlord tell\nif they're\ncharging too\nlittle for rent?"
RESULTS = {"Qwen3-8B": [("\u2026what other\nlandlords are\ncharging\u2026", 3.9),
                                  ("\u2026on Craigslist for\ncomparable homes\u2026", 3.8)],
           "all-MiniLM-L6-v2": [("How you can pay\nyour rent is really\nup to\u2026", 0.1),
                                ("You're asking all\nthe right questions\u2026", 0.7)]}
RANKING = [(1, "Qwen3-8B", 82.7), (2, "Qwen3-4B", 81.6), (3, "Linq-Mistral", 81.2),
           (25, "all-MiniLM-L6-v2", 65.9)]  # gym scores over 28 tasks (JEV-27B, generated queries); 28 models.
# Short names: Qwen3-Embedding-8B/4B, Linq-Embed-Mistral (the caption gives the full names)
ARENA = {"gym": .86, "labels": .76}  # plot_humans.py, 8 models

head = next(r for r in csv.DictReader(open(TABLES / "cohere_head_to_head.csv"))
            if (r["A"], r["B"]) == ("Gym pointwise", "Labels"))
WINS, CHANCE = float(head["A wins"]), .55  # chance: the labels tie more often than the gym, so it is not .5
trec = json.loads((DATA / "trec_dl" / "significant_pairs.json").read_text())["real pointwise Holm"]
assert trec["same_order"] == trec["pairs"], "the figure claims all pairs"

W, H = 9.2, 3.5  # inches; printed at text width (6.3in), so 10.5pt here is 7.2pt on the page
SPLIT = 6.05  # where the left panel ends
fig = plt.figure(figsize=(W, H))
UNITS = 15.5  # left-panel data units per inch
L = fig.add_axes([.1 / W, .02, (SPLIT - .2) / W, .94])
L.set_xlim(0, (SPLIT - .2) * UNITS), L.set_ylim(0, .94 * H * UNITS), L.axis("off")
SMALL, BODY, HEAD = 10.5, 11, 12
TOP, BOTTOM, PAD = .94 * H * UNITS - 7.5, 1, 1.8  # every card spans the same height
CARDS, inside = {}, []


def card(name, x, w, fc, ec="none"):
    CARDS[name] = (x, w)
    L.add_patch(FancyBboxPatch((x, BOTTOM), w, TOP - BOTTOM, boxstyle="round,pad=0,rounding_size=1.4",
                               fc=fc, ec=ec, lw=1.2))


def put(name, dx, y, text, **kw):
    t = L.text(CARDS[name][0] + dx, y, text, va="center", **kw)
    inside.append((t, name))
    return t


def header(name, n, text):
    x, _ = CARDS[name]
    L.text(x + 1.4, TOP + 3.8, f"{n}", fontsize=SMALL, fontweight="bold", color="white", ha="center", va="center",
           bbox=dict(boxstyle="circle,pad=.28", fc=GYM_DARK, ec="none"))
    L.text(x + 4.1, TOP + 3.8, text, fontsize=HEAD, fontweight="bold", va="center", color=GYM_DARK)


def arrow(a, b):
    xa, wa = CARDS[a]
    y = (TOP + BOTTOM) / 2
    L.add_patch(FancyArrowPatch((xa + wa + .6, y), (CARDS[b][0] - .6, y), arrowstyle="-|>", mutation_scale=15,
                                lw=1.6, color=INK))


card("query", 0, 23.5, "white", ec=LIGHT)
card("results", 26.7, 34, GYM_PALE)
card("ranking", 63.6, 26.6, "white", ec=LIGHT)
header("query", 1, "Write a query")
header("results", 2, "Retrieve and grade")
header("ranking", 3, "Rank")
arrow("query", "results"), arrow("results", "ranking")

# 1. a post in the corpus (grey document box), the LLM, and the query it wrote (blue box)
DOC_TOP, DOC_BOTTOM, Q_TOP = TOP - 1.3, TOP - 18.6, TOP - 23.4
CARDS["doc"] = (1.2, 21.1)
L.add_patch(FancyBboxPatch((1.2, DOC_BOTTOM), 21.1, DOC_TOP - DOC_BOTTOM, boxstyle="round,pad=0,rounding_size=1",
                           fc="#efedee", ec="none"))
put("doc", 1.2, DOC_TOP - 2.3, "A post in FiQA", fontsize=SMALL - .5, color=GRAY, fontweight="bold")
put("doc", 1.2, (DOC_TOP - 4.2 + DOC_BOTTOM) / 2, SOURCE, fontsize=SMALL, linespacing=1.12)
L.add_patch(FancyArrowPatch((6, DOC_BOTTOM - .3), (6, Q_TOP + .3), arrowstyle="-|>", mutation_scale=12, lw=1.5,
                            color=GYM))
put("query", 7.4, (DOC_BOTTOM + Q_TOP) / 2, "LLM", fontsize=SMALL, color=GYM, fontweight="bold")
L.add_patch(FancyBboxPatch((1.2, BOTTOM + 1.2), 21.1, Q_TOP - BOTTOM - 1.2, boxstyle="round,pad=0,rounding_size=1",
                           fc="white", ec=GYM, lw=1.4))
put("doc", 1.2, (Q_TOP + BOTTOM + 1.2) / 2, f"\u201c{QUERY}\u201d", fontsize=BODY, linespacing=1.15)

# 2. each model's first two results, with the judge's grades
snippets, chips = [], []
for c, (model, rows) in enumerate(RESULTS.items()):
    top = TOP - 3.0 - c * 20.2
    put("results", PAD, top, model, fontsize=SMALL, fontweight="bold")
    for k, (doc, g) in enumerate(rows):
        y = top - 5.6 - k * 7.8
        snippets.append(put("results", PAD, y, doc, fontsize=SMALL, linespacing=1.1))
        chips.append(put("results", 34 - PAD, y, f"{g:.1f}", fontsize=SMALL + .5, fontweight="bold", ha="right",
                         color=GYM if g >= 2 else GRAY,
                         bbox=dict(boxstyle="round,pad=.3", fc="white" if g >= 2 else LIGHT, ec="none")))

# 3. the models ranked by their gym score (mean nDCG@10 over the grades); the two models of card 2 in the gym's colour
put("ranking", PAD, TOP - 3.6, "Gym score, 28 tasks", fontsize=SMALL, color=GRAY)
BAR0, BARW = PAD + 2.5, 16  # where names and score bars start, and the width of the top score's bar
y = TOP - 8.4
for n, model, score in RANKING:
    if n > RANKING[0][0] + 3:  # a gap before the far-down row
        L.scatter([CARDS["ranking"][0] + BAR0 + 6] * 3, [y + 1.6 + d for d in (-.9, 0, .9)], s=3, color=GRAY, lw=0)
        y -= 3.4
    shown = model in RESULTS
    put("ranking", BAR0 - .6, y, f"{n}", fontsize=SMALL - 1, fontweight="bold", color=GYM if shown else GRAY, ha="right")
    put("ranking", BAR0, y, model, fontsize=SMALL, color=GYM if shown else INK)
    w = BARW * (score - 50) / (RANKING[0][2] - 50)
    L.add_patch(FancyBboxPatch((CARDS["ranking"][0] + BAR0, y - 3.5), w, 1.4, boxstyle="square,pad=0",
                               fc=GYM if shown else LIGHT, ec="none"))
    put("ranking", BAR0 + w + .8, y - 2.8, f"{score:.1f}", fontsize=SMALL - 1, color=GRAY)
    y -= 6.3

# people: the gym against the labels
R = fig.add_axes([(SPLIT + 1.15) / W, .38, (W - SPLIT - 1.5) / W, .53])
groups = [("Closer to annotators", WINS, 1 - WINS, "{:.0%}"),
          ("Correlation with Arena votes", ARENA["gym"], ARENA["labels"], "{:.2f}")]
for gi, (title, gym, lab, fmt) in enumerate(groups):
    base = (len(groups) - 1 - gi) * 2.9
    for k, (name, v, color) in enumerate((("MTEB Gym", gym, GYM), ("Labels", lab, LIGHT))):
        y = base + (1 - k) * .85
        R.barh(y, v, color=color, height=.68)
        R.text(v + .02, y, fmt.format(v), va="center", fontsize=13, fontweight="bold",
               color=GYM if k == 0 else GRAY)
        R.text(-.03, y, name, va="center", ha="right", fontsize=12)
    R.text(-.6, base + 1.5, title, fontsize=12, fontweight="bold", va="bottom")
    if gi == 0:  # the gym's share by chance
        R.plot([CHANCE, CHANCE], [base + .85 - .43, base + .85 + .43], color="white", ls=(0, (2, 2)), lw=1.4)
R.set_xlim(0, 1.15), R.set_ylim(-.5, 4.6), R.axis("off")
fig.text((SPLIT + .3) / W, .27, "On TREC DL, MTEB Gym picks the\nsame winner as NIST's experts on\n"
         f"all {trec['pairs']} model pairs where their\nlabels differ significantly.", fontsize=11, va="top",
         linespacing=1.2)

# nothing may leave its card or touch a grade
fig.canvas.draw()
r = fig.canvas.get_renderer()
for t, name in inside:
    x, w = CARDS[name]
    bb = t.get_window_extent(r).transformed(L.transData.inverted())
    assert x + .5 <= bb.x0 and bb.x1 <= x + w - .5 and BOTTOM < bb.y0 and bb.y1 < TOP, \
        f"{t.get_text()[:30]!r} leaves the {name} card: x {bb.x0:.1f}-{bb.x1:.1f} of {x}-{x + w}, " \
        f"y {bb.y0:.1f}-{bb.y1:.1f} of {BOTTOM}-{TOP:.1f}"
for t, c in zip(snippets, chips):  # a snippet must not run into its grade
    gap = c.get_bbox_patch().get_window_extent(r).x0 - t.get_window_extent(r).x1
    assert gap > 4, f"{t.get_text()[:30]!r} touches its grade ({gap:.0f} px)"
for t in fig.texts + R.texts:
    assert t.get_window_extent(r).x1 <= fig.bbox.x1 - 8, f"{t.get_text()[:30]!r} leaves the figure"
# background panels sized to what each half holds, with equal padding and a shared top and bottom
inv = fig.transFigure.inverted()


def extent(artists):
    boxes = [inv.transform(a.get_window_extent(r)) for a in artists]
    return min(b[0][0] for b in boxes), min(b[0][1] for b in boxes), max(b[1][0] for b in boxes), \
        max(b[1][1] for b in boxes)


left = extent(L.patches + L.texts)
right = extent(R.texts + R.patches + R.lines + fig.texts)
y0, y1 = min(left[1], right[1]), max(left[3], right[3])
PX, PY = .1 / W, .1 / H  # padding in figure fractions
for x0, _, x1, _ in (left, right):
    fig.patches.append(FancyBboxPatch((x0 - PX, y0 - PY), x1 - x0 + 2 * PX, y1 - y0 + 2 * PY,
                                      boxstyle="round,pad=0,rounding_size=.02", transform=fig.transFigure,
                                      fc="#f7f5f6", ec="none", zorder=-10, mutation_aspect=W / H))
assert left[2] + PX < right[0] - PX, "the two panels overlap"
save(fig, "figure1")
