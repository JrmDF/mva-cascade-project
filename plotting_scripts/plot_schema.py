from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

# Decoding, drawn on a distance-5 surface code: X errors on data qubits, seen by the Z checks around them
D, ROUNDS = 5, 3
RED, BLUE, GREY, TEAL = "#C0392B", "#1F77B4", "#8A93A0", "#0B8F7F"
# (round, x, y): an isolated error, two neighbours that share a check, one on the edge
ERRORS = [(0, 1, 3), (1, 1, 1), (1, 2, 2), (2, 4, 4)]


def project(x, y, t):
    """Each round is a tilted sheet, and time goes to the right."""
    return 3.1 * t + 0.56 * x, y + 0.25 * x


def z_checks():
    """Corners (x, y) of the Z checks: every other square, plus the half squares on two edges."""
    for x in range(-1, D):
        for y in range(-1, D):
            corners = [(x + i, y + j) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1)) if 0 <= x + i < D and 0 <= y + j < D]
            if (x + y) % 2 == 0 and (len(corners) == 4 or len(corners) == 2 and x in (-1, D - 1)):
                yield corners


def sheets(ax):
    for t in range(ROUNDS):
        for x in range(D - 1):
            for y in range(D - 1):
                square = [project(x + i, y + j, t) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))]
                ax.add_patch(Polygon(square, facecolor="#DCE8F3" if (x + y) % 2 == 0 else "#F8E9E2",
                                     edgecolor="white", linewidth=1))
        for x in (0, D - 1):          # half squares
            for y in range(D - 1):
                side = -1 if x == 0 else x
                if (side + y) % 2 == 0:
                    tip = project(x + (-0.6 if x == 0 else 0.6), y + 0.5, t)
                    ax.add_patch(Polygon([project(x, y, t), tip, project(x, y + 1, t)], facecolor="#DCE8F3", edgecolor="white"))
                if (y + (-1 if x == 0 else x)) % 2 == 1:      # same thing, with x and y exchanged
                    tip = project(y + 0.5, x + (-0.45 if x == 0 else 0.45), t)
                    ax.add_patch(Polygon([project(y, x, t), tip, project(y + 1, x, t)], facecolor="#F8E9E2", edgecolor="white"))
        grid = np.array([project(x, y, t) for x in range(D) for y in range(D)])
        ax.scatter(*grid.T, s=16, color="#AEB5BF", zorder=2)
        ax.text(*(np.array(project(2, 0, t)) - (0, 1.6)), f"round {t + 1}", ha="center", color="#5B6470", fontsize=15)


fig = plt.figure(figsize=(9.9, 3.0))
panels = [fig.add_axes((left, 0.0, width, 0.86)) for left, width in ((0.0, 0.36), (0.41, 0.36), (0.82, 0.18))]
for ax, title in zip(panels, ("Errors hit qubits", "Checks detect changes", "Decoder")):
    ax.axis("off")
    ax.text(0.5, 1.02, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=19, weight="bold", color="#2B3A4A")
for ax in panels[:2]:
    sheets(ax)
    ax.set_xlim(-0.6, 9.1)
    ax.set_ylim(-1.5, 5.6)

for t, x, y in ERRORS:
    panels[0].scatter(*project(x, y, t), s=150, color=RED, zorder=3)
    panels[1].scatter(*project(x, y, t), s=60, facecolor="none", edgecolor=RED, linewidth=1.4, zorder=3)
for t in range(ROUNDS):
    for corners in z_checks():
        # a check changes when an odd number of new errors touch it
        if sum((t, x, y) in ERRORS for x, y in corners) % 2:
            x, y = np.mean(corners, axis=0)
            if len(corners) == 2:
                x += -0.3 if x == 0 else 0.3
            panels[1].scatter(*project(x, y, t), s=260, marker="*", color=BLUE, zorder=4)

ax = panels[2]
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.add_patch(FancyBboxPatch((0.06, 0.50), 0.88, 0.40, boxstyle="round,pad=0,rounding_size=0.05",
                            facecolor="#E2F1EF", edgecolor=TEAL, linewidth=2))
ax.text(0.5, 0.70, "neural\nnetwork", ha="center", va="center", fontsize=17, color="#124E46")
ax.add_patch(FancyArrowPatch((0.5, 0.48), (0.5, 0.34), arrowstyle="-|>", mutation_scale=20, color=GREY, linewidth=2))
ax.text(0.5, 0.17, "logical qubit\nflipped?", ha="center", va="center", fontsize=17, color="#2B3A4A")
for left in (0.363, 0.773):
    fig.add_artist(FancyArrowPatch((left, 0.5), (left + 0.045, 0.5), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=22, color=GREY, linewidth=2))
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/schema.png", dpi=300)
