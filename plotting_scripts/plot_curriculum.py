from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data.dataset import to_frames
from simulate.bb import BB_CODES
from simulate.circuits import memory

# Left: the noise schedule of train.py. Right: one BB72 syndrome of average weight at each end of the ramp
STEPS, HOLD, RAMP, P_START, P_TARGET = 10_000, 100, 100, 0.001, 0.0055
BLUE, PURPLE = "#1F77B4", "#440154"
code = BB_CODES["bb72"]


def syndrome(p):
    """Average number of detection events, and the frames of one shot that has this weight."""
    circuit = memory(code, code.d, "depolarizing", p)
    events, _ = circuit.sampler(0)(20_000)
    weights = events.sum(axis=1)
    shot = np.abs(weights - weights.mean()).argmin()
    return weights.mean(), to_frames(events[[shot]], circuit.detector_coords, code)[0]


fig = plt.figure(figsize=(9.9, 2.9), layout="constrained")
grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.15))
ax = fig.add_subplot(grid[:, 0])
ax.plot([0, HOLD, HOLD + RAMP, 420], [100 * p for p in (P_START, P_START, P_TARGET, P_TARGET)], color=PURPLE, linewidth=3.5)
for x in (HOLD, HOLD + RAMP):
    ax.axvline(x, color="0.8", linestyle=":", zorder=0)
for x, text in ((50, "1. easy"), (150, "2. ramp"), (310, "3. target noise\n(98 % of steps)")):
    ax.text(x, 0.72, text, ha="center", va="center", fontsize=15)
ax.set_xlim(0, 420)
ax.set_ylim(0, 0.82)
ax.set_xticks([0, 100, 200, 420], ["0", "100", "200", "… 10,000"])
ax.set_yticks([0.1, 0.55], ["0.1 %", "0.55 %"])
ax.tick_params(labelsize=14)
ax.set_xlabel("Training step (not to scale)", fontsize=15)
ax.set_ylabel("Training noise", fontsize=15)
ax.spines[["top", "right"]].set_visible(False)

for row, p in enumerate((P_START, P_TARGET)):
    mean, frames = syndrome(p)
    print(f"p = {p}: {mean:.1f} detection events on average, {(frames == 2).sum()} in the example")
    ax = fig.add_subplot(grid[row, 1])
    t, check = np.nonzero(frames)                      # 0 means that this check is not read in this round
    ax.scatter(check, t, s=6, color="#C3C9D2", linewidth=0)
    t, check = np.nonzero(frames == 2)
    ax.scatter(check, t, s=75, marker="*", color=BLUE, linewidth=0)
    ax.set_title(f"Noise {100 * p:g} %: about {mean:.0f} checks fire", fontsize=15, loc="left")
    ax.set_ylim(len(frames) - 0.4, -0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_ylabel("round", fontsize=13)
ax.set_xlabel("72 checks", fontsize=13)
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/curriculum.png", dpi=300)
