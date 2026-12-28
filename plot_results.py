import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from evaluate import logical_error_rate

RESULTS = Path("results")
FIGURES = Path("figures")
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def read(path):
    with open(path, newline="") as f:
        return [row for row in csv.DictReader(f) if row["code"] == "bb72"]


def wilson(failures, shots, z=1.96):
    """95 % confidence interval of a proportion."""
    rate = failures / shots
    center = (rate + z**2 / (2 * shots)) / (1 + z**2 / shots)
    half = z * np.sqrt(rate * (1 - rate) / shots + z**2 / (4 * shots**2)) / (1 + z**2 / shots)
    return center - half, center + half


# {p_train: {p_test: (failures, shots)}}
neural = {}
for row in read(RESULTS / "eval_nn.csv"):
    neural.setdefault(float(row["p_train"]), {})[float(row["p_test"])] = int(row["failures"]), int(row["shots"])
# {decoder: {p_test: (failures, shots)}}
baselines = {}
for row in read(RESULTS / "eval.csv"):
    baselines.setdefault(row["decoder"], {})[float(row["p_test"])] = int(row["failures"]), int(row["shots"])
bposd = baselines["bposd_it100_cs10"]
p_train, p_test = sorted(neural), sorted(bposd)


def percent(p):
    return f"{100 * p:g} %"


# Figure 1: failure rate relative to BP-OSD
rate = np.array([[np.divide(*neural[a][b]) for b in p_test] for a in p_train])
ratio = rate / np.array([np.divide(*bposd[b]) for b in p_test])

fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
image = ax.imshow(ratio, cmap="viridis_r", norm=LogNorm(1, 30), origin="lower", aspect="auto")
for i, a in enumerate(p_train):
    for j, b in enumerate(p_test):
        ax.text(j, i, f"{ratio[i, j]:.2g}×", ha="center", va="center",
                color="white" if ratio[i, j] > 5 else "black")
        if a == b:
            ax.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, edgecolor="#D1495B", linewidth=2.5))
ax.set_xticks(range(len(p_test)), map(percent, p_test))
ax.set_yticks(range(len(p_train)), map(percent, p_train))
ax.set_xlabel("Error rate at test time")
ax.set_ylabel("Error rate during training")
ax.set_title("Training on noisier data helps at every error rate", loc="left", fontsize=12)
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
bar = fig.colorbar(image, label="Failure rate relative to BP-OSD (lower is better)")
bar.set_ticks([1, 2, 5, 10, 20], labels=["1×", "2×", "5×", "10×", "20×"])
bar.minorticks_off()
fig.savefig(FIGURES / "heatmap.png")

# Figure 2: failure rate curves
fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
colors = plt.cm.viridis_r(np.linspace(0.2, 1, len(p_train)))


def curve(data, **style):
    x = np.array(sorted(data))
    y = np.array([np.divide(*data[p]) for p in x])
    low, high = np.transpose([wilson(*data[p]) for p in x])
    y, low, high = (np.array([logical_error_rate(v, k=12, rounds=6) for v in values]) for values in (y, low, high))
    ax.errorbar(100 * x, y, yerr=[y - low, high - y], capsize=2, linewidth=1.8, markersize=5, **style)


for color, marker, a in zip(colors, "osD^vP", p_train):
    curve(neural[a], color=color, marker=marker, label=f"trained at {percent(a)}")
curve(bposd, color="black", marker="x", linestyle="--", label="BP-OSD, our settings")
if "bposd_paper" in baselines:
    curve(baselines["bposd_paper"], color="#D1495B", marker="*", linestyle="--", label="BP-OSD, paper's settings")
ax.set_yscale("log")
ax.set_xlabel("Physical error rate at test time (%)")
ax.set_ylabel("Logical error rate $P_L$ (per qubit, per round)")
ax.set_title("Neural decoders and BP-OSD on the BB72 code", loc="left", fontsize=12)
ax.grid(axis="y", color="0.9")
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower right", fontsize=9)
fig.savefig(FIGURES / "curves.png")