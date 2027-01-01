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


# one dictionary per training seed: {p_train: {p_test: (failures, shots)}}
seeds = []
for name in ("neural_seed0.csv", "neural_seed1.csv"):
    results = {}
    for row in read(RESULTS / name):
        results.setdefault(float(row["p_train"]), {})[float(row["p_test"])] = int(row["failures"]), int(row["shots"])
    seeds.append(results)
neural = seeds[0]
# {decoder: {p_test: (failures, shots)}}
baselines = {}
for row in read(RESULTS / "bposd.csv"):
    baselines.setdefault(row["decoder"], {})[float(row["p_test"])] = int(row["failures"]), int(row["shots"])
bposd = baselines["bposd_it100_cs10"]
p_train, p_test = sorted(neural), sorted(bposd)


def percent(p):
    return f"{100 * p:g} %"


# Figure 1: logical error rate relative to BP+OSD
def p_l(data, p):
    failures, shots = data[p]
    return logical_error_rate(failures / shots, k=12, rounds=6)


def mean_p_l(a, b):
    """Geometric mean over the training seeds that exist for this p_train."""
    return np.exp(np.mean([np.log(p_l(results[a], b)) for results in seeds if a in results]))


ratio = np.array([[mean_p_l(a, b) / p_l(bposd, b) for b in p_test] for a in p_train])

fig, ax = plt.subplots(figsize=(4.3, 3.6), layout="constrained")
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
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
bar = fig.colorbar(image, label="$P_L$ relative to BP+OSD (our settings)", location="top", aspect=30)
bar.set_ticks([1, 2, 5, 10, 20], labels=["1×", "2×", "5×", "10×", "20×"])
bar.minorticks_off()
fig.savefig(FIGURES / "heatmap.png")

# Figure 2: failure rate curves
fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
colors = plt.cm.viridis_r(np.linspace(0.2, 1, len(p_train)))


def interval(data, p):
    """Lower and upper P_L of the 95 % confidence interval."""
    return [logical_error_rate(v, k=12, rounds=6) for v in wilson(*data[p])]


def curve(data, **style):
    x = np.array(sorted(data))
    y = np.array([p_l(data, p) for p in x])
    low, high = np.transpose([interval(data, p) for p in x])
    ax.errorbar(100 * x, y, yerr=[y - low, high - y], capsize=2, linewidth=1.8, markersize=5, **style)


for color, marker, a in zip(colors, "osD^vP", p_train):
    curve(neural[a], color=color, marker=marker, label=f"trained at {percent(a)}")
curve(bposd, color="black", marker="x", linestyle="--", label="BP+OSD, our settings")
if "bposd_paper" in baselines:
    curve(baselines["bposd_paper"], color="#D1495B", marker="*", linestyle="--", label="BP+OSD, paper's settings")
ax.set_yscale("log")
ax.set_xlabel("Physical error rate at test time (%)")
ax.set_ylabel("Logical error rate $P_L$ (per qubit, per round)")
ax.grid(axis="y", color="0.9")
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower right", fontsize=9)
fig.savefig(FIGURES / "curves.png")

# Figure 3: the main message, one test error rate, both training seeds
TEST = 0.001
fig, ax = plt.subplots(figsize=(3.9, 3.8), layout="constrained")
for results, marker, shift, label in zip(seeds, "os", (-0.006, 0.006), ("Ours, seed 0", "Ours, seed 1")):
    x = np.array(sorted(results))
    y = np.array([p_l(results[a], TEST) for a in x])
    low, high = np.transpose([interval(results[a], TEST) for a in x])
    ax.errorbar(100 * x + shift, y, yerr=[y - low, high - y], linestyle="none", marker=marker, markersize=7, capsize=3,
                color="#440154" if marker == "o" else "#2A9D8F", label=label)
for name, color, label in (("bposd_paper", "#D1495B", "BP+OSD, paper's settings"), ("bposd_it100_cs10", "black", "BP+OSD, our settings")):
    ax.axhline(p_l(baselines[name], TEST), color=color, linestyle="--", linewidth=1.8, label=label)
    ax.axhspan(*interval(baselines[name], TEST), color=color, alpha=0.1, linewidth=0)
ax.set_yscale("log")
ax.set_xticks([100 * a for a in p_train], [f"{100 * a:g}" for a in p_train])
ax.set_xlabel("Error rate during training (%)")
ax.set_ylabel(f"$P_L$ at a test error rate of {percent(TEST)}")
ax.grid(axis="y", color="0.9")
ax.set_axisbelow(True)
fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=10)
fig.savefig(FIGURES / "training_noise.png")

# Figure 4: our decoder against the baselines, on the training code
# Cascade on BB72, read off figure 3a of Gu et al. (positions of the markers in the PDF)
cascade = {0.001: 8.1e-7, 0.002: 1.04e-5, 0.003: 6.6e-5, 0.004: 2.2e-4, 0.005: 8.0e-4}
fig, ax = plt.subplots(figsize=(3.9, 3.7), layout="constrained")
curve(baselines["bposd_paper"], color="#D1495B", marker="s", linestyle="--", label="BP+OSD, paper's settings")
curve(neural[0.0055], color="#0B8F7F", marker="o", label="Ours (trained at 0.55 %)")
curve(bposd, color="black", marker="x", linestyle="--", label="BP+OSD, our settings")
ax.plot([100 * p for p in cascade], list(cascade.values()), linestyle="none", marker="D", markersize=9, markeredgewidth=1.6,
        markerfacecolor="none", markeredgecolor="#1F77B4", label="Cascade (read off a plot)")
ax.set_yscale("log")
ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
ax.set_xlabel("Physical error rate at test time (%)")
ax.set_ylabel("Logical error rate $P_L$")
ax.grid(axis="y", color="0.9")
ax.set_axisbelow(True)
fig.legend(loc="outside lower center", ncols=1, frameon=False, fontsize=10)
fig.savefig(FIGURES / "baseline.png")