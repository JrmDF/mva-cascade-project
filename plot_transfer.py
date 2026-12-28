import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from evaluate import logical_error_rate
from simulate.bb import BB_CODES
from simulate.circuits import memory

P_TRAIN = 0.0055
P_TEST = [0.001, 0.002, 0.003, 0.004, 0.0055, 0.007]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})

# {(code, rounds): {p_test: failures / shots}} for the model trained on BB72 with 6 rounds
rates = {}
for name in ("eval_nn.csv", "eval_transfer.csv"):
    with open(Path("results") / name, newline="") as f:
        for row in csv.DictReader(f):
            if float(row["p_train"]) == P_TRAIN:
                key = row["code"], int(row["rounds"])
                rates.setdefault(key, {})[float(row["p_test"])] = int(row["failures"]) / int(row["shots"])

STYLE = {
    ("bb72", 6): ("#440154", "o", "-", "BB72, 6 rounds (as in training)"),
    ("bb72", 12): ("#2A788E", "s", "--", "BB72, 12 rounds"),
    ("bb144", 6): ("#D1495B", "^", "-", "BB144, 6 rounds"),
    ("bb144", 12): ("#E08E45", "D", "--", "BB144, 12 rounds"),
}
fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
x = 100 * np.array(P_TEST)
for (code, rounds), (color, marker, line, label) in STYLE.items():
    y = [logical_error_rate(rates[code, rounds][p], k=12, rounds=rounds) if rates[code, rounds][p] < 0.99 else np.nan for p in P_TEST]
    ax.plot(x, y, color=color, marker=marker, linestyle=line, linewidth=2, label=label)

# doing nothing: the failure rate of a decoder that never predicts a flip
nothing = [memory(BB_CODES["bb144"], 6, "depolarizing", p).sampler(1)(50_000)[1].any(axis=1).mean() for p in P_TEST]
ax.plot(x, [logical_error_rate(p, k=12, rounds=6) for p in nothing], color="0.45", linestyle=":", linewidth=2,
        label="No decoding (BB144, 6 rounds)")

ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xlabel("Physical error rate at test time (%)")
ax.set_ylabel("Logical error rate $P_L$ (per qubit, per round)")
ax.set_title("The decoder transfers to longer experiments, not to a larger code", loc="left", fontsize=12)
ax.grid(axis="y", color="0.9")
ax.set_axisbelow(True)
fig.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=9)
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/transfer.png")
