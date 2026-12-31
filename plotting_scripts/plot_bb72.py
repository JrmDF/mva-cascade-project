"""BB72 drawn on a torus, with the six data qubits of one X check (toric layout of Bravyi et al.)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D

from simulate.bb import BB_CODES

code = BB_CODES["bb72"]
LM = code.l * code.m
N = 12                                  # sites per direction: 12 x 12 = 72 data qubits + 72 checks
R_MAJOR, R_MINOR = 1.0, 0.44
ELEVATION = np.radians(37)
DATA, X_CHECK, Z_CHECK = "#2B3A4A", "#E07B39", "#1F77B4"
NEAR, FAR = "#0B8F7F", "#B0306A"
VIEW = np.array([0, -np.cos(ELEVATION), np.sin(ELEVATION)])       # from the torus to the viewer


# ---- toric layout: each check sits in the middle of four of its data qubits
def layout():
    i, j = np.divmod(np.arange(LM), code.m)
    x_checks = np.stack([2 * i, 2 * j], axis=1)
    left = np.stack([2 * i, 2 * j - 3], axis=1)
    right = np.stack([2 * i - 3, 2 * j], axis=1)
    z_checks = np.stack([2 * i - 3, 2 * j - 3], axis=1)
    return np.concatenate([left, right]) % N, np.concatenate([x_checks, z_checks]) % N


def offset(a, b):
    """Shortest step from a to b on the torus, in sites."""
    return (np.asarray(b) - a + N // 2) % N - N // 2


data, checks = layout()
assert len({tuple(p) for p in np.concatenate([data, checks])}) == N * N
for c, row in enumerate(code.tanner):
    steps = [np.abs(offset(checks[c], data[q])).sum() for q in np.flatnonzero(row)]
    assert sorted(steps)[:4] == [1, 1, 1, 1] and len(steps) == 6


# ---- torus
TURN = np.array([0.0, -0.2])            # turns the tube, so that all six qubits face the viewer


def torus(sites, lift=0.0):
    """3D position of the sites (u around the torus, v around the tube), and the outward normal."""
    u, v = np.moveaxis((np.asarray(sites, dtype=float) * (1, -1) + TURN) * 2 * np.pi / N, -1, 0)
    u = u - np.pi / 2                   # u = 0 is in front
    normal = np.stack([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], axis=-1)
    centre = np.stack([np.cos(u), np.sin(u), 0 * u], axis=-1) * R_MAJOR
    return centre + (R_MINOR + lift) * normal, normal


def project(points):
    return np.stack([points[..., 0], points[..., 1] * np.sin(ELEVATION) + points[..., 2] * np.cos(ELEVATION)], axis=-1)


def visible(sites):
    """True where no part of the torus lies between the site and the viewer."""
    points, _ = torus(sites, lift=0.015)
    ray = points[..., None, :] + np.linspace(0, 4, 800)[:, None] * VIEW
    inside = (np.hypot(ray[..., 0], ray[..., 1]) - R_MAJOR) ** 2 + ray[..., 2] ** 2 < R_MINOR**2
    return ~inside.any(axis=-1)


fig, ax = plt.subplots(figsize=(3.4, 2.75))
ax.set_aspect("equal")
ax.axis("off")

# surface, painted from back to front
grid = np.linspace(0, N, 181)
quads = np.array([[(a, b), (c, b), (c, d), (a, d)] for a, c in zip(grid, grid[1:]) for b, d in zip(grid, grid[1:])])
points, normals = torus(quads)
light = np.array([-0.35, -0.45, 0.82])
shade = 0.80 + 0.17 * np.clip(normals.mean(axis=1) @ light, -0.6, 1)
order = np.argsort(points.mean(axis=1) @ VIEW)
colors = np.repeat(shade[order, None], 3, axis=1)
ax.add_collection(PolyCollection(project(points)[order], facecolors=colors, edgecolors=colors, linewidths=0.3, zorder=1))


def path(start, step, bend=(0, 0), lift=0.012, **style):
    """Line along the surface, bent to pass between the sites; the parts behind the torus are left out."""
    t = np.linspace(0, 1, 160)[:, None]
    sites = np.asarray(start) + t * np.asarray(step) + np.sin(np.pi * t) * np.asarray(bend)
    xy = project(torus(sites, lift)[0])
    xy[~visible(sites)] = np.nan
    ax.plot(*xy.T, solid_capstyle="round", **style)


for k in range(N):                      # lattice
    path((k, 0), (0, N), color="white", linewidth=0.5, zorder=2)
    path((0, k), (N, 0), color="white", linewidth=0.5, zorder=2)

# one X check at the front, and its six data qubits
chosen = next(c for c in range(LM) if tuple(checks[c]) == (0, 0))
for q in np.flatnonzero(code.tanner[chosen]):
    step = offset(checks[chosen], data[q])
    if abs(step[0]) == N // 2:
        step[0] = N // 2                # both ways around are as short: go right, away from the other line
    if np.abs(step).sum() == 1:
        path(checks[chosen], step, color=NEAR, linewidth=2, zorder=5)
    else:
        path(checks[chosen], step, bend=(-0.4, -1.6) if step[0] == N // 2 else (0.2, -0.1), color=FAR, linewidth=1.8, zorder=4)

partners = np.flatnonzero(code.tanner[chosen])
for sites, color, marker, size in ((data, DATA, "o", 14), (checks[:LM], X_CHECK, "s", 16), (checks[LM:], Z_CHECK, "D", 13)):
    seen = visible(sites)
    ax.scatter(*project(torus(sites[seen])[0]).T, s=size, color=color, marker=marker, edgecolors="white", linewidths=0.5, zorder=6)
assert visible(data[partners]).all()
ax.scatter(*project(torus(data[partners])[0]).T, s=34, color=DATA, edgecolors="white", linewidths=0.8, zorder=8)
ax.scatter(*project(torus(checks[chosen])[0]), s=46, color=X_CHECK, marker="s", edgecolors="white", linewidths=1, zorder=9)

ax.autoscale_view()
handles = [
    Line2D([], [], color=DATA, marker="o", linestyle="", markersize=4.5, label="data qubit"),
    Line2D([], [], color=X_CHECK, marker="s", linestyle="", markersize=4.5, label="X check"),
    Line2D([], [], color=Z_CHECK, marker="D", linestyle="", markersize=4.2, label="Z check"),
    Line2D([], [], color=NEAR, linewidth=2, label="4 neighbours"),
    Line2D([], [], color=FAR, linewidth=1.8, label="2 distant qubits"),
]
style = dict(loc="lower center", frameon=False, fontsize=8, columnspacing=1.4)
fig.legend(handles=handles[:3], bbox_to_anchor=(0.5, 0.085), ncols=3, handletextpad=0.2, **style)
fig.legend(handles=handles[3:], bbox_to_anchor=(0.5, 0.0), ncols=2, handlelength=1.4, handletextpad=0.5, **style)
fig.subplots_adjust(left=0, right=1, top=1, bottom=0.2)
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/bb72.png", dpi=400)