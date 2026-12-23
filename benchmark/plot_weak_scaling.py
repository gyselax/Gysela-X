# SPDX-License-Identifier: MIT
"""
Plot the weak scaling measured with iops_scaling_timers.yaml.

Usage: python plot_weak_scaling.py results.csv
"""

import sys

import matplotlib.pyplot as plt
import pandas as pd

# Timer: (label, colour), from the bottom to the top of the bars
TIMERS = {
    "advection_coeffs": ("Advection coeffs", "#257de0"),
    "advection_1d": ("Advection 1D", "#f47230"),
    "advection_2d": ("Advection 2D", "#00b894"),
    "mpi_transpose": ("MPI transpose", "#f2a600"),
    "qn_rhs": ("QN RHS", "#ee7fac"),
    "qn_solver": ("QN solver", "#008a17"),
    "other": ("Other", "#9c9c9c"),
    "diagnostics": ("Diagnostics and I/O", "#6a4ce2"),
}

# Mean time of the successful weak scaling runs for each number of nodes
results = pd.read_csv(sys.argv[1])
results = results[results["vars.scaling"] == "weak"].dropna(subset=["metrics.timestepper"])
times = results.groupby("vars.nodes").mean(numeric_only=True).filter(like="metrics.")
times.columns = times.columns.str.removeprefix("metrics.")

# The timestepper includes all the timers except the diagnostics
steps = [name for name in TIMERS if name not in ("other", "diagnostics")]
times["other"] = times["timestepper"] - times[steps].sum(axis=1)
total = times["timestepper"] + times["diagnostics"]
nodes = times.index.astype(str)

fig, (ax_time, ax_eff) = plt.subplots(2, 1, sharex=True, figsize=(9, 7), layout="constrained")

# Time spent in each part of the code
bottom = 0
for name, (label, colour) in TIMERS.items():
    ax_time.bar(nodes, times[name], bottom=bottom, width=0.6, label=label, color=colour, edgecolor="white")
    bottom = bottom + times[name]
ax_time.set_title("Gysela-Tokamak weak scaling")
ax_time.set_ylabel("Time (s)")
handles, labels = ax_time.get_legend_handles_labels()
ax_time.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)

# Weak efficiency: time on the smallest number of nodes / time on N nodes
for time, label, colour in [
    (times["timestepper"], "Without diagnostics and I/O", "#257de0"),
    (total, "Total", "black"),
]:
    ax_eff.plot(nodes, time.iloc[0] / time, "o-", label=label, color=colour)
for name, (label, colour) in TIMERS.items():
    if name != "other":
        ax_eff.plot(nodes, times[name].iloc[0] / times[name], "o:", label=label, color=colour)
ax_eff.axhline(1, color="grey", linewidth=0.8, linestyle="--")
ax_eff.set_ylim(bottom=0)
ax_eff.set_xlabel("Number of nodes (8 MPI ranks per node)")
ax_eff.set_ylabel("Weak efficiency")
ax_eff.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)

for ax in (ax_time, ax_eff):
    ax.spines[["top", "right"]].set_visible(False)

fig.savefig("weak_scaling.png", dpi=200)
print("Figure saved in weak_scaling.png")
