"""Plot helpers shared by the Gysela-X++ flux-surface diagnostics.

Colours: navy and crimson first (then green, ochre, ...); every curve also has
its own line style and markers, so overlapping curves stay distinguishable.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#2A5CAA", "#C0233A", "#2E8B57", "#B8860B", "#7A1B6B", "#555555"]
STYLES = [dict(ls="-", lw=2.0),
          dict(ls="--", lw=2.0, marker="o", mfc="none", markevery=6),
          dict(ls="-.", lw=1.8, marker="s", mfc="none", markevery=7),
          dict(ls=":", lw=2.2),
          dict(ls=(0, (5, 1, 1, 1)), lw=1.8)]


def style(i):
    return dict(color=COLORS[i % len(COLORS)], **STYLES[i % len(STYLES)])


def panel_grid(n, ncol=4, w=4.2, h=3.3):
    ncol = min(ncol, max(n, 1))
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow + 0.6), squeeze=False)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    return fig, list(axes.flat)[:n]


def finish(ax, xlabel, title=None, right=None, legend=True):
    ax.set_xlabel(xlabel, fontsize=8)
    if title:
        ax.set_title(title, loc="left", fontsize=9)
    if right:
        ax.set_title(right, loc="right", fontsize=7.5, color="#6B7280")
    ax.tick_params(labelsize=7.5)
    ax.grid(alpha=0.3)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7)


def save(fig, output_dir, name, suptitle=None):
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    height = fig.get_size_inches()[1]
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / height) if suptitle else (0, 0, 1, 1))
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, name)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("Figure saved: " + path)
    return path


def radial_axis(rho, minor_radius=None):
    """x values and label: tor1, or tor1/minor_radius."""
    rho = np.asarray(rho)
    return (rho / minor_radius, "tor1 / a") if minor_radius else (rho, "tor1")
