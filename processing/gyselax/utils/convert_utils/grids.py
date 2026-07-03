"""Map f90 grids (rg, thetag, ...) to new tor1/tor2/vpar/mu grids.

tor1 = rg / minor_radius. tor2 = thetag
"""

import numpy as np


def fdistribu_grids(rg, thetag, vparg, mug, minor_radius, *, phig=None):
    """Return grids describing fdistribu as numpy arrays.

    `phig` is optional: pass it only when the full (non-reduced) phi axis
    is needed (phi_mode == 'none')
    """
    grid = {
        "tor1": np.asarray(rg, dtype=float) / minor_radius,
        "tor2": np.asarray(thetag, dtype=float)[:-1],
        "vpar": np.asarray(vparg, dtype=float),
        "mu": np.asarray(mug, dtype=float),
    }
    if phig is not None:
        grid["tor3"] = np.asarray(phig, dtype=float)[:-1]
    return grid


def diag_grids(rg, thetag, minor_radius, *, phig=None):
    """Return grids describing other quantities as numpy arrays."""
    grid = {
        "tor1": np.asarray(rg, dtype=float) / minor_radius,
        "tor2": np.asarray(thetag, dtype=float)[:-1],
    }
    if phig is not None:
        grid["tor3"] = np.asarray(phig, dtype=float)[:-1]
    return grid
