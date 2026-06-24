"""Reduce a phi axis to a single representative value: mean, first, or
a fixed random index."""

import numpy as np


def reduce_phi(array, axis, mode, phi_index=None):
    """mode: 'mean' | 'first' | 'index' | 'none'.
    'index' requires phi_index."""
    if mode == "none":
        return array
    if mode == "mean":
        return array.mean(axis=axis)
    if mode == "first":
        return np.take(array, 0, axis=axis)
    if mode == "index":
        if phi_index is None:
            raise ValueError("phi_index required for mode='index'")
        return np.take(array, phi_index, axis=axis)
    raise ValueError(f"Unknown phi reduction mode: {mode}")
