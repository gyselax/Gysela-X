"""
Discover and time-match moment3D / Phi3D diagnostic files.
"""

import os
import glob

import h5py
import numpy as np


def _time_diag(path):
    """Read and return the scalar time_diag value from an HDF5 diagnostic file."""
    with h5py.File(path, "r") as f:
        return float(np.asarray(f["time_diag"][()]).reshape(-1)[0])


def _index(species_dir, subfolder, pattern):
    """Return a {time: path} dict for all files matching *pattern* under *species_dir/subfolder*."""
    out = {}
    for p in sorted(glob.glob(os.path.join(species_dir, subfolder, pattern))):
        out[_time_diag(p)] = p
    return out


def index_moment3d(species_dir):
    """Return ({time: {field: path}}, {time: [missing fields]})."""
    fields = ["n_GC_3D", "V_GC_3D", "Ppar_GC_3D", "Pperp_GC_3D"]
    per_field = {f: _index(species_dir, "moment3D", f"{f}_d*.h5") for f in fields}
    times = [set(d) for d in per_field.values()]
    common = set.intersection(*times) if times else set()
    union = set.union(*times) if times else set()
    missing = {t: [f for f in fields if t not in per_field[f]] for t in sorted(union - common)}
    by_time = {t: {f: per_field[f][t] for f in fields} for t in sorted(common)}
    return by_time, missing


def index_phi3d(species_dir):
    """Return a {time: path} dict for all Phi3D files under *species_dir*."""
    return _index(species_dir, "Phi3D", "Phi_3D_d*.h5")


def index_phi2d(species_dir):
    """Return a {time: path} dict for all Phi2D files under *species_dir*."""
    return _index(species_dir, "Phi2D", "Phi2D_d*.h5")


def index_rprof_gc(species_dir):
    """Return a {time: path} dict for all rprof_GC files under *species_dir*."""
    return _index(species_dir, "rprof", "rprof_GC_d*.h5")


def read_phi2d(path, phi_mode, thetag):
    """
    Fallback electrostatic_potential source (no Phi3D saved).
    Returns (data, thetag) with data axis order (theta, r).
    """
    if phi_mode == "random":
        raise ValueError("phi_mode='random' has no Phi2D equivalent (Phirth uses a fixed, simulation-chosen phi index)")
    field = "Phirth_n0" if phi_mode == "mean" else "Phirth"
    with h5py.File(path, "r") as f:
        return f[field][()], thetag


def read_rprof_gc(path):
    """Fallback density/temperature source (1D flux-surface-averaged
    profiles, no theta dependence -- broadcast across tor2 when used).
    Returns (dens, Ppar, Pperp, rg), each 1D of size Nr+1.
    """
    with h5py.File(path, "r") as f:
        return (f["densGC_FSavg"][()], f["pressGC_par_FSavg"][()], f["pressGC_perp_FSavg"][()], f["rg"][()])


def read_3d_field(path, dataset):
    """Returns (data, rg, thetag, R0); data axis order (phi, theta, r)."""
    with h5py.File(path, "r") as f:
        return (f[dataset][()], f["rg"][()], f["thetag"][()], float(np.asarray(f["R0"][()]).reshape(-1)[0]))


def compute_temperature(Ppar, Pperp, n, eps=1e-300):
    """T = (Ppar + 2*Pperp) / (3*n); returns 0 where n is ~0."""
    n_safe = np.where(np.abs(n) < eps, eps, n)
    return np.where(np.abs(n) < eps, 0.0, (Ppar + 2 * Pperp) / (3 * n_safe))
