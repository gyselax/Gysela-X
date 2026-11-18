"""Write GyselaX_d<NNNNN>.nc: density, temperature, parallel_momentum, electrostatic_potential."""

import netCDF4 as nc
import numpy as np

from gyselax.utils.convert_utils import grids, sources
from gyselax.utils.convert_utils.reduction import reduce_phi

PHI_AXIS = 0  # source arrays are (phi, theta, r)


def _to_tor_dims(arr_phi_theta_r, phi_mode, phi_index):
    """Optionally reduce the phi axis and transpose to (..., tor1, tor2[, tor3]).

    phi_mode='none':  keeps phi  -> output shape (tor1, tor2, tor3)
    otherwise:        collapses phi -> output shape (tor1, tor2)
    """
    reduced = reduce_phi(arr_phi_theta_r, PHI_AXIS, phi_mode, phi_index)
    if phi_mode == "none":
        return np.transpose(reduced[:-1, :-1, :], (2, 1, 0))
    else:
        return reduced[:-1, :].T


def _field_dims(phi_mode):
    """Return the NetCDF dimension tuple for a per-species spatial field."""
    if phi_mode == "none":
        return ("species", "tor1", "tor2", "tor3")
    return ("species", "tor1", "tor2")


def _potential_dims(phi_mode):
    """Return the NetCDF dimension tuple for the electrostatic potential."""
    if phi_mode == "none":
        return ("tor1", "tor2", "tor3")
    return ("tor1", "tor2")


def build_diag_dataset(
    species_dirs,
    minor_radius,
    time_diag,
    moment_files,
    phi3d_path,
    out_path,
    phi_mode="mean",
    phi_index=None,
    *,
    progress=print,
):
    """Reconstructs GyselaX_d<NNNNN>.nc from moment3D and Phi3D, and writes out the diagnostic files."""
    n_species = len(species_dirs)
    ref, rg, thetag, _, phig = sources.read_3d_field(moment_files[0]["n_GC_3D"], "n_GC_3D")
    grid = grids.diag_grids(rg, thetag, phig=phig if phi_mode == "none" else None)

    ref_converted = _to_tor_dims(ref, phi_mode, phi_index)
    spatial_shape = ref_converted.shape  # (tor1, tor2) or (tor1, tor2, tor3)

    density = np.empty((n_species,) + spatial_shape)
    temperature = np.empty_like(density)
    upar = np.empty_like(density)

    for s, files in enumerate(moment_files):
        n, *_ = sources.read_3d_field(files["n_GC_3D"], "n_GC_3D")
        V, *_ = sources.read_3d_field(files["V_GC_3D"], "V_GC_3D")
        Ppar, *_ = sources.read_3d_field(files["Ppar_GC_3D"], "Ppar_GC_3D")
        Pperp, *_ = sources.read_3d_field(files["Pperp_GC_3D"], "Pperp_GC_3D")
        T = sources.compute_temperature(Ppar, Pperp, n)
        density[s] = _to_tor_dims(n, phi_mode, phi_index)
        temperature[s] = _to_tor_dims(T, phi_mode, phi_index)
        upar[s] = _to_tor_dims(V, phi_mode, phi_index)

    phi_data, *_ = sources.read_3d_field(phi3d_path, "Phi_3D")
    potential = _to_tor_dims(phi_data, phi_mode, phi_index)

    with nc.Dataset(out_path, "w", format="NETCDF4") as ds:
        ds.createDimension("tor1", grid["tor1"].size)
        ds.createDimension("tor2", grid["tor2"].size)
        ds.createDimension("species", n_species)
        if phi_mode == "none":
            ds.createDimension("tor3", grid["tor3"].size)
            ds.createVariable("tor3", "f8", ("tor3",))[:] = grid["tor3"]

        ds.createVariable("tor1", "f8", ("tor1",))[:] = grid["tor1"]
        ds.createVariable("tor2", "f8", ("tor2",))[:] = grid["tor2"]
        ds.createVariable("species", "i8", ("species",))[:] = np.arange(n_species)
        ds.createVariable("time_diag", "f8")[...] = time_diag

        sp_dims = _field_dims(phi_mode)
        pot_dims = _potential_dims(phi_mode)
        ds.createVariable("density", "f8", sp_dims)[:] = density
        ds.createVariable("temperature", "f8", sp_dims)[:] = temperature
        ds.createVariable("parallel_momentum", "f8", sp_dims)[:] = upar
        ds.createVariable("electrostatic_potential", "f8", pot_dims)[:] = potential
        ds.phi_reduction = phi_mode
        ds.source = "moment3D+Phi3D"

    progress(f"  wrote {out_path}")


def build_diag_dataset_fallback(
    species_dirs, minor_radius, time_diag, rprof_files, phi2d_path, thetag, out_path, phi_mode="mean", *, progress=print
):
    """Fallback for runs without moment3D/Phi3D:
    density/temperature from rprof_GC (1D FSA profiles, no phi/theta dependence).
    electrostatic_potential from Phi2D.
    parallel_momentum is NOT available from this source and is omitted.

    Note: phi_mode='none' is not supported here because rprof_GC carries no
    phi information.  The mode is silently treated as 'mean' (same result
    since the data is already phi-averaged).
    """
    if phi_mode == "none":
        print("WARNING: switching to phi_mode == 'mean' (rprof_GC has no phi axis)")
        phi_mode = "mean"  # rprof_GC has no phi axis to preserve

    n_species = len(species_dirs)
    _, _, _, rg0 = sources.read_rprof_gc(rprof_files[0])
    n1 = rg0.size

    phi_data, thetag = sources.read_phi2d(phi2d_path, phi_mode, thetag)
    grid = grids.diag_grids(rg0, thetag)
    n2 = grid["tor2"].size

    if phi_data.shape[1] != n1:
        raise ValueError(
            f"rprof_GC rg size {n1} != Phi2D r-axis size {phi_data.shape[1]}; " "refusing to combine mismatched grids"
        )
    tor1 = rg0

    density = np.empty((n_species, n1, n2))
    temperature = np.empty_like(density)
    for s, path in enumerate(rprof_files):
        dens, Ppar, Pperp, _ = sources.read_rprof_gc(path)
        T = sources.compute_temperature(Ppar, Pperp, dens)
        density[s] = np.broadcast_to(dens[:, None], (n1, n2))
        temperature[s] = np.broadcast_to(T[:, None], (n1, n2))

    potential = phi_data[:-1, :].T

    with nc.Dataset(out_path, "w", format="NETCDF4") as ds:
        ds.createDimension("tor1", n1)
        ds.createDimension("tor2", n2)
        ds.createDimension("species", n_species)
        ds.createVariable("tor1", "f8", ("tor1",))[:] = tor1
        ds.createVariable("tor2", "f8", ("tor2",))[:] = grid["tor2"]
        ds.createVariable("species", "i8", ("species",))[:] = np.arange(n_species)
        ds.createVariable("time_diag", "f8")[...] = time_diag
        ds.createVariable("density", "f8", ("species", "tor1", "tor2"))[:] = density
        ds.createVariable("temperature", "f8", ("species", "tor1", "tor2"))[:] = temperature
        ds.createVariable("electrostatic_potential", "f8", ("tor1", "tor2"))[:] = potential
        ds.phi_reduction = phi_mode

    progress(f"  wrote {out_path} (fallback source, no parallel_momentum)")
