# SPDX-License-Identifier: MIT

"""
Created on 2024-01-04

 Contains functions to initialise the distribution function

@author: P. Donnel & V. Grandgirard
"""

import time

import numexpr as ne
import numpy as np
import xarray as xr


# Construct a Maxwellian distribution function
def Maxwellian_func(N_loc, Upar_loc, T_loc, B_loc, vpar_loc, mu_loc):
    """
    Construct a Maxellian distribution function
    """

    # Compute  Energy = (0.5 * (vpar_loc - Upar_loc)**2 + mu_loc * B_loc) / T_loc in a vectorize way
    Energy = np.add.outer(0.5 * (vpar_loc - Upar_loc) ** 2, mu_loc * B_loc) / T_loc

    return N_loc * (1.0 / (2.0 * np.pi * T_loc)) ** 1.5 * np.exp(-Energy)


def compute_maxwellian_np(n_np, t_np, upar_np, b_norm_np, vpar_np, mu_np):  # pylint: disable=unused-variable
    """
    Compute the 3D Maxwellian distribution function using NumPy.

    Args:
        n_np : float or ndarray
        t_p : float or ndarray
        upar_np : float or ndarray
        b_norm_np : float or ndarray
        vpar_np : float or ndarray
        mu_np : float or ndarray

    Returns:
        ndarray: The value of the Maxwellian distribution at the given coordinates.
    """
    energy = 0.5 * (vpar_np - upar_np) ** 2 + mu_np * b_norm_np
    norm = n_np / (2.0 * np.pi * t_np) ** 1.5
    return norm * np.exp(-energy / t_np)


def compute_maxwellian_np_numexpr(n_np, t_np, upar_np, b_norm_np, vpar_np, mu_np):
    """
    Compute the 3D Maxwellian distribution function using NumExpr for acceleration.

    This version performs the same calculation as `compute_maxwellian_np` but
    utilises NumExpr to avoid intermediate array allocations and leverage
    multi-threading, making it faster for large datasets.

    Args:
        n_np, t_np, upar_np, b_norm_np, vpar_np, mu_np : float or ndarray
            See `compute_maxwellian_np` for parameter descriptions.

    Returns:
        ndarray: The value of the Maxwellian distribution at the given coordinates.
    """
    pi = np.pi  # noqa: F841 # pylint: disable=unused-variable
    return ne.evaluate(
        "n_np / (2.0 * pi * t_np)**1.5 * exp(-(0.5 * (vpar_np - upar_np)**2 + mu_np * b_norm_np) / t_np)"
    )


def init_distribution_function(ds_initconfig, ds_fluidmoments, chunks):
    """
    Initialise the distribution function as a Maxwellian + a perturbation using dask.
    """

    start_time = time.time()

    def _ensure_chunked(da_obj):
        """
        Rechunk a DataArray to match a target specification. Filters the
        global chunks dictionary to include only dimensions present
        in the input object.

        Args:
            da_obj (xarray.DataArray): DataArray to be rechunked

        Returns:
            xarray.DataArray: The rechunked dask-backed DataArray

        Notes:
            This is a performance optimisation. By aligning the chunking of all
            input components (density, temperature, etc.) before performing
            arithmetic, we ensure the Dask task graph is 'embarrassingly parallel.'
            This avoids expensive data rechunking during the computationally
            intensive write-to-disk step.
        """
        relevant_chunks = {k: v for k, v in chunks.items() if k in da_obj.dims}
        return da_obj.chunk(relevant_chunks)

    density = _ensure_chunked(ds_fluidmoments["density_equil"] + ds_fluidmoments["density_fluct"])
    temp = _ensure_chunked(ds_fluidmoments["temperature_equil"])
    Upar = _ensure_chunked(ds_fluidmoments["Upar_equil"])
    B_norm = _ensure_chunked(ds_initconfig["B_norm"])
    vpar = _ensure_chunked(ds_initconfig["vpar"])
    mu = _ensure_chunked(ds_initconfig["mu"])

    fdistribu = xr.apply_ufunc(
        compute_maxwellian_np_numexpr,
        density,
        temp,
        Upar,
        B_norm,
        vpar,
        mu,
        dask="parallelized",
        output_dtypes=[density.dtype],
    )

    # 2D (tor1, tor2) or 3D (tor1, tor2, tor3) toroidal coordinates
    is_3d = "tor3" in ds_initconfig.sizes
    if is_3d:
        fdistribu_dims = ["species", "tor3", "tor1", "tor2", "vpar", "mu"]
    else:
        fdistribu_dims = ["species", "tor1", "tor2", "vpar", "mu"]

    fdistribu = fdistribu.transpose(*fdistribu_dims)

    fdistribu = _ensure_chunked(fdistribu)

    ds_fdistribu = xr.Dataset(
        coords={c: ds_initconfig.coords[c] for c in fdistribu_dims if c in ds_initconfig.coords},
        data_vars={
            "fdistribu": fdistribu,
            "time_fdistribu": ((), 0.0),
            "iter_glob": ((), np.int64(0)),
            "id_run": ((), np.int64(0)),
            "iter_fdistribu": ((), np.int64(0)),
        },
    )

    final_time = time.time()
    print(f"--> Total time to initialise the distribution function's task graph is : {final_time - start_time} s")

    return ds_fdistribu
