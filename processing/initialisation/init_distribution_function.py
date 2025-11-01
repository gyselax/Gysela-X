# SPDX-License-Identifier: MIT

"""
Created on 2024-01-04

 Contains functions to initialise the distribution function

@author: P. Donnel & V. Grandgirard
"""

import time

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


def init_Maxwellian(ds_initconfig, ds_fluidmoments, da_density_fluct):
    """
    Initialise the distribution function as a Maxwellian + a perturbation
    """

    start_time = time.time()
    toroidal_coords = {coord: ds_initconfig.coords[coord] for coord in ds_initconfig.coords if coord.startswith("tor")}
    shape_fdistribu = (
        ds_initconfig.sizes["species"],
        ds_initconfig.sizes["tor1"],
        ds_initconfig.sizes["tor2"],
        ds_initconfig.sizes["vpar"],
        ds_initconfig.sizes["mu"],
    )
    ds_fdistribu = xr.Dataset(
        coords=toroidal_coords,
        data_vars={
            "time_fdistribu": ((), 0.0),
            "fdistribu_sptor2Dv2D": (["species", "tor1", "tor2", "vpar", "mu"], np.zeros(shape_fdistribu, dtype=float)),
        },
    )

    N_sptor2D = ds_fluidmoments["density_sptor2D"] + da_density_fluct.data
    ds_fluidmoments["density_sptor2D"] = N_sptor2D
    T_sptor2D = ds_fluidmoments["temperature_sptor2D"]
    Upar_sptor2D = ds_fluidmoments["Upar_sptor2D"]
    B_norm = ds_initconfig["B_norm"]

    # Align arrays for broadcasting
    vpar_expanded = ds_initconfig["vpar"].broadcast_like(ds_fdistribu)
    mu_expanded = ds_initconfig["mu"].broadcast_like(ds_fdistribu)
    Upar_expanded = Upar_sptor2D.broadcast_like(ds_fdistribu)
    B_norm_expanded = B_norm.broadcast_like(ds_fdistribu)

    # Calculate energy = ((vpar - Upar)**2 + (2* mu * B_norm / ms)) / 2 vTs**2 with vTs = sqrt(Ts/ms)
    energy = 0.5 * (vpar_expanded - Upar_expanded) ** 2 + mu_expanded * B_norm_expanded

    # Initialise the distribution function as a Maxwellian
    #  f = ns * / ( sqrt(2* pi) * vTs)**3 with vTs = sqrt(Ts/ms)
    ds_fdistribu["fdistribu_sptor2Dv2D"] = (N_sptor2D / (2 * np.pi * T_sptor2D) ** 1.5).broadcast_like(
        ds_fdistribu
    ) * np.exp(-energy)

    final_time = time.time()
    print(f"--> Total time to initialise the distribution function is : {final_time - start_time} s")

    return ds_fdistribu
