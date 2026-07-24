# SPDX-License-Identifier: MIT

"""
Created on 2025-07-18

 Contains functions to initialise the electric potential

@author: P. Donnel
"""

import time

import numpy as np
import xarray as xr
import yaml
from yaml.loader import SafeLoader

# Construct the perturbation for the test of the dynamic of Geodesic Acoustic Modes


def init_cos(radial_mode_number, rho_loc):
    """
    Phi = 1 - cos(phase) with
    phase = (radial_mode_number + 1) * 2 * pi * rho with rho = r/a
    """
    phase = (radial_mode_number + 1) * 2.0 * np.pi * rho_loc

    return 1.0 - np.cos(phase)


def compute_perpendicular_gradient(da_potential, ds_magnetconf):
    """
    Compute the perpendicular gradient of the potential
     V_tor1 = g_tor1tor1*dphi_dtor1 + g_tor1tor2*dphi_dtor2
     V_tor2 = g_tor1tor2*dphi_dtor1 + g_tor2tor2*dphi_dtor2
    """

    dphi_dtor1 = da_potential.differentiate("tor1")
    dphi_dtor2 = da_potential.differentiate("tor2")
    g_tor1tor1 = ds_magnetconf.ContravariantMetricTensor_11
    g_tor1tor2 = ds_magnetconf.ContravariantMetricTensor_12
    g_tor2tor2 = ds_magnetconf.ContravariantMetricTensor_22

    da_V_tor1 = g_tor1tor1 * dphi_dtor1 + g_tor1tor2 * dphi_dtor2
    da_V_tor2 = g_tor1tor2 * dphi_dtor1 + g_tor2tor2 * dphi_dtor2

    return da_V_tor1, da_V_tor2


def compute_curl(da_V_tor1, da_V_tor2, ds_magnetconf):
    """
    Compute the curl of a vector V = V_tor1 * e_1 + V_tor2 * e_2
     curl (V) = (1/Jacobian) * d_tor1(Jacobian * V_tor1) +
              (1/Jacobian) * d_tor2(Jacobian * V_tor2)
    """

    Covariant_matrix = ds_magnetconf.CovariantMetricTensor
    det_Cov = xr.apply_ufunc(
        np.linalg.det,
        Covariant_matrix,
        input_core_dims=[["metric1", "metric2"]],
        output_core_dims=[[]],
        vectorize=False,
        exclude_dims={"metric1", "metric2"},
        dask="parallelized",
        output_dtypes=[float],
    )

    Jacobian = np.sqrt(np.abs(det_Cov))

    Xtor1 = Jacobian * da_V_tor1
    d_Xtor1_dtor1 = Xtor1.differentiate("tor1")

    Xtor2 = Jacobian * da_V_tor2
    d_Xtor2_dtor2 = Xtor2.differentiate("tor2")

    da_curl_V = (1 / Jacobian) * (d_Xtor1_dtor1 + d_Xtor2_dtor2)

    return da_curl_V


def perturbation_initialisation(ds_magnetconf, ds_poloidalCSprofiles, inputYAMLfile):
    """
    Compute the initial perturbation
    """

    start_time = time.time()

    # Extract the inputs from the field 'Electric_perturbation'
    with open(inputYAMLfile, encoding="utf-8") as f:
        d_input = yaml.load(f, Loader=SafeLoader)
        dic_phi = d_input["Electric_perturbation"]

        amplitude = dic_phi["amplitude"]
        radial_mode_number = dic_phi["radial_mode_number"]

    tor1 = ds_magnetconf["tor1"]
    rho = tor1 / tor1[-1]

    potential_radial = 0.5 * amplitude * init_cos(radial_mode_number, rho)

    # Check if tor3 exists in the dataset
    has_tor3 = "tor3" in ds_magnetconf.coords
    if has_tor3:
        dims_potential = ["tor1", "tor2", "tor3"]
    else:
        dims_potential = ["tor1", "tor2"]
    toroidal_coords = {coord: ds_magnetconf.coords[coord] for coord in ds_magnetconf.coords if coord in dims_potential}
    shape_potential = tuple(ds_magnetconf.sizes[d] for d in dims_potential)

    da_potential = xr.DataArray(
        data=np.zeros(shape_potential, dtype=float), dims=dims_potential, coords=toroidal_coords
    )

    # Initialise the electric potential
    # For 3D: broadcast the radial profile along tor2 and tor3 (constant in both directions)
    # For 2D: broadcast along tor2 (constant in tor2 direction)
    if has_tor3:
        # Create a 3D array by broadcasting the 1D radial profile
        potential_3d = potential_radial.values[:, np.newaxis, np.newaxis]
        da_potential.data = np.broadcast_to(potential_3d, shape_potential)
    else:
        da_potential.data = potential_radial.broadcast_like(da_potential)

    final_time = time.time()
    print(f"--> Total time to initialise the electric potential : {final_time - start_time} s")

    # Compute the self consistent fluctuation of charge separation by computing the direct solution
    # of the quasi-neutrality equation
    # rho_fluctuation = curl ( alpha grad(ds_potential))
    # where alpha = sum_i m_i n_i^axi / B^2 with n_i^axi the axisymmetric component of the density
    da_V_tor1, da_V_tor2 = compute_perpendicular_gradient(da_potential, ds_magnetconf)

    # Computes alpha while assuming 1 index corresponds to ions (with 2 species).
    # TODO: makes it a sum on all ion species, i.e. sum on species other than electrons
    B_norm = ds_magnetconf.B_norm
    density = ds_poloidalCSprofiles.density_equil.isel(species=1)
    mass = ds_magnetconf.masses.isel(species=1)
    alpha = mass * density / B_norm**2

    da_rho_fluctuation = -compute_curl(alpha * da_V_tor1, alpha * da_V_tor2, ds_magnetconf)
    # Modify the rho fluctuation on the magnetic axis
    if tor1[0] == 0.0:
        da_rho_fluctuation.loc[0, ...] = 0

    # Build density fluctuation array with appropriate dimensions
    dims_density_fluct = ["species", *dims_potential]
    nspecies = ds_poloidalCSprofiles.sizes["species"]
    shape_density_fluct = (nspecies, *tuple(ds_magnetconf.sizes[d] for d in dims_potential))
    coords_density_fluct = {"species": ds_poloidalCSprofiles.coords["species"], **toroidal_coords}

    da_density_fluct = xr.DataArray(
        data=np.zeros(shape_density_fluct, dtype=float), dims=dims_density_fluct, coords=coords_density_fluct
    )

    # Assign the charge fluctuation to the ion species (index 1)
    # The da_rho_fluctuation will have the same dimensions as da_potential
    # (either 2D or 3D depending on has_tor3)
    da_density_fluct[1, ...] = da_rho_fluctuation.data

    return da_potential, da_density_fluct
