# SPDX-License-Identifier: MIT

"""
Contains functions to initialise the krook profile

@author: V. Grandgirard
"""

import numpy as np
import xarray as xr
import yaml
from yaml.loader import SafeLoader


def init_analytical_krook_bc_profile(rho_values, rho_centre, width):
    """
    Compute the boundary condition profile as Krook_bc(tor1,tor2,tor3) = Krook_bc_radial(tor1)
     with the normalised radiale profile
        Krook_bc_radiale(rho) = 1. - 0.5 * (1. - tanh((rho - rho_centre) / width));
    where rho_centre and width are read from the input file

    Args:
        rho_values: array of radial coordinate values
        rho_centre: centre of the tanh transition
        width: width of the tanh transition

    Returns:
        array: radial profile values
    """
    rho_min = np.min(rho_values)
    rho_max = np.max(rho_values)

    if not (rho_min <= rho_centre <= rho_max):
        raise ValueError(f"rho_centre ({rho_centre}) must be between rho_min ({rho_min}) and rho_max ({rho_max})")

    bc_profile_radial = 1.0 - 0.5 * (1.0 - np.tanh((rho_values - rho_centre) / width))
    return bc_profile_radial


def compute_krook_profiles(ds_species_info, ds_geometry, inputYAMLfile):
    """
    Compute ds_krook_profiles dataset containing different krook profiles:
      - bc_krook_profile: boundary condition Krook profile
    Rk: For now it only initialised the bc_krook_profile but for latter could also have
      - diffusion_krook_profile: for diffusion
      - gradient_driven_krook_profile: for gradient driven
      - cold_pulse_krook_profile: for cold pulse

    Args:
        ds_species_info (xarray.Dataset): Species dataset containing species information
        ds_geometry (xarray.Dataset): Geometry dataset containing R_coord and mesh dimensions
        inputYAMLfile (str or Path): Path to the YAML input file containing Krook_profiles parameters

    Returns:
        xarray.Dataset: ds_krook_profile containing bc_krook_profile variable with shape
                       (species, tor1, tor2) or (species, tor3, tor1, tor2)
                       Returns empty dataset if Krook_profiles section is not present in YAML
    """
    with open(inputYAMLfile, encoding="utf-8") as f:
        d_input = yaml.load(f, Loader=SafeLoader)
        dic_krook = d_input.get("Krook_profiles", {})

    if not dic_krook:
        return xr.Dataset()

    bc_input_file = dic_krook.get("bc_input_file")
    if bc_input_file != "analytical":
        raise ValueError(f"bc_input_file must be 'analytical', got '{bc_input_file}'")

    bc_rho_centre = dic_krook["bc_rho_centre"]
    bc_width = dic_krook.get("bc_width")

    tor1_values = ds_geometry.coords["tor1"].values[()]
    length_normalisation = ds_geometry.length_normalisation.values[()]
    tor1_values_normalised = tor1_values * length_normalisation
    bc_profile_radial = tor1_values * init_analytical_krook_bc_profile(tor1_values_normalised, bc_rho_centre, bc_width)

    species_coords = ds_species_info.coords["species"]
    nspecies = len(species_coords)

    bc_profile = xr.DataArray(
        data=np.tile(bc_profile_radial, (nspecies, 1)),
        dims=["species", "tor1"],
        coords={"species": species_coords, "tor1": tor1_values},
        name="krook_bc_profile",
    )

    bc_profile_broadcasted = bc_profile.broadcast_like(ds_geometry["R_coord"])
    bc_profile_broadcasted = bc_profile_broadcasted.transpose("species", *ds_geometry["R_coord"].dims)

    ds_krook_profiles = xr.Dataset({"krook_bc_profile": bc_profile_broadcasted})

    return ds_krook_profiles
