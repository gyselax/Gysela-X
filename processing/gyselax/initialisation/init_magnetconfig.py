# SPDX-License-Identifier: MIT

"""
Created on 2023-11-17

 Contains functions to initialise the magnetic configuration for the TokamAxi geometry
  - mesh
  - magnetic field

@author: P. Donnel & V. Grandgirard
@author (GVEC-adaption): P.Krah
"""

import time
from pathlib import Path

import dask.array as da
import numpy as np
import xarray as xr
import yaml
from gysmc import CulhamMagnetConfig, GvecMagnetConfig, PressureProfile, QProfile
from yaml.loader import SafeLoader

import gyselax.utils.function_utils as fut
import gyselax.utils.init_profile as init_prof_n_T
import gyselax.utils.math_utils as mut


def init_mesh(dic_mesh):
    """
    Initialise the mesh
    """

    param_dims = {
        "tor1": {"boundary_conditions": "HERMITE", "spline_degree": 3},
        "tor2": {"boundary_conditions": "PERIODIC", "spline_degree": 3},
        "tor3": {"boundary_conditions": "PERIODIC", "spline_degree": 3},
        "vpar": {"boundary_conditions": "HERMITE", "spline_degree": 3},
        "mu": {"boundary_conditions": "HERMITE", "spline_degree": 3},
    }
    # Initialise lists for coordinates and their properties
    coords, nb_bkpoints = {}, {}

    # Set default values for min of tor1, tor2, vpar, mu equal to 0.0
    for name in ["tor1", "tor2", "vpar", "mu"]:
        coords[name] = {"min": 0.0}

    if "npts_tor3" in dic_mesh:
        coords["tor3"] = {"min": 0.0}

    # Loop to extract coordinate names and their properties
    for key, val in dic_mesh.items():
        if "npts" in key:  # Check for number of cells
            name = key.split("npts_")[1]  # Extract coordinate name
            nb_bkpoints[name] = mut.get_n_break_points(val, **param_dims[name])
        elif "min_" in key:  # Check for minimym values
            name = key.split("min_")[1]  # Extract coordinate name
            coords[name]["min"] = val  # Initialise min value
        elif "max_" in key:  # Check for maximum values
            name = key.split("max_")[1]  # Extract coordinate name
            coords[name]["max"] = val  # Add max value

    # Force min_tor1 to be equal to 0.5*delta_tor1 with delta_tor1 = max_tor1 / (npts-1)
    if coords["tor1"]["min"] == 0.0:
        delta_tor1 = coords["tor1"]["max"] / (nb_bkpoints["tor1"] - 1)
        coords["tor1"]["min"] = 0.5 * delta_tor1
        print(f'Info: min_tor1 is fixed to {coords["tor1"]["min"]} \n')

    # Force max_tor2 to be equal to 2*pi if not provided in the input YAML file
    if "max_tor2" not in dic_mesh:
        coords["tor2"]["max"] = 2.0 * np.pi
        print(f'Info: max_tor2 is fixed to {coords["tor2"]["max"]} \n')

    # Force max_tor3 to be equal to 2*pi if not provided in the input YAML file
    if "npts_tor3" in dic_mesh and "max_tor3" not in dic_mesh:
        coords["tor3"]["max"] = 2.0 * np.pi
        print(f'Info: max_tor3 is fixed to {coords["tor3"]["max"]} \n')

    # Force min_vpar to be equal to -max_vpar if not provided in the input YAML file
    if "min_vpar" not in dic_mesh:
        coords["vpar"]["min"] = -coords["vpar"]["max"]
        print(f'Info: min_vpar is fixed to {coords["vpar"]["min"]} \n')

    # Create breakpoints and grid associated to each direction
    for name, coord_info in coords.items():
        if name == "mu":
            sqrt_mu = np.linspace(np.sqrt(coord_info["min"]), np.sqrt(coord_info["max"]), nb_bkpoints[name])
            coord_info["grid"] = sqrt_mu**2
            # Fill the breakpoints in mu with dummy values (zero)
            # as it should not be used
            coord_info["breakpoints"] = 0.0 * sqrt_mu
        else:
            coord_info["breakpoints"] = np.linspace(coord_info["min"], coord_info["max"], nb_bkpoints[name])
            coord_info["grid"] = mut.get_greville_points(coord_info["breakpoints"], **param_dims[name])
        # end if mu
    # Create the xarray Dataset with the extracted coordinates
    ds_mesh = xr.Dataset(
        data_vars={f"breakpoints_{name}": coord_info["breakpoints"] for name, coord_info in coords.items()},
        coords={name: coord_info["grid"] for name, coord_info in coords.items()},
    )
    return ds_mesh


def init_species_info(dic_species_info):
    """
    Initialise species information from configuration dictionary.
    """
    ispecies = np.arange(len(dic_species_info), dtype=np.int64)
    ds = xr.Dataset(coords={"species": ispecies})

    for key, attr in [
        ("mass", "masses"),
        ("charge", "charges"),
        ("N_min", "Ns_min"),
        ("T_min", "Ts_min"),
        ("profile_choice", "profile_choice"),
        ("rpeak", "rpeak"),
        ("kappa_ns0", "kappa_ns0"),
        ("deltar_ns0", "deltar_ns0"),
        ("kappa_Ts0", "kappa_Ts0"),
        ("deltar_Ts0", "deltar_Ts0"),
    ]:
        ds[attr] = ("species", np.array([spec[key] for spec in dic_species_info]))

    # for i, spec in enumerate(dic_species_info):
    #     print(f"Species {i} key: {spec.keys()}")

    return ds


# def init_species_info(dic_species_info):
#     """
#     Initialise species information from configuration dictionary.

#     Parameters:
#     -----------
#     dic_species_info : list
#         List of dictionaries containing species information with keys:
#         'mass', 'charge', 'N_min', 'T_min', 'name'

#     Returns:
#     --------
#     xarray.Dataset
#         Dataset containing species information with masses, charges,
#         minimum densities and temperatures
#     """
#     ispecies = np.arange(len(dic_species_info), dtype=np.int64)
#     ds = xr.Dataset(coords={"species": ispecies})
#     for key, attr in [("mass", "masses"), ("charge", "charges"), ("N_min", "Ns_min"), ("T_min", "Ts_min")]:
#         ds[attr] = ("species", np.array([spec[key] for spec in dic_species_info]))

#     for i, spec in enumerate(dic_species_info):
#         print(f"Species {i} key: {spec.keys()} ")
#     return ds


def init_fluidmoments(
    ds_species_info, tor1_values, tor2_values, tor3_values=None, chunks=None, rhostar=None, aspect_ratio=None
):
    """
    Initialisation of the fluid moments

    Parameters:
    -----------
    ds_species_info : xarray.Dataset
        Dataset containing species information. The per-species variable
        profile_choice selects the radial profiles (default 0):
            0 -> parabolic profile, uses Ns_min, Ts_min
            1 -> GYSELA choice 1, uses rpeak, kappa_ns0, deltar_ns0,
                 kappa_Ts0, deltar_Ts0
    tor1_values : array-like
        Values for the tor1 coordinate (r/a)
    tor2_values : array-like
        Values for the tor2 coordinate
    tor3_values : array-like or None
        Values for the tor3 coordinate. If None, creates 2D arrays (species, tor1, tor2).
        If provided, creates 3D arrays (species, tor1, tor2, tor3).
    chunks : dict or None
        Dask chunks per dimension
    rhostar, aspect_ratio : float or None
        Geometry parameters, required if any species has profile_choice = 1
    """

    def _chunk_array(arr, chunk_dict):
        relevant_chunks = {k: v for k, v in chunk_dict.items() if k in arr.dims}
        return arr.chunk(relevant_chunks)

    if chunks is None:
        chunks = {"species": "auto", "tor1": "auto", "tor2": "auto"}

    species = ds_species_info.coords["species"].values
    nspecies = ds_species_info.sizes["species"]
    tor1_values = np.asarray(tor1_values)
    dr_tor1 = xr.DataArray(tor1_values, coords=[tor1_values], dims=["tor1"])

    if "profile_choice" in ds_species_info:
        profile_choice = np.asarray(ds_species_info["profile_choice"].values).astype(int)
    else:
        profile_choice = np.zeros(nspecies, dtype=int)

    if (profile_choice == 1).any() and (rhostar is None or aspect_ratio is None):
        raise ValueError("rhostar and aspect_ratio are required when profile_choice = 1")

    # Initialise the density (N) and temperature (T) profiles for each species
    density_np = np.empty((nspecies, len(tor1_values)))
    temp_np = np.empty_like(density_np)

    print("================================")
    print("ds_species_info:")
    print(ds_species_info)
    print("data variables:")
    print(list(ds_species_info.data_vars))
    print("profile_choice:")
    print(profile_choice)
    print("profile_choice values:")
    print(ds_species_info["profile_choice"].values)
    print("================================")

    for isp in range(nspecies):
        sp = ds_species_info.isel(species=isp)
        if profile_choice[isp] == 0:
            density_np[isp] = fut.parabolic_prof(1.0, sp["Ns_min"], dr_tor1).values
            temp_np[isp] = fut.parabolic_prof(1.0, sp["Ts_min"], dr_tor1).values
        elif profile_choice[isp] == 1:
            density_np[isp], temp_np[isp] = init_prof_n_T.radial_profiles_choice1(
                tor1_values,
                float(sp["kappa_ns0"]),
                float(sp["deltar_ns0"]),
                float(sp["kappa_Ts0"]),
                float(sp["deltar_Ts0"]),
                rhostar,
                aspect_ratio,
                rpeak=float(sp["rpeak"]),
            )
        else:
            raise ValueError(
                f"Species '{species[isp]}': profile_choice = " f"{profile_choice[isp]} is not a proper choice (0 or 1)"
            )

    radial_coords = {"species": species, "tor1": tor1_values}
    density_da = xr.DataArray(density_np, dims=("species", "tor1"), coords=radial_coords)
    temp_da = xr.DataArray(temp_np, dims=("species", "tor1"), coords=radial_coords)

    density_da = density_da.chunk({"tor1": chunks.get("tor1", "auto")})
    temp_da = temp_da.chunk({"tor1": chunks.get("tor1", "auto")})

    coords = {"species": species, "tor1": tor1_values, "tor2": tor2_values}
    dims = ["species", "tor1", "tor2"]
    shape = [nspecies, len(tor1_values), len(tor2_values)]

    if tor3_values is not None:
        coords["tor3"] = tor3_values
        dims.append("tor3")
        shape.append(len(tor3_values))

    # Initialisation of the mean velocity (Upar)
    # [TODO] See how Upar must be initialised
    Upar_da = xr.DataArray(da.zeros(tuple(shape), chunks=chunks), dims=dims, coords=coords)

    density_full = _chunk_array(density_da.broadcast_like(Upar_da), chunks)
    temp_full = _chunk_array(temp_da.broadcast_like(Upar_da), chunks)

    # --> Save fluid moments in a Xarray.Dataset
    ds_fluidmoments = xr.Dataset(
        data_vars={
            "density_equil": density_full,
            "temperature_equil": temp_full,
            "Upar_equil": Upar_da,
        },
        coords=coords,
    )

    return ds_fluidmoments


# def init_fluidmoments(ds_species_info, tor1_values, tor2_values, tor3_values=None, chunks=None):
#     """
#     Initialisation of the fluid moments

#     Parameters:
#     -----------
#     tor1_values : array-like
#         Values for the tor1 coordinate
#     tor2_values : array-like
#         Values for the tor2 coordinate
#     tor3_values : array-like or None
#         Values for the tor3 coordinate. If None, creates 2D arrays (species, tor1, tor2).
#         If provided, creates 3D arrays (species, tor1, tor2, tor3).
#     ds_species_info : xarray.Dataset
#         Dataset containing species information
#     """

#     def _chunk_array(da, chunk_dict):
#         relevant_chunks = {k: v for k, v in chunk_dict.items() if k in da.dims}
#         return da.chunk(relevant_chunks)

#     if chunks is None:
#         chunks = {"species": "auto", "tor1": "auto", "tor2": "auto"}

#     dr_tor1 = xr.DataArray(tor1_values, coords=[tor1_values], dims=["tor1"])

#     # Initialise the density (N) and temperature (T) profiles for each species
#     density_da = fut.parabolic_prof(1.0, ds_species_info["Ns_min"], dr_tor1)
#     temp_da = fut.parabolic_prof(1.0, ds_species_info["Ts_min"], dr_tor1)

#     density_da = density_da.chunk({"tor1": chunks.get("tor1", "auto")})
#     temp_da = temp_da.chunk({"tor1": chunks.get("tor1", "auto")})

#     nspecies = ds_species_info.sizes["species"]

#     coords = {"species": ds_species_info.coords["species"].values, "tor1": tor1_values, "tor2": tor2_values}
#     dims = ["species", "tor1", "tor2"]
#     shape = [nspecies, len(tor1_values), len(tor2_values)]

#     if tor3_values is not None:
#         coords["tor3"] = tor3_values
#         dims.append("tor3")
#         shape.append(len(tor3_values))

#     # Initialisation of the mean velocity (Upar)
#     # [TODO] See how Upar must be initialised
#     Upar_da = xr.DataArray(da.zeros(tuple(shape), chunks=chunks), dims=dims, coords=coords)

#     density_full = _chunk_array(density_da.broadcast_like(Upar_da), chunks)
#     temp_full = _chunk_array(temp_da.broadcast_like(Upar_da), chunks)

#     # --> Save fluid moments in a Xarray.Dataset
#     ds_fluidmoments = xr.Dataset(
#         data_vars={
#             "density_equil": density_full,
#             "temperature_equil": temp_full,
#             "Upar_equil": Upar_da,
#         },
#         coords=coords,
#     )

#     return ds_fluidmoments


def init_radialprofiles(q0, qa, ds_fluidmoments):
    """
    Initialisation of the radial profiles (safety factor and pressure)
    """
    # Initialise the safety factor
    tor1_values = ds_fluidmoments.coords["tor1"]
    q_tor1 = fut.parabolic_prof(q0, qa, tor1_values)

    # Deduce the averaged pressure (p) profile
    density = ds_fluidmoments.density_equil
    temp = ds_fluidmoments.temperature_equil

    # Get dimensions to average over (all except species and tor1)
    dims_to_average = [dim for dim in density.dims if dim not in ["species", "tor1"]]

    # Average over tor2 (and tor3 if present), then sum over species
    density_mean = density.mean(dim=dims_to_average)
    temp_mean = temp.mean(dim=dims_to_average)
    p_tor1 = (density_mean * temp_mean).sum(dim="species").values

    # --> Save the radial profiles in a Xarray.Dataset
    ds_radialprofiles = xr.Dataset(
        data_vars={
            "q0": ((), q0),
            "qa": ((), qa),
            "safety_factor_tor1": (["tor1"], q_tor1.data),
            "pressure_tor1": (["tor1"], p_tor1.data),
        },
        coords={"tor1": tor1_values},
    )
    return ds_radialprofiles


def init_all(inputYAMLfile, magnet_cnfg_type="culham", number_radial_points_gvec=128, stellarator=False, chunks=None):
    """
    Initialise the complete magnetic configuration from YAML input file.

    This is the main function that orchestrates the initialisation of:
    - Mesh
    - Species information
    - Fluid moments (density, temperature, velocity)
    - Radial profiles (safety factor & pressure)
    - Geometry (GVEC or Culham)
    - Magnetic field
    - stellarator

    Parameters:
    -----------
    inputYAMLfile : str
        Path to the YAML input file containing configuration parameters

    Returns:
    --------
    list
        List containing
        [ ds_mesh, ds_species_info, ds_fluidmoments,
          ds_radialprofiles, ds_geometry, ds_magnetfield ]
    """
    if chunks is None:
        chunks = "auto"
    with open(inputYAMLfile, encoding="utf-8") as f:
        d_input = yaml.load(f, Loader=SafeLoader)
        dic_mesh = d_input["Mesh"]
        dic_species_info = d_input["SpeciesInfo"]
        dic_geom = d_input["Geometry"]

        # check if stellarator geometry is used
        if "gvec_file" in dic_geom:
            magnet_cnfg_type = "gvec"
        else:
            # hat_R0 = R0 / a = aspect ratio where hat_R0 is the normalised major radius.
            #   For readability hat_ prefix is not kept.
            dic_geom["R0"] = dic_geom["aspect_ratio"]
            # Set default for thetastar if not provided
            if "thetastar" not in dic_geom:
                dic_geom["thetastar"] = False

        # Initialisation of the mesh (breakpoints + grid)
        initial_time = start_time = time.time()
        ds_mesh = init_mesh(dic_mesh)
        end_time = time.time()
        print(f"time to generate mesh is : {end_time - start_time} s")

        # Initialisation of species info
        ds_species_info = init_species_info(dic_species_info)

        # Initialisation of the fluid moments and radial profiles
        start_time = time.time()
        ds_fluidmoments = init_fluidmoments(
            ds_species_info,
            ds_mesh.coords["tor1"].values,
            ds_mesh.coords["tor2"].values,
            ds_mesh.coords.get("tor3", None) if stellarator else None,
            chunks=chunks,
            rhostar=dic_geom["rhostar"],
            aspect_ratio=dic_geom["aspect_ratio"],
        )

        end_time = time.time()
        print(f"time to generate profiles is : {end_time - start_time} s")

        start_time = time.time()
        if magnet_cnfg_type == "culham":

            rmax = np.max(ds_mesh.coords["tor1"].values)
            q_profile = QProfile(
                option=dic_geom["option"],
                q_param1=dic_geom["q0"],
                q_param2=dic_geom["qa"] - dic_geom["q0"],
                q_param3=2,
                rmax=rmax,
            )
            ds_radialprofiles = init_radialprofiles(dic_geom["q0"], dic_geom["qa"], ds_fluidmoments)
            pressure_profile = PressureProfile.from_ds_radialprofiles(ds_radialprofiles)
            culhammc = CulhamMagnetConfig(
                major_radius=dic_geom["R0"],
                q_profile=q_profile,
                thetastar=dic_geom["thetastar"],
                pressure_profile=pressure_profile,
                beta_toro=dic_geom["beta"],
                Shafranov_shift=dic_geom["Shafranov_shift"],
                kappa_elongation=dic_geom["kappa"],
                delta_triangularity=dic_geom["delta"],
                rmax=rmax,
            )
            ds_geometry, ds_magnetfield = culhammc.to_gyselaX(
                ds_mesh.coords["tor1"].values,
                ds_mesh.coords["tor2"].values,
                ds_mesh.coords["tor3"] if stellarator else None,
            )
        elif magnet_cnfg_type == "gvec":

            if "gvec_file" in dic_geom:
                # if gvec_file is provided, use it to initialise the GVEC magnetic configuration
                gvec_file_path = Path(dic_geom["gvec_file"])
                if not gvec_file_path.exists():
                    # Try looking in the directory of the init_yaml file
                    init_yaml_dir = Path(inputYAMLfile).parent
                    gvec_file_path = init_yaml_dir / gvec_file_path.name
                if gvec_file_path.exists():
                    gvecmc = GvecMagnetConfig.from_params(gvec_file_path)
                else:
                    raise FileNotFoundError(
                        f"\nMarge: Homer, it's easy to criticise.\nHomer: Fun, too.\nGVEC parameter file not found: {dic_geom['gvec_file']}"
                    )

                # Extract safety_factor_tor1 and pressure_tor1 from gvecmc
                tor1_values = ds_mesh.coords["tor1"].values
                # Get safety factor (q) profile from gvecmc
                q_tor1 = gvecmc.get_q(tor1_values)
                p_tor1 = gvecmc.get_pressure(tor1_values)

                ds_radialprofiles = xr.Dataset(
                    data_vars={
                        "safety_factor_tor1": ("tor1", q_tor1),
                        "pressure_tor1": ("tor1", p_tor1),
                    },
                    coords={"tor1": tor1_values},
                )
            else:  # if gvec_file is not provided, we use the same parameters as for the Culham magnetic configuration
                # Check if thetastar is enabled (not supported with gvec)
                if dic_geom["thetastar"]:
                    raise ValueError(
                        "thetastar=True is not supported with magnet_cnfg_type='gvec'. "
                        "Please set thetastar: false in the Geometry section of your YAML file."
                    )
                rmax = np.max(ds_mesh.coords["tor1"].values)
                q_profile = QProfile(
                    option=dic_geom["option"],
                    q_param1=dic_geom["q0"],
                    q_param2=dic_geom["qa"] - dic_geom["q0"],
                    q_param3=2,
                    rmax=rmax,
                    number_radial_points=number_radial_points_gvec,
                )
                ds_radialprofiles = init_radialprofiles(dic_geom["q0"], dic_geom["qa"], ds_fluidmoments)
                pressure_profile = PressureProfile.from_ds_radialprofiles(ds_radialprofiles)
                gvecmc = GvecMagnetConfig(
                    major_radius=dic_geom["R0"],
                    q_profile=q_profile,
                    pressure_profile=pressure_profile,
                    beta_toro=dic_geom["beta"],
                    kappa_elongation=dic_geom["kappa"],
                    delta_triangularity=dic_geom["delta"],
                )

            ds_geometry, ds_magnetfield = gvecmc.to_gyselaX(
                ds_mesh.coords["tor1"].values,
                ds_mesh.coords["tor2"].values,
                ds_mesh.coords["tor3"] if stellarator else None,
            )
        else:
            raise ValueError(
                f"I have been, and always shall be, your friend. But you have chosen an invalid magnet configuration type: {magnet_cnfg_type}"
            )

        # Normalisation with rhostar
        if "gvec_file" in dic_geom:
            length_normalisation = 1
        else:
            length_normalisation = dic_geom["rhostar"]
        unit_length = 1.0 / length_normalisation
        unit_length_square = 1.0 / (length_normalisation**2)
        unit_inv_length = length_normalisation
        unit_inv_length_square = length_normalisation**2

        ds_mesh.coords["tor1"] = ds_mesh.coords["tor1"] * unit_length
        ds_mesh["breakpoints_tor1"] = ds_mesh["breakpoints_tor1"] * unit_length

        ds_geometry.coords["tor1"] = ds_geometry.coords["tor1"] * unit_length
        if "gvec_file" not in dic_geom:
            ds_geometry["R0"] = ds_geometry["R0"] * unit_length
        ds_geometry["R_coord"] = ds_geometry["R_coord"] * unit_length
        ds_geometry["Z_coord"] = ds_geometry["Z_coord"] * unit_length
        ds_geometry["CovariantMetricTensor_11"] = ds_geometry["CovariantMetricTensor_11"]
        ds_geometry["CovariantMetricTensor_12"] = ds_geometry["CovariantMetricTensor_12"] * unit_length
        ds_geometry["CovariantMetricTensor_13"] = ds_geometry["CovariantMetricTensor_13"] * unit_length
        ds_geometry["CovariantMetricTensor_21"] = ds_geometry["CovariantMetricTensor_21"] * unit_length
        ds_geometry["CovariantMetricTensor_22"] = ds_geometry["CovariantMetricTensor_22"] * unit_length_square
        ds_geometry["CovariantMetricTensor_23"] = ds_geometry["CovariantMetricTensor_23"] * unit_length_square
        ds_geometry["CovariantMetricTensor_31"] = ds_geometry["CovariantMetricTensor_31"] * unit_length
        ds_geometry["CovariantMetricTensor_32"] = ds_geometry["CovariantMetricTensor_32"] * unit_length_square
        ds_geometry["CovariantMetricTensor_33"] = ds_geometry["CovariantMetricTensor_33"] * unit_length_square
        ds_geometry["CovariantMetricTensor"].loc[0, 1, :, :] *= unit_length
        ds_geometry["CovariantMetricTensor"].loc[1, 0, :, :] *= unit_length
        ds_geometry["CovariantMetricTensor"].loc[0, 2, :, :] *= unit_length
        ds_geometry["CovariantMetricTensor"].loc[2, 0, :, :] *= unit_length
        ds_geometry["CovariantMetricTensor"].loc[1, 1, :, :] *= unit_length_square
        ds_geometry["CovariantMetricTensor"].loc[1, 2, :, :] *= unit_length_square
        ds_geometry["CovariantMetricTensor"].loc[2, 1, :, :] *= unit_length_square
        ds_geometry["CovariantMetricTensor"].loc[2, 2, :, :] *= unit_length_square

        ds_geometry["ContravariantMetricTensor_11"] = ds_geometry["ContravariantMetricTensor_11"]
        ds_geometry["ContravariantMetricTensor_12"] = ds_geometry["ContravariantMetricTensor_12"] * unit_inv_length
        ds_geometry["ContravariantMetricTensor_13"] = ds_geometry["ContravariantMetricTensor_13"] * unit_inv_length
        ds_geometry["ContravariantMetricTensor_21"] = ds_geometry["ContravariantMetricTensor_21"] * unit_inv_length
        ds_geometry["ContravariantMetricTensor_22"] = (
            ds_geometry["ContravariantMetricTensor_22"] * unit_inv_length_square
        )
        ds_geometry["ContravariantMetricTensor_23"] = (
            ds_geometry["ContravariantMetricTensor_23"] * unit_inv_length_square
        )
        ds_geometry["ContravariantMetricTensor_31"] = ds_geometry["ContravariantMetricTensor_31"] * unit_inv_length
        ds_geometry["ContravariantMetricTensor_32"] = (
            ds_geometry["ContravariantMetricTensor_32"] * unit_inv_length_square
        )
        ds_geometry["ContravariantMetricTensor_33"] = (
            ds_geometry["ContravariantMetricTensor_33"] * unit_inv_length_square
        )
        ds_geometry["ContravariantMetricTensor"].loc[0, 1, :, :] *= unit_inv_length
        ds_geometry["ContravariantMetricTensor"].loc[1, 0, :, :] *= unit_inv_length
        ds_geometry["ContravariantMetricTensor"].loc[0, 2, :, :] *= unit_inv_length
        ds_geometry["ContravariantMetricTensor"].loc[2, 0, :, :] *= unit_inv_length
        ds_geometry["ContravariantMetricTensor"].loc[1, 1, :, :] *= unit_inv_length_square
        ds_geometry["ContravariantMetricTensor"].loc[1, 2, :, :] *= unit_inv_length_square
        ds_geometry["ContravariantMetricTensor"].loc[2, 1, :, :] *= unit_inv_length_square
        ds_geometry["ContravariantMetricTensor"].loc[2, 2, :, :] *= unit_inv_length_square

        ds_magnetfield.coords["tor1"] = ds_magnetfield.coords["tor1"] * unit_length
        ds_magnetfield["dPsidr_tor1"] = ds_magnetfield["dPsidr_tor1"] * unit_length  # VG# ??
        ds_magnetfield["B_contra"] = ds_magnetfield["B_contra"] * unit_inv_length
        ds_magnetfield["B_tor1_contra"] = ds_magnetfield["B_tor1_contra"] * unit_inv_length
        ds_magnetfield["B_tor2_contra"] = ds_magnetfield["B_tor2_contra"] * unit_inv_length
        ds_magnetfield["B_tor3_contra"] = ds_magnetfield["B_tor3_contra"] * unit_inv_length

        ds_magnetfield["mu0J_tor1_contra"] = ds_magnetfield["mu0J_tor1_contra"] * unit_inv_length
        ds_magnetfield["mu0J_tor2_contra"] = ds_magnetfield["mu0J_tor2_contra"] * unit_inv_length_square
        ds_magnetfield["mu0J_tor3_contra"] = ds_magnetfield["mu0J_tor3_contra"] * unit_inv_length_square

        ds_radialprofiles.coords["tor1"] = ds_radialprofiles.coords["tor1"] * unit_length
        ds_fluidmoments.coords["tor1"] = ds_fluidmoments.coords["tor1"] * unit_length

        # End timer
        final_time = time.time()
        print(f"--> Total time to generate magnetic configuration is : {final_time - initial_time} s")

    return [ds_mesh, ds_species_info, ds_fluidmoments, ds_radialprofiles, ds_geometry, ds_magnetfield]
