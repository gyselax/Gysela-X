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

import numpy as np
import gyselax.utils.function_utils as fut
import gyselax.utils.math_utils as mut
import xarray as xr
import yaml
from yaml.loader import SafeLoader

from gysmc import GvecMagnetConfig, CulhamMagnetConfig, QProfile, PressureProfile


def init_mesh(dic_mesh):
    """
    Initialise the mesh
    """

    param_dims = {}
    param_dims["tor1"] = {"boundary": "GREVILLE", "spline_degree": 3}
    param_dims["tor2"] = {"boundary": "PERIODIC", "spline_degree": 3}
    param_dims["tor3"] = {"boundary": "PERIODIC", "spline_degree": 3}
    param_dims["vpar"] = {"boundary": "HERMITE", "spline_degree": 3}
    param_dims["mu"] = {"boundary": "HERMITE", "spline_degree": 3}

    # Initialise lists for coordinates and their properties
    coords = {}
    nb_bkpoints = {}

    # Loop to extract coordinate names and their properties
    for key in dic_mesh:
        if "ncell" in key:  # Check for number of cells
            name = key.split("ncell_bkpoints_")[1]  # Extract coordinate name
            nb_bkpoints[name] = dic_mesh[key] + 1  # Store number of breakpoints
        elif "npts" in key:  # Check for number of cells
            name = key.split("npts_")[1]  # Extract coordinate name
            # Store number of breakpoints
            nb_bkpoints[name] = mut.get_n_break_points(
                dic_mesh[key], param_dims[name]["boundary"], param_dims[name]["spline_degree"]
            )
        elif "min_" in key:  # Check for minimum values
            name = key.split("min_")[1]  # Extract coordinate name
            coords[name] = {"min": dic_mesh[key]}  # Initialise min value
        elif "max_" in key:  # Check for maximum values
            name = key.split("max_")[1]  # Extract coordinate name
            coords[name]["max"] = dic_mesh[key]  # Add max value

    # Create breakpoints and grid associated to each direction
    for name, coord_info in coords.items():
        coord_info["breakpoints"] = np.linspace(coord_info["min"], coord_info["max"], nb_bkpoints[name])
        coord_info["grid"] = mut.get_greville_points(
            coord_info["breakpoints"],
            param_dims[name]["boundary"],
            spline_degree=param_dims[name]["spline_degree"],
        )
        if name == "tor1" and coord_info["min"] != 0.0:
            coord_info["breakpoints"][0] = 0.0
        grid = coord_info["grid"]
        dx = grid[1:] - grid[:-1]
        print(f"{name:6s}: dx=[{min(dx):.6f}, {max(dx):.6f}], grid=[{grid.min():.6f}, {grid.max():.6f}]")

    # Create the xarray Dataset with the extracted coordinates

    ds_mesh = xr.Dataset(
        data_vars={f"breakpoints_{name}": coord_info["breakpoints"] for name, coord_info in coords.items()},
        coords={name: coord_info["grid"] for name, coord_info in coords.items()},
    )
    return ds_mesh


def init_species_info(dic_species_info):
    """
    Initialise species information from configuration dictionary.

    Parameters:
    -----------
    dic_species_info : list
        List of dictionaries containing species information with keys:
        'mass', 'charge', 'N_min', 'T_min', 'name'

    Returns:
    --------
    xarray.Dataset
        Dataset containing species information with masses, charges,
        minimum densities and temperatures
    """

    As = np.array([spec["mass"] for spec in dic_species_info])
    Zs = np.array([spec["charge"] for spec in dic_species_info])
    Ns_min = np.array([spec["N_min"] for spec in dic_species_info])
    Ts_min = np.array([spec["T_min"] for spec in dic_species_info])
    ispecies = np.arange(len(dic_species_info), dtype=np.int32)

    # VG#ds_species_info = xr.Dataset(coords={'species':species_name})
    ds_species_info = xr.Dataset(coords={"species": ispecies})
    ds_species_info = ds_species_info.assign(masses=("species", As))
    ds_species_info = ds_species_info.assign(charges=("species", Zs))
    ds_species_info = ds_species_info.assign(Ns_min=("species", Ns_min))
    ds_species_info = ds_species_info.assign(Ts_min=("species", Ts_min))

    return ds_species_info


def init_fluidmoments(ds_species_info, tor1_values, tor2_values, tor3_values=None):
    """
    Initialisation of the fluid moments

    Parameters:
    -----------
    tor1_values : array-like
        Values for the tor1 coordinate
    tor2_values : array-like
        Values for the tor2 coordinate
    tor3_values : array-like or None
        Values for the tor3 coordinate. If None, creates 2D arrays (species, tor1, tor2).
        If provided, creates 3D arrays (species, tor1, tor2, tor3).
    ds_species_info : xarray.Dataset
        Dataset containing species information
    """

    input_data = {"species": ds_species_info.coords["species"].values, "tor1": tor1_values, "tor2": tor2_values}

    if tor3_values is not None:
        input_data["tor3"] = tor3_values
    sp_spatial_shape = [len(d) for d in input_data.values()]

    # Profiles only depend on tor1, tile to fill tor2 (and tor3 if 3D)
    tile_reps = [1] + [len(d) for d in list(input_data.values())[2:]]  # [ntor2] or [ntor2, ntor3]
    N_sp_spatial = np.array(
        [
            np.tile(
                np.array([fut.parabolic_prof(1.0, N_min, ri) for ri in tor1_values]).reshape(
                    -1, *([1] * (len(tile_reps) - 1))
                ),
                tile_reps,
            )
            for N_min in ds_species_info["Ns_min"]
        ]
    )
    T_sp_spatial = np.array(
        [
            np.tile(
                np.array([fut.parabolic_prof(1.0, T_min, ri) for ri in tor1_values]).reshape(
                    -1, *([1] * (len(tile_reps) - 1))
                ),
                tile_reps,
            )
            for T_min in ds_species_info["Ts_min"]
        ]
    )

    # Initialisation of the mean velocity (Upar)
    # [TODO] See how Upar must be initialised
    Upar_sp_spatial = np.zeros(sp_spatial_shape, dtype=float)

    # --> Save fluid moments in a Xarray.Dataset
    ds_fluidmoments = xr.Dataset(
        data_vars={
            "density": (input_data.keys(), N_sp_spatial),
            "temperature": (input_data.keys(), T_sp_spatial),
            "Upar": (input_data.keys(), Upar_sp_spatial),
        },
        coords=input_data,
    )

    return ds_fluidmoments


def init_radialprofiles(q0, qa, ds_fluidmoments):
    """
    Initialisation of the radial profiles (safety factor and pressure)
    """

    # Initialise the safety factor
    tor1_values = ds_fluidmoments.coords["tor1"].values
    q_tor1 = fut.parabolic_prof(q0, qa, tor1_values)

    # Deduce the averaged pressure (p) profile
    # Average over all dimensions except species and tor1 (i.e., tor2 and tor3 if present)
    N_sptor1tor2 = ds_fluidmoments.density
    T_sptor1tor2 = ds_fluidmoments.temperature

    # Get dimensions to average over (all except species and tor1)
    dims_to_average = [dim for dim in N_sptor1tor2.dims if dim not in ["species", "tor1"]]

    # Average over tor2 (and tor3 if present), then sum over species
    N_mean = N_sptor1tor2.mean(dim=dims_to_average)
    T_mean = T_sptor1tor2.mean(dim=dims_to_average)
    p_tor1 = (N_mean * T_mean).sum(dim="species").values

    # --> Save the radial profiles in a Xarray.Dataset
    ds_radialprofiles = xr.Dataset(
        data_vars={
            "q0": ((), q0),
            "qa": ((), qa),
            "safety_factor_tor1": ("tor1", q_tor1),
            "pressure_tor1": ("tor1", p_tor1),
        },
        coords={"tor1": tor1_values},
    )
    return ds_radialprofiles


def init_all(inputYAMLfile, magnet_cnfg_type="culham", number_radial_points_gvec=128):
    """
    Initialise the complete magnetic configuration from YAML input file.

    This is the main function that orchestrates the initialisation of:
    - Mesh
    - Species information
    - Fluid moments (density, temperature, velocity)
    - Radial profiles (safety factor & pressure)
    - Geometry (GVEC or Culham)
    - Magnetic field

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
            ds_mesh.coords.get("tor3", None),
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
                ds_mesh.coords["tor1"].values, ds_mesh.coords["tor2"].values, ds_mesh.coords.get("tor3", None)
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
                ds_mesh.coords["tor1"].values, ds_mesh.coords["tor2"].values, ds_mesh.coords.get("tor3", None)
            )
        else:
            raise ValueError(
                f"I have been, and always shall be, your friend. But you have chosen an invalid magnet configuration type: {magnet_cnfg_type}"
            )

        final_time = time.time()
        print(f"--> Total time to generate magnetic configuration is : {final_time - initial_time} s")

    return [ds_mesh, ds_species_info, ds_fluidmoments, ds_radialprofiles, ds_geometry, ds_magnetfield]
