# SPDX-License-Identifier: MIT

"""
Created on 2023-11-17

 Contains functions to initialise the magnetic configuration for the TokamAxi geometry
  - mesh
  - magnetic field

@author: P. Donnel & V. Grandgirard
@author (GVEC-adaption): P.Krah
"""

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import gyselax.utils.function_utils as fut
import gyselax.utils.math_utils as mut
import xarray as xr
import yaml
from yaml.loader import SafeLoader

from gyselax.initialisation import func_culham_equilibrium as culham

# Import GVEC for geometry computation
try:
    import gvec

    GVEC_AVAILABLE = True
except ImportError:
    GVEC_AVAILABLE = False
    print("Warning: GVEC not available. Falling back to Culham geometry.", file=sys.stderr)


def inverse_3x3_matrix_adjugate(matrix):
    """
    Compute the inverse of a 3x3 matrix using the adjugate formula.

    Formula: A^(-1) = (1/det(A)) * adj(A)
    where adj(A) is the adjugate (transpose of cofactor matrix) of A.

    Parameters:
    -----------
    matrix : numpy.ndarray
        3x3 matrix to invert

    Returns:
    --------
    numpy.ndarray
        Inverse of the input matrix, or identity matrix if singular
    """
    if matrix.shape != (3, 3):
        raise ValueError("Input matrix must be 3x3")

    # Extract matrix elements for clarity
    a11, a12, a13 = matrix[0, 0], matrix[0, 1], matrix[0, 2]
    a21, a22, a23 = matrix[1, 0], matrix[1, 1], matrix[1, 2]
    a31, a32, a33 = matrix[2, 0], matrix[2, 1], matrix[2, 2]

    # Compute determinant
    det = np.linalg.det(matrix)

    if abs(det) < 1e-12:  # Check for singular matrix
        print(f"Warning: Singular matrix detected, det = {det}", file=sys.stderr)
        return np.eye(3)

    # Compute adjugate matrix (transpose of cofactor matrix)
    adj = np.zeros((3, 3))

    # Cofactor matrix elements
    adj[0, 0] = a22 * a33 - a23 * a32
    adj[0, 1] = -(a21 * a33 - a23 * a31)
    adj[0, 2] = a21 * a32 - a22 * a31

    adj[1, 0] = -(a12 * a33 - a13 * a32)
    adj[1, 1] = a11 * a33 - a13 * a31
    adj[1, 2] = -(a11 * a32 - a12 * a31)

    adj[2, 0] = a12 * a23 - a13 * a22
    adj[2, 1] = -(a11 * a23 - a13 * a21)
    adj[2, 2] = a11 * a22 - a12 * a21

    # Inverse = (1/det) * adjugate
    return adj / det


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
        grid = coord_info["grid"]
        dx = grid[1:] - grid[:-1]
        print("--------------------------------")
        print(name)
        print("min(dx)", min(dx), "max(dx)", max(dx), "max(dx)-min(dx)", max(dx) - min(dx))
        print("min(grid)", grid.min(), "max(grid)", grid.max())
        print("grid", grid)
    # Create the xarray Dataset with the extracted coordinates
    print("--------------------------------")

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


def init_fluidmoments(tor1_values, tor2_values, ds_species_info):
    """
    Initialisation of the fluid moments
    """
    nspecies = ds_species_info.sizes["species"]

    # Initialise the density (N) and temperature (T) profiles for each species
    N_sptor1tor2 = np.array(
        [
            [[fut.parabolic_prof(1.0, N_min, ri) for _ in tor2_values] for ri in tor1_values]
            for N_min in ds_species_info["Ns_min"]
        ]
    )

    T_sptor1tor2 = np.array(
        [
            [[fut.parabolic_prof(1.0, T_min, ri) for _ in tor2_values] for ri in tor1_values]
            for T_min in ds_species_info["Ts_min"]
        ]
    )

    # Initialisation of the mean velocity (Upar)
    # [TODO] See how Upar must be initialised
    Upar_sptor1tor2 = np.zeros((nspecies, len(tor1_values), len(tor2_values)), dtype=float)

    # --> Save fluid moments in a Xarray.Dataset
    ds_fluidmoments = xr.Dataset(
        data_vars={
            "density": (["species", "tor1", "tor2"], N_sptor1tor2),
            "temperature": (["species", "tor1", "tor2"], T_sptor1tor2),
            "Upar": (["species", "tor1", "tor2"], Upar_sptor1tor2),
        },
        coords={"species": ds_species_info.coords["species"].values, "tor1": tor1_values, "tor2": tor2_values},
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
    nspecies = len(ds_fluidmoments.coords["species"].values)
    N_sptor1tor2 = ds_fluidmoments.density
    T_sptor1tor2 = ds_fluidmoments.temperature
    p_tor1 = np.sum(
        [
            np.mean(N_sptor1tor2[ispec, :, :], axis=1) * np.mean(T_sptor1tor2[ispec, :, :], axis=1)
            for ispec in range(nspecies)
        ],
        axis=0,
    )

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


def init_gvec_geometry(ds_mesh, ds_radialprofiles, *, aspect_ratio, kappa, delta, beta, rhostar):
    """
    Initialise geometry using GVEC instead of Culham equilibrium.

    This function creates a GVEC parameters dictionary and runs GVEC to compute
    the equilibrium, then extracts the geometry information.

    Uses the modern GVEC API as shown in:
    https://gvec.readthedocs.io/main/tutorials/notebooks/010_tokamak.html
    """

    if not GVEC_AVAILABLE:
        raise ImportError("GVEC is not available. Please install gvec package.")

    # Get grid values
    tor1_values = ds_mesh.coords["tor1"].values
    tor2_values = ds_mesh.coords["tor2"].values
    tor3_values = ds_mesh.coords.get("tor3", None)
    nb_grid_tor1 = ds_mesh.sizes["tor1"]
    nb_grid_tor2 = len(tor2_values)
    nb_grid_tor3 = np.size(tor3_values)

    # Create GVEC parameters dictionary
    params = create_gvec_parameters(
        tor1_values,
        aspect_ratio,
        rhostar,
        kappa=kappa,
        delta=delta,
        beta=beta,
        q_profile=ds_radialprofiles["safety_factor_tor1"].values,
        p_profile=ds_radialprofiles["pressure_tor1"].values,
    )

    # Create temporary directory for GVEC run
    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)

        # GVEC will create its own run directory
        gvec_run_dir = tmp_path / "gvec_run"

        # Run GVEC using modern API
        if not GVEC_AVAILABLE:
            raise ImportError("GVEC is not available")

        try:
            print("Running GVEC with parameters dictionary...")
            run = gvec.run(params, runpath=str(gvec_run_dir))
            print("GVEC run successful")
        except Exception as e:
            print(f"GVEC run failed: {e}")
            raise

        # Get state from run object
        state = run.state

        # Create evaluation points using modern API
        rho = tor1_values.copy()  # Use tor1 as radial coordinate
        if rho[0] == 0.0:
            rho[0] = 1e-15
            print("WARNING: rho[0]==0.0, setting to 1e-15 in GVEC", file=sys.stderr)

        theta = tor2_values  # Use tor2 as poloidal coordinate
        zeta = np.array([0.0]) if tor3_values is None else tor3_values.values

        # Use modern evaluation API
        ev = state.evaluate(
            "X1",
            "X2",
            "LA",
            "iota",
            "p",
            "I_tor",
            "B_contra_t",
            "B_contra_z",
            "dPhi_dr",
            "J",
            "g_rr",
            "g_rt",
            "g_rz",
            "g_tt",
            "g_tz",
            "g_zz",
            "mod_B",
            "mu0",
            "V",
            "Jac",
            rho=rho,
            theta=theta,
            zeta=zeta,
        )

        # Extract coordinates
        R_coord = ev.X1.values
        Z_coord = ev.X2.values

        # Extract individual metric tensor components from GVEC
        g_rr = ev.g_rr.values
        g_rt = ev.g_rt.values
        g_rz = ev.g_rz.values
        g_tt = ev.g_tt.values
        g_tz = ev.g_tz.values
        g_zz = ev.g_zz.values

        # Create metric tensor arrays
        shape_cocontra = (3, 3, nb_grid_tor1, nb_grid_tor2, nb_grid_tor3)
        CovariantMetricTensor = np.zeros(shape_cocontra, dtype=float)
        ContravariantMetricTensor = np.zeros(shape_cocontra, dtype=float)

        # Fill metric tensors from GVEC output
        # GVEC provides individual g_ij components
        CovariantMetricTensor[0, 0, ...] = g_rr  # g_rr
        CovariantMetricTensor[0, 1, ...] = g_rt  # g_rt
        CovariantMetricTensor[1, 0, ...] = g_rt  # g_tr (symmetric)
        CovariantMetricTensor[0, 2, ...] = g_rz  # g_rz
        CovariantMetricTensor[2, 0, ...] = g_rz  # g_zr (symmetric)
        CovariantMetricTensor[1, 1, ...] = g_tt  # g_tt
        CovariantMetricTensor[1, 2, ...] = g_tz  # g_tz
        CovariantMetricTensor[2, 1, ...] = g_tz  # g_zt (symmetric)
        CovariantMetricTensor[2, 2, ...] = g_zz  # g_zz

        print("size of CovariantMetricTensor", np.shape(CovariantMetricTensor))
        # Compute contravariant metric tensor (inverse of covariant)
        for ir in range(nb_grid_tor1):
            for itheta in range(nb_grid_tor2):
                for iphi in range(nb_grid_tor3):
                    # setup covariant metric tensor for each point
                    g_cov = CovariantMetricTensor[:, :, ir, itheta, iphi]
                    # compute contravariant metric tensor for each point
                    try:
                        g_contra = np.linalg.inv(g_cov)
                    except np.linalg.LinAlgError:
                        g_contra = inverse_3x3_matrix_adjugate(g_cov)

                    ContravariantMetricTensor[:, :, ir, itheta, iphi] = g_contra

        # Extract B field components from GVEC

        B_norm = ev.mod_B.values
        B0 = B_norm[0, 0, 0]
        B_norm = B_norm / B0
        # Create B_contra array with available components
        # Note: B_contra_r is not available in GVEC, so we need to compute it
        # differently
        B_contra = np.zeros((3, nb_grid_tor1, nb_grid_tor2, nb_grid_tor3))

        # Available components from GVEC
        # Radial component vanishes by construction for flux coordinates
        B_contra[0, :, :, :] = 0.0
        B_contra[1, :, :, :] = ev.B_contra_t.values / B0  # Poloidal component
        B_contra[2, :, :, :] = ev.B_contra_z.values / B0  # Toroidal component

        dPhi_dr = ev.dPhi_dr.values
        current_tor1 = ev.I_tor.values

    if nb_grid_tor3 == 1:
        R_coord = R_coord.squeeze()
        Z_coord = Z_coord.squeeze()
        B_contra = B_contra.squeeze()
        B_norm = B_norm.squeeze()
        ContravariantMetricTensor = ContravariantMetricTensor.squeeze()
        CovariantMetricTensor = CovariantMetricTensor.squeeze()
    # Create the xarray Dataset
    tor_coord = ["tor1", "tor2", "tor3"] if tor3_values is not None else ["tor1", "tor2"]
    metric_array = list(range(3))
    metric_coord = ["metric1", "metric2"] + tor_coord

    ds_gvec_geometry = xr.Dataset(
        data_vars={
            "aspect_ratio": ((), aspect_ratio),
            "kappa": ((), kappa),
            "delta": ((), delta),
            "beta": ((), beta),
        },
        coords={name: ds_mesh.coords[name].values for name in tor_coord},
    )

    # Save R and Z coordinates
    ds_gvec_geometry = ds_gvec_geometry.assign(R_coord=(tor_coord, R_coord))
    ds_gvec_geometry = ds_gvec_geometry.assign(Z_coord=(tor_coord, Z_coord))

    # Save metric tensors
    ds_gvec_geometry = ds_gvec_geometry.assign_coords(metric1=("metric1", metric_array))
    ds_gvec_geometry = ds_gvec_geometry.assign_coords(metric2=("metric2", metric_array))
    ds_gvec_geometry = ds_gvec_geometry.assign(
        CovariantMetricTensor=(
            metric_coord,
            CovariantMetricTensor[: len(metric_array), : len(metric_array), ...],
        )
    )
    ds_gvec_geometry = ds_gvec_geometry.assign(
        ContravariantMetricTensor=(
            metric_coord,
            ContravariantMetricTensor[: len(metric_array), : len(metric_array), ...],
        )
    )

    # Individual metric tensor components for compatibility
    ds_gvec_geometry = ds_gvec_geometry.assign(CovariantMetricTensor_11=(tor_coord, CovariantMetricTensor[0, 0, ...]))
    ds_gvec_geometry = ds_gvec_geometry.assign(CovariantMetricTensor_12=(tor_coord, CovariantMetricTensor[0, 1, ...]))
    ds_gvec_geometry = ds_gvec_geometry.assign(CovariantMetricTensor_21=(tor_coord, CovariantMetricTensor[1, 0, ...]))
    ds_gvec_geometry = ds_gvec_geometry.assign(CovariantMetricTensor_22=(tor_coord, CovariantMetricTensor[1, 1, ...]))
    ds_gvec_geometry = ds_gvec_geometry.assign(CovariantMetricTensor_33=(tor_coord, CovariantMetricTensor[2, 2, ...]))
    ds_gvec_geometry = ds_gvec_geometry.assign(
        ContravariantMetricTensor_11=(tor_coord, ContravariantMetricTensor[0, 0, ...])
    )
    ds_gvec_geometry = ds_gvec_geometry.assign(
        ContravariantMetricTensor_12=(tor_coord, ContravariantMetricTensor[0, 1, ...])
    )
    ds_gvec_geometry = ds_gvec_geometry.assign(
        ContravariantMetricTensor_21=(tor_coord, ContravariantMetricTensor[1, 0, ...])
    )
    ds_gvec_geometry = ds_gvec_geometry.assign(
        ContravariantMetricTensor_22=(tor_coord, ContravariantMetricTensor[1, 1, ...])
    )
    ds_gvec_geometry = ds_gvec_geometry.assign(
        ContravariantMetricTensor_33=(tor_coord, ContravariantMetricTensor[2, 2, ...])
    )

    # Initialisation of the magnetic field
    ds_magnetconf = ds_gvec_geometry[tor_coord]
    ds_magnetconf = ds_magnetconf.assign(dPsidr_tor1=("tor1", dPhi_dr))
    ds_magnetconf = ds_magnetconf.assign(current_tor1=("tor1", current_tor1))
    ds_magnetconf = ds_magnetconf.assign(B_contra=(["metric1"] + tor_coord, B_contra))
    ds_magnetconf = ds_magnetconf.assign(B_tor1_contra=(tor_coord, B_contra[0, :, :]))
    ds_magnetconf = ds_magnetconf.assign(B_tor2_contra=(tor_coord, B_contra[1, :, :]))
    ds_magnetconf = ds_magnetconf.assign(B_tor3_contra=(tor_coord, B_contra[2, :, :]))
    ds_magnetconf = ds_magnetconf.assign(B_norm=(tor_coord, B_norm))

    return ds_gvec_geometry, ds_magnetconf


def create_gvec_parameters(rho_values, aspect_ratio, rhostar, *, kappa, delta, beta, q_profile, p_profile, fit_deg=4):
    """
    Create GVEC parameters dictionary from the given parameters.

    This function converts Culham equilibrium parameters into GVEC-compatible format:
    1. Fits pressure and iota (rotational transform) profiles to polynomials
    2. Converts boundary shape parameters (aspect_ratio, kappa, delta) to Fourier coefficients
    3. Creates a GVEC parameters dictionary

    For reference see: https://gvec.readthedocs.io/main/tutorials/notebooks/010_tokamak.html
    """

    params = {}
    # Project name
    params["ProjectName"] = "GyselaX"
    # Physics parameters
    params["PhiEdge"] = np.pi  # toroidal flux at s=1
    # Rotational transform profile (iota = 1/q)
    iota_profile = 1.0 / q_profile
    params["iota"] = {
        "type": "interpolation",
        "rho2": rho_values**2,
        "vals": iota_profile,
    }
    # Pressure profile
    params["pres"] = {
        "type": "interpolation",
        "rho2": rho_values**2,
        "vals": p_profile,
    }

    # Boundary shape parameters
    params["which_hmap"] = 1  # cylindrical coordinates: X1=R, X2=Z
    params["nfp"] = 1  # number of field periods

    # Culham parameters for the boundary shape
    a = 1 / rhostar  # minor radius
    eps = 1 / aspect_ratio  # inverse aspect ratio
    Ea = a * (kappa - 1) / (kappa + 1)
    Ta = a * delta / 4
    Pa = a * ((eps**2) / 8 - 0.5 * (Ea / a) ** 2 - (Ta / a) ** 2)

    # Fourier coefficients for boundary shape
    # R_edge(theta) = a_0 + a_1*cos(theta) + a_2*cos(2*theta)
    a_0 = aspect_ratio * a
    a_1 = a - Ea - Pa
    a_2 = Ta
    params["X1_b_cos"] = {(0, 0): a_0, (1, 0): a_1, (2, 0): a_2}

    # Z_edge(theta) = b_1*sin(theta) + b_2*sin(2*theta)
    b_1 = a + Ea - Pa
    b_2 = -Ta
    params["X2_b_sin"] = {(1, 0): b_1, (2, 0): b_2}

    # Initial guess for magnetic axis
    params["X1_a_cos"] = {(0, 0): a_0, (1, 0): a_1, (2, 0): a_2}
    params["X2_a_sin"] = {(1, 0): b_1, (2, 0): b_2}

    # Numerical parameters
    params["X1_mn_max"] = [2, 0]  # maximum Fourier modes for X1
    params["X2_mn_max"] = [2, 0]  # maximum Fourier modes for X2
    params["LA_mn_max"] = [2, 0]  # maximum Fourier modes for LA

    params["sgrid_nElems"] = 2  # number of radial B-spline elements
    params["X1X2_deg"] = 5  # degree of B-splines for X1 and X2
    params["LA_deg"] = 5  # degree of B-splines for LA

    # Minimiser parameters
    params["totalIter"] = 10000  # maximum number of iterations
    params["minimize_tol"] = 1e-6  # stopping tolerance

    return params


def init_culham_geometry(ds_mesh, ds_radialprofiles, *, aspect_ratio, kappa, delta, beta, Shafranov_shift, rhostar):
    """
    Initialise Culham geometry configuration.

    Parameters:
    -----------
    ds_mesh : xarray.Dataset
        Mesh dataset containing coordinate information
    ds_poloidalCSprofiles : xarray.Dataset
        Poloidal cross-section profiles dataset
    aspect_ratio : float
        Aspect ratio R0/a
    kappa : float
        Elongation parameter
    delta : float
        Triangularity parameter
    beta : float
        Beta parameter
    Shafranov_shift : bool
        Whether to include Shafranov shift
    rhostar : float
         minor radius divided by Larmor radius of reference

    Returns:
    --------
    xarray.Dataset
        Dataset containing Culham geometry information
    """

    (
        func_f_tor1,
        func_g_tor1,
        Delta_tor1,
        Delta_prime_tor1,
        E_tor1,
        T_tor1,
        E_prime_tor1,
        T_prime_tor1,
    ) = culham.Compute_radial_profile_metric(
        ds_radialprofiles["safety_factor_tor1"].values,
        ds_radialprofiles["pressure_tor1"].values,
        aspect_ratio,
        kappa,
        delta,
        beta,
    )

    # If Shafranov shift deactivated, then
    # Delta_tor1 = 0 & Delta_prime_tor1 = 0
    if not Shafranov_shift:
        Delta_tor1 *= 0.0
        Delta_prime_tor1 *= 0.0

    # Determines if 2D (tor1,tor2) coordinates (axi-symmetric geometry) or 3D
    # (tor1,tor2,tor3) coordinates
    tor1_values = ds_mesh.coords["tor1"].values
    tor2_values = ds_mesh.coords["tor2"].values
    tor3_values = ds_mesh.coords.get("tor3", None)
    nb_grid_tor1 = ds_mesh.sizes["tor1"]
    nb_grid_tor2 = len(tor2_values)
    nb_grid_tor3 = np.size(tor3_values)

    # Compute R, Z
    shape_RZ = (nb_grid_tor1, nb_grid_tor2, nb_grid_tor3)
    R_coord = np.zeros(shape_RZ, dtype=float)
    Z_coord = np.zeros(shape_RZ, dtype=float)
    for ir, ri in enumerate(tor1_values):
        for itheta, thetaj in enumerate(tor2_values):
            for iphi in range(nb_grid_tor3):
                indices = (ir, itheta, iphi)
                R_coord[indices] = culham.R(ri, thetaj, aspect_ratio, E_tor1, T_tor1, Delta_tor1, rhostar)
                Z_coord[indices] = culham.Z(ri, thetaj, aspect_ratio, E_tor1, T_tor1, Delta_tor1, rhostar)

    # Compute the covariant and contravariant metric tensor
    shape_cocontra = (3, 3, nb_grid_tor1, nb_grid_tor2, nb_grid_tor3)
    CovariantMetricTensor = np.zeros(shape_cocontra, dtype=float)
    ContravariantMetricTensor = np.zeros(shape_cocontra, dtype=float)
    for ir, ri in enumerate(tor1_values):
        for itheta, thetaj in enumerate(tor2_values):
            for iphi in range(nb_grid_tor3):
                cov_r2, cov_rtheta, cov_theta2 = culham.covariant_coefficients(
                    ri,
                    thetaj,
                    aspect_ratio,
                    E_tor1,
                    E_prime_tor1,
                    T_tor1,
                    T_prime_tor1,
                    Delta_tor1,
                    Delta_prime_tor1,
                    rhostar,
                )
                indices = (ir, itheta, iphi)
                CovariantMetricTensor[0, 0][indices] = cov_r2
                CovariantMetricTensor[1, 1][indices] = cov_theta2
                CovariantMetricTensor[0, 1][indices] = cov_rtheta
                CovariantMetricTensor[1, 0][indices] = cov_rtheta
                CovariantMetricTensor[2, 2][indices] = R_coord[indices] ** 2

                contra_r2, contra_rtheta, contra_theta2 = culham.contravariant_coefficients(
                    ri,
                    thetaj,
                    aspect_ratio,
                    E_tor1,
                    E_prime_tor1,
                    T_tor1,
                    T_prime_tor1,
                    Delta_tor1,
                    Delta_prime_tor1,
                    rhostar,
                )
                ContravariantMetricTensor[0, 0][indices] = contra_r2
                ContravariantMetricTensor[1, 1][indices] = contra_theta2
                ContravariantMetricTensor[0, 1][indices] = contra_rtheta
                ContravariantMetricTensor[1, 0][indices] = contra_rtheta
                ContravariantMetricTensor[2, 2][indices] = 1 / (R_coord[indices] ** 2)

    if nb_grid_tor3 == 1:
        R_coord = R_coord.squeeze()
        Z_coord = Z_coord.squeeze()
        ContravariantMetricTensor = ContravariantMetricTensor.squeeze()
        CovariantMetricTensor = CovariantMetricTensor.squeeze()

    # Save the Xarray.Dataset containing all the information on the Culham geometry
    # -> Determine toroidal coordinates and metrics
    tor_coord = ["tor1", "tor2", "tor3"] if tor3_values is not None else ["tor1", "tor2"]
    metric_array = list(range(3))
    metric_coord = ["metric1", "metric2"] + tor_coord
    # -> Save the Culham geometry parameters + coordinates
    ds_culham_geometry = xr.Dataset(
        data_vars={
            "rhostar": ((), rhostar),
            "aspect_ratio": ((), aspect_ratio),
            "kappa": ((), kappa),
            "delta": ((), delta),
            "beta": ((), beta),
        },
        coords={name: ds_mesh.coords[name].values for name in tor_coord},
    )
    # -> Save the Culham radial intermediate functions
    ds_culham_geometry = ds_culham_geometry.assign(func_f_tor1=("tor1", func_f_tor1))
    ds_culham_geometry = ds_culham_geometry.assign(func_g_tor1=("tor1", func_g_tor1))
    # -> Save R and Z
    ds_culham_geometry = ds_culham_geometry.assign(R_coord=(tor_coord, R_coord))
    ds_culham_geometry = ds_culham_geometry.assign(Z_coord=(tor_coord, Z_coord))
    # -> Save the co and contravariant metric tensor
    ds_culham_geometry = ds_culham_geometry.assign_coords(metric1=("metric1", metric_array))
    ds_culham_geometry = ds_culham_geometry.assign_coords(metric2=("metric2", metric_array))
    ds_culham_geometry = ds_culham_geometry.assign(
        CovariantMetricTensor=(metric_coord, CovariantMetricTensor[: len(metric_array), : len(metric_array), ...])
    )
    ds_culham_geometry = ds_culham_geometry.assign(
        ContravariantMetricTensor=(
            metric_coord,
            ContravariantMetricTensor[: len(metric_array), : len(metric_array), ...],
        )
    )
    # VG [begin: just for test. Waiting the possibility to directly read CovariantMetricTensor in DDC]
    ds_culham_geometry = ds_culham_geometry.assign(
        CovariantMetricTensor_11=(tor_coord, CovariantMetricTensor[0, 0, ...])
    )
    ds_culham_geometry = ds_culham_geometry.assign(
        CovariantMetricTensor_12=(tor_coord, CovariantMetricTensor[0, 1, ...])
    )
    ds_culham_geometry = ds_culham_geometry.assign(
        CovariantMetricTensor_21=(tor_coord, CovariantMetricTensor[1, 0, ...])
    )
    ds_culham_geometry = ds_culham_geometry.assign(
        CovariantMetricTensor_22=(tor_coord, CovariantMetricTensor[1, 1, ...])
    )
    ds_culham_geometry = ds_culham_geometry.assign(
        CovariantMetricTensor_33=(tor_coord, CovariantMetricTensor[2, 2, ...])
    )
    ds_culham_geometry = ds_culham_geometry.assign(
        ContravariantMetricTensor_11=(tor_coord, ContravariantMetricTensor[0, 0, ...])
    )
    ds_culham_geometry = ds_culham_geometry.assign(
        ContravariantMetricTensor_12=(tor_coord, ContravariantMetricTensor[0, 1, ...])
    )
    ds_culham_geometry = ds_culham_geometry.assign(
        ContravariantMetricTensor_21=(tor_coord, ContravariantMetricTensor[1, 0, ...])
    )
    ds_culham_geometry = ds_culham_geometry.assign(
        ContravariantMetricTensor_22=(tor_coord, ContravariantMetricTensor[1, 1, ...])
    )
    ds_culham_geometry = ds_culham_geometry.assign(
        ContravariantMetricTensor_33=(tor_coord, ContravariantMetricTensor[2, 2, ...])
    )
    # VG [end: just for test]

    return ds_culham_geometry


def init_magneticfield(ds_culham_geometry):
    """
    Initialise Culham magnetic field configuration.

    Parameters:
    -----------
    ds_culham_geometry : xarray.Dataset
        Culham geometry dataset

    Returns:
    --------
    xarray.Dataset
        Dataset containing magnetic field configuration
    """

    # Compute the current and d Psi / dr
    aspect_ratio = ds_culham_geometry.aspect_ratio.values
    rhostar = ds_culham_geometry.rhostar.values
    func_f_tor1 = ds_culham_geometry["func_f_tor1"].values
    func_g_tor1 = ds_culham_geometry["func_g_tor1"].values
    dPsidr_tor1 = aspect_ratio * func_f_tor1
    current_tor1 = aspect_ratio * func_g_tor1

    B_contra = culham.compute_magnetic_field_contra(
        aspect_ratio, func_f_tor1, func_g_tor1, ds_culham_geometry["ContravariantMetricTensor"].values, rhostar
    )
    B_norm = culham.compute_norm(B_contra, ds_culham_geometry["CovariantMetricTensor"].values)

    tor_coord = [key for key in ds_culham_geometry.coords.keys() if key.startswith("tor")]
    ds_magnetconf = ds_culham_geometry[tor_coord]
    ds_magnetconf = ds_magnetconf.assign(dPsidr_tor1=("tor1", dPsidr_tor1))
    ds_magnetconf = ds_magnetconf.assign(current_tor1=("tor1", current_tor1))
    ds_magnetconf = ds_magnetconf.assign(B_contra=(["metric1"] + tor_coord, B_contra))
    ds_magnetconf = ds_magnetconf.assign(B_tor1_contra=(tor_coord, B_contra[0, :, :]))
    ds_magnetconf = ds_magnetconf.assign(B_tor2_contra=(tor_coord, B_contra[1, :, :]))
    ds_magnetconf = ds_magnetconf.assign(B_tor3_contra=(tor_coord, B_contra[2, :, :]))
    ds_magnetconf = ds_magnetconf.assign(B_norm=(tor_coord, B_norm))

    return ds_magnetconf


def init_all(inputYAMLfile):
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
            ds_mesh.coords["tor1"].values, ds_mesh.coords["tor2"].values, ds_species_info
        )
        ds_radialprofiles = init_radialprofiles(dic_geom["q0"], dic_geom["qa"], ds_fluidmoments)
        end_time = time.time()
        print(f"time to generate profiles is : {end_time - start_time} s")

        start_time = time.time()
        if GVEC_AVAILABLE:
            try:
                # Initialisation of the geometry (choose between Culham and
                # GVEC)
                ds_geometry, ds_magnetfield = init_gvec_geometry(
                    ds_mesh,
                    ds_radialprofiles,
                    aspect_ratio=dic_geom["aspect_ratio"],
                    kappa=dic_geom["kappa"],
                    delta=dic_geom["delta"],
                    beta=dic_geom["beta"],
                    rhostar=dic_geom["rhostar"],
                )
                print("Using GVEC geometry")
                end_time = time.time()
                print(f"time to generate geometry is : {end_time - start_time} s")

            except (ImportError, RuntimeError, ValueError) as e:
                print(f"GVEC geometry failed, falling back to Culham: {e}")
                ds_geometry = init_culham_geometry(
                    ds_mesh,
                    ds_radialprofiles,
                    aspect_ratio=dic_geom["aspect_ratio"],
                    kappa=dic_geom["kappa"],
                    delta=dic_geom["delta"],
                    beta=dic_geom["beta"],
                    Shafranov_shift=dic_geom["Shafranov_shift"],
                    rhostar=dic_geom["rhostar"],
                )
        else:
            ds_geometry = init_culham_geometry(
                ds_mesh,
                ds_radialprofiles,
                aspect_ratio=dic_geom["aspect_ratio"],
                kappa=dic_geom["kappa"],
                delta=dic_geom["delta"],
                beta=dic_geom["beta"],
                Shafranov_shift=dic_geom["Shafranov_shift"],
                rhostar=dic_geom["rhostar"],
            )
            end_time = time.time()
            print(f"time to generate geometry is : {end_time - start_time} s")

            # Initialisation of the magnetic field
            start_time = time.time()
            ds_magnetfield = init_magneticfield(ds_geometry)
            end_time = time.time()
            print(f"time to generate magnetic field is : {end_time - start_time} s")

        final_time = time.time()
        print(f"--> Total time to generate magnetic configuration is : {final_time - initial_time} s")

    return [ds_mesh, ds_species_info, ds_fluidmoments, ds_radialprofiles, ds_geometry, ds_magnetfield]
