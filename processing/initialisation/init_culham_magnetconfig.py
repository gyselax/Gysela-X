# SPDX-License-Identifier: MIT

"""
Created on 2023-11-17

 Contains functions to initialise the magnetic configuration for the TokamAxi geometry
  - mesh
  - magnetic field

@author: P. Donnel & V. Grandgirard
"""

import numpy as np
import xarray as xr
import time
import yaml

from yaml.loader import SafeLoader

import func_culham_equilibrium as culham
import utils.function_utils as fut
import utils.math_utils as mut


def init_mesh(dic_mesh):
    param_dims = {}
    param_dims['tor1'] = {'boundary': 'GREVILLE', 'spline_degree':3}
    param_dims['tor2'] = {'boundary': 'PERIODIC', 'spline_degree':3}
    param_dims['tor3'] = {'boundary': 'PERIODIC', 'spline_degree':3}
    param_dims['vpar'] = {'boundary': 'HERMITE', 'spline_degree':3}
    param_dims['mu'] = {'boundary': 'HERMITE', 'spline_degree':3}

    # Initialise lists for coordinates and their properties
    coords = {}
    nb_bkpoints = {}

    # Loop to extract coordinate names and their properties
    for key in dic_mesh:
        if 'ncell' in key:  # Check for number of cells
            name = key.split('ncell_bkpoints_')[1]  # Extract coordinate name
            nb_bkpoints[name] = dic_mesh[key] + 1       # Store number of breakpoints
        elif 'npts' in key:  # Check for number of cells
            name = key.split('npts_')[1]  # Extract coordinate name
            # Store number of breakpoints
            nb_bkpoints[name] = mut.get_n_break_points(dic_mesh[key],
                                                       param_dims[name]['boundary'],
                                                       param_dims[name]['spline_degree'])
        elif 'min_' in key:  # Check for minimum values
            name = key.split('min_')[1]        # Extract coordinate name
            coords[name] = {'min': dic_mesh[key]}  # Initialise min value
        elif 'max_' in key:  # Check for maximum values
            name = key.split('max_')[1]      # Extract coordinate name
            coords[name]['max'] = dic_mesh[key]  # Add max value

    # Create breakpoints and grid associated to each direction
    for name in coords.keys(): 
        coords[name]['breakpoints'] = np.linspace(coords[name]['min'], 
                                                  coords[name]['max'], 
                                                  nb_bkpoints[name])
        coords[name]['grid'] = mut.get_greville_points(coords[name]['breakpoints'],
                                                       param_dims[name]['boundary'],
                                                       spline_degree = param_dims[name]['spline_degree'])
        grid = coords[name]['grid']
        dx = (grid[1:]-grid[:-1])
        print(name, min(dx), max(dx), max(dx)-min(dx))

    # Create the xarray Dataset with the extracted coordinates
    ds_mesh = xr.Dataset(
        data_vars={
        **{f'breakpoints_{name}': coords[name]['breakpoints']
            for name in coords.keys()}
        },
        coords={name: coords[name]['grid'] for name in coords.keys()}
    )
    return ds_mesh


def init_species_info(dic_species_info):

    As = np.array([spec['mass'] for spec in dic_species_info])
    Zs = np.array([spec['charge'] for spec in dic_species_info])
    Ns_min = np.array([spec['N_min'] for spec in dic_species_info])
    Ts_min = np.array([spec['T_min'] for spec in dic_species_info])
    species_name = [spec['name'] for spec in dic_species_info]
    ispecies = np.arange(len(dic_species_info),dtype=np.int32)

    #VG#ds_species_info = xr.Dataset(coords={'species':species_name})
    ds_species_info = xr.Dataset(coords={'species':ispecies})
    ds_species_info = ds_species_info.assign(masses=('species',As))
    ds_species_info = ds_species_info.assign(charges=('species',Zs))
    ds_species_info = ds_species_info.assign(Ns_min=('species',Ns_min))
    ds_species_info = ds_species_info.assign(Ts_min=('species',Ts_min))

    return ds_species_info


def init_poloidalCSprofiles(tor1_values, tor2_values, ds_species_info, q0, qa):
    '''
    Initialisation of the poloidal cross-section profiles
    '''

    nspecies = ds_species_info.sizes['species']

    # Initialise the safety factor
    q_tor1 = fut.parabolic_prof(q0, qa, tor1_values)

    # Initialise the density (N) and temperature (T) profiles for each species
    N_sptor1tor2 = np.array([
    [
        [fut.parabolic_prof(1.0, N_min, ri) for _ in tor2_values]
        for ri in tor1_values
    ]
    for N_min in ds_species_info['Ns_min']
    ])

    T_sptor1tor2 = np.array([
    [
        [fut.parabolic_prof(1.0, T_min, ri) for _ in tor2_values]
        for ri in tor1_values
    ]
    for T_min in ds_species_info['Ts_min']
    ])

    # Initialisation of the mean velocity (Upar)
    # [TODO] See how Upar must be initialised
    Upar_sptor1tor2 = np.zeros((nspecies, len(tor1_values), len(tor2_values)), dtype=float)
    
    # Deduce the averaged pressure (p) profile
    p_tor1 = np.sum([np.mean(N_sptor1tor2[ispec, :, :], axis=1) * 
                     np.mean(T_sptor1tor2[ispec, :, :], axis=1) 
                     for ispec in range(nspecies)], axis=0)

    # --> Save the radial profiles in a Xarray.Dataset
    ds_poloidalCSprofiles = xr.Dataset(
        data_vars={ 'q0': ((), q0)
                   , 'qa': ((), qa)
                   , 'safety_factor_tor1': ('tor1', q_tor1)
                   , 'pressure_tor1': ('tor1', p_tor1)
                   , 'density_sptor2D': (['species', 'tor1', 'tor2'], N_sptor1tor2)
                   , 'temperature_sptor2D': (['species', 'tor1', 'tor2'], T_sptor1tor2)
                   , 'Upar_sptor2D': (['species', 'tor1', 'tor2'], Upar_sptor1tor2)
        },
        coords={'species': ds_species_info.coords['species'].values,
                'tor1': tor1_values}
    )
    return ds_poloidalCSprofiles


def init_culham_geometry(ds_mesh, ds_poloidalCSprofiles, R0, kappa, delta, beta, Shafranov_shift):

    func_f_tor1, func_g_tor1, Delta_tor1, Delta_prime_tor1, E_tor1, T_tor1, E_prime_tor1, T_prime_tor1 = \
        culham.Compute_radial_profile_metric(
            ds_poloidalCSprofiles['safety_factor_tor1'].values, 
            ds_poloidalCSprofiles['pressure_tor1'].values, 
            R0, kappa, delta, beta)

    # If Shafranov shift deactivated, then
    # Delta_tor1 = 0 & Delta_prime_tor1 = 0
    if Shafranov_shift == False:
        Delta_tor1 *= 0.
        Delta_prime_tor1 *= 0.
        
    # Determines if 2D (tor1,tor2) coordinates (axi-symmetric geometry) or 3D (tor1,tor2,tor3) coordinates
    tor1_values = ds_mesh.coords['tor1'].values
    tor2_values = ds_mesh.coords['tor2'].values
    tor3_values = ds_mesh.coords.get('tor3', None)
    nb_grid_tor1 = ds_mesh.sizes['tor1']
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
                R_coord[indices] = culham.R(ri, thetaj, R0, E_tor1, T_tor1, Delta_tor1)
                Z_coord[indices] = culham.Z(ri, thetaj, R0, E_tor1, T_tor1, Delta_tor1)
    
    # Compute the covariant and contravariant metric tensor
    shape_cocontra = (3, 3, nb_grid_tor1, nb_grid_tor2, nb_grid_tor3)
    CovariantMetricTensor = np.zeros(shape_cocontra, dtype=float)
    ContravariantMetricTensor = np.zeros(shape_cocontra, dtype=float)
    for ir, ri in enumerate(tor1_values):
        for itheta, thetaj in enumerate(tor2_values):
            for iphi in range(nb_grid_tor3):
                cov_r2, cov_rtheta, cov_theta2 = culham.covariant_coefficients \
                                                 (ri, thetaj, R0, E_tor1, E_prime_tor1, T_tor1, T_prime_tor1, Delta_tor1, Delta_prime_tor1)
                indices = (ir, itheta, iphi)
                CovariantMetricTensor[0, 0][indices] = cov_r2
                CovariantMetricTensor[1, 1][indices] = cov_theta2
                CovariantMetricTensor[0, 1][indices] = cov_rtheta
                CovariantMetricTensor[1, 0][indices] = cov_rtheta
                CovariantMetricTensor[2, 2][indices] = R_coord[indices]**2

                contra_r2, contra_rtheta, contra_theta2 = culham.contravariant_coefficients \
                                                          (ri, thetaj, R0, E_tor1, E_prime_tor1, T_tor1, T_prime_tor1, Delta_tor1, Delta_prime_tor1)
                ContravariantMetricTensor[0, 0][indices] = contra_r2
                ContravariantMetricTensor[1, 1][indices] = contra_theta2
                ContravariantMetricTensor[0, 1][indices] = contra_rtheta
                ContravariantMetricTensor[1, 0][indices] = contra_rtheta
                ContravariantMetricTensor[2, 2][indices] = 1 / (R_coord[indices]**2)

    if nb_grid_tor3==1:
        R_coord = R_coord.squeeze()
        Z_coord = Z_coord.squeeze()
        ContravariantMetricTensor = ContravariantMetricTensor.squeeze()
        CovariantMetricTensor = CovariantMetricTensor.squeeze()
    
    # Save the Xarray.Dataset containing all the information on the Culham geometry
    # -> Determine toroidal coordinates and metrics
    tor_coord = ['tor1', 'tor2', 'tor3'] if tor3_values is not None else ['tor1', 'tor2']
    metric_array =  list(range(3))
    metric_coord = ['metric1', 'metric2'] + tor_coord
    # -> Save the Culham geometry parameters + coordinates 
    ds_culham_geometry = xr.Dataset(
        data_vars={ 'R0': ((), R0)
                   , 'kappa': ((), kappa)
                   , 'delta': ((), delta)
                   , 'beta': ((), beta)
        },
        coords={name: ds_mesh.coords[name].values for name in tor_coord})
    # -> Save the Culham radial intermediate functions
    ds_culham_geometry = ds_culham_geometry.assign(func_f_tor1=('tor1', func_f_tor1))
    ds_culham_geometry = ds_culham_geometry.assign(func_g_tor1=('tor1', func_g_tor1))
    # -> Save R and Z
    ds_culham_geometry = ds_culham_geometry.assign(R_coord=(tor_coord, R_coord))
    ds_culham_geometry = ds_culham_geometry.assign(Z_coord=(tor_coord, Z_coord))
    # -> Save the co and contravariant metric tensor
    ds_culham_geometry = ds_culham_geometry.assign_coords(metric1=('metric1',metric_array))
    ds_culham_geometry = ds_culham_geometry.assign_coords(metric2=('metric2',metric_array))
    ds_culham_geometry = ds_culham_geometry.assign(
        CovariantMetricTensor=(metric_coord, CovariantMetricTensor[:len(metric_array),:len(metric_array), ...])) 
    ds_culham_geometry = ds_culham_geometry.assign(
        ContravariantMetricTensor=(metric_coord, ContravariantMetricTensor[:len(metric_array),:len(metric_array), ...]))
    #VG [begin: just for test. Waiting the possibility to directly read CovariantMetricTensor in DDC]
    ds_culham_geometry = ds_culham_geometry.assign(
        CovariantMetricTensor_11=(tor_coord, CovariantMetricTensor[0,0, ...])) 
    ds_culham_geometry = ds_culham_geometry.assign(
        CovariantMetricTensor_12=(tor_coord, CovariantMetricTensor[0,1, ...])) 
    ds_culham_geometry = ds_culham_geometry.assign(
        CovariantMetricTensor_21=(tor_coord, CovariantMetricTensor[1,0, ...])) 
    ds_culham_geometry = ds_culham_geometry.assign(
        CovariantMetricTensor_22=(tor_coord, CovariantMetricTensor[1,1, ...]))
    ds_culham_geometry = ds_culham_geometry.assign(
        CovariantMetricTensor_33=(tor_coord, CovariantMetricTensor[2,2, ...])) 
    ds_culham_geometry = ds_culham_geometry.assign(
        ContravariantMetricTensor_11=(tor_coord, ContravariantMetricTensor[0,0, ...])) 
    ds_culham_geometry = ds_culham_geometry.assign(
        ContravariantMetricTensor_12=(tor_coord, ContravariantMetricTensor[0,1, ...])) 
    ds_culham_geometry = ds_culham_geometry.assign(
        ContravariantMetricTensor_21=(tor_coord, ContravariantMetricTensor[1,0, ...])) 
    ds_culham_geometry = ds_culham_geometry.assign(
        ContravariantMetricTensor_22=(tor_coord, ContravariantMetricTensor[1,1, ...]))
    ds_culham_geometry = ds_culham_geometry.assign(
        ContravariantMetricTensor_33=(tor_coord, ContravariantMetricTensor[2,2, ...])) 
    #VG [end: just for test]

    return ds_culham_geometry


def init_culham_magneticfield(ds_culham_geometry):

    # Compute the current and d Psi / dr
    R0 = ds_culham_geometry.R0.values
    func_f_tor1 = ds_culham_geometry['func_f_tor1'].values
    func_g_tor1 = ds_culham_geometry['func_g_tor1'].values
    dPsidr_tor1 = R0 * func_f_tor1 
    current_tor1 = R0 * func_g_tor1 

    B_contra = culham.compute_magnetic_field_contra(R0, func_f_tor1, func_g_tor1, 
                                                    ds_culham_geometry['ContravariantMetricTensor'].values)
    B_norm = culham.compute_norm(B_contra, ds_culham_geometry['CovariantMetricTensor'].values)

    tor_coord = [key for key in ds_culham_geometry.coords.keys() if key.startswith('tor')]
    ds_magnetconf = ds_culham_geometry[tor_coord]
    ds_magnetconf = ds_magnetconf.assign(dPsidr_tor1=('tor1', dPsidr_tor1)) 
    ds_magnetconf = ds_magnetconf.assign(current_tor1=('tor1', current_tor1)) 
    ds_magnetconf = ds_magnetconf.assign(B_contra=(['metric1'] + tor_coord, B_contra))
    ds_magnetconf = ds_magnetconf.assign(B_tor1_contra=(tor_coord, B_contra[0,:,:]))
    ds_magnetconf = ds_magnetconf.assign(B_tor2_contra=(tor_coord, B_contra[1,:,:]))
    ds_magnetconf = ds_magnetconf.assign(B_tor3_contra=(tor_coord, B_contra[2,:,:]))
    ds_magnetconf = ds_magnetconf.assign(B_norm=(tor_coord, B_norm)) 

    return ds_magnetconf 


def init_culham_magnetconfig(inputYAMLfile):

    with open(inputYAMLfile) as f:
        d_input = yaml.load(f, Loader=SafeLoader)
        dic_mesh = d_input['Mesh']
        dic_species_info = d_input['SpeciesInfo']
        dic_geom = d_input['Geometry']
        # hat_R0 = R0 / a = aspect ratio where hat_R0 is the normalised major radius. 
        #   For readability hat_ prefix is not kept.
        dic_geom['R0'] = dic_geom['aspect_ratio']  

        # Initialisation of the mesh (breakpoints + grid)
        initial_time = start_time = time.time()
        ds_mesh = init_mesh(dic_mesh)
        end_time = time.time()
        print('time to generate mesh is : {} s'.format(end_time-start_time))

        # Initialisation of species info
        ds_species_info = init_species_info(dic_species_info)

        # Initialisation of the radial and poloidal cross-section profiles
        start_time = time.time()
        ds_poloidalCSprofiles = init_poloidalCSprofiles(ds_mesh.coords['tor1'].values, 
                                                        ds_mesh.coords['tor2'].values, 
                                                        ds_species_info, dic_geom['q0'], dic_geom['qa'])
        end_time = time.time()
        print('time to generate profiles is : {} s'.format(end_time-start_time))

        # Initialisation of the Culham geometry
        start_time = time.time()
        ds_culham_geometry = init_culham_geometry(ds_mesh, ds_poloidalCSprofiles, 
                                                    dic_geom['R0'], dic_geom['kappa'], dic_geom['delta'], dic_geom['beta'], dic_geom['Shafranov_shift'])
        end_time = time.time()
        print('time to generate Culham geometry is : {} s'.format(end_time-start_time))

        # Initialisation of the magnetic field 
        start_time = time.time()
        ds_magnetfield = init_culham_magneticfield(ds_culham_geometry)
        end_time = time.time()
        print('time to generate magnetic field is : {} s'.format(end_time-start_time))

        final_time = time.time()

        print('--> Total time to generate magnetic configuration is : {} s'.format(final_time-initial_time))

    return [ds_mesh, ds_species_info, 
            ds_poloidalCSprofiles, ds_culham_geometry, ds_magnetfield]


