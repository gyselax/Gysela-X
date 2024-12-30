# SPDX-License-Identifier: MIT

"""
Created on 2023-11-17

 Contains functions to initialise the magnetic configuration for the TokamAxi geometry
  - mesh
  - magnetic field

@author: P. Donnel & V. Grandgirard
"""

import numpy as np
#VG#import h5py as h5
#VG#import time
import xarray as xr
import yaml
#VG#
#VG#from argparse import ArgumentParser
#VG#from pathlib import Path
from yaml.loader import SafeLoader

import func_culham_equilibrium as culham
import utils.function_utils as fut
import utils.math_utils as mut

def init_mesh(dic_mesh):
    param_dims = {}
    param_dims['tor1'] = {'endpoint': False, 'boundary': 'GREVILLE', 'spline_degree':3}
    param_dims['tor2'] = {'endpoint': True, 'boundary': 'PERIODIC', 'spline_degree':3}
    param_dims['tor3'] = {'endpoint': True, 'boundary': 'PERIODIC', 'spline_degree':3}
    param_dims['vpar'] = {'endpoint': False, 'boundary': 'HERMITE', 'spline_degree':3}
    param_dims['mu'] = {'endpoint': False, 'boundary': 'HERMITE', 'spline_degree':3}

    # Initialize lists for coordinates and their properties
    coords = {}
    nb_bkpoints = {}

    # Loop to extract coordinate names and their properties
    for key in dic_mesh:
        if 'ncell' in key:  # Check for number of cells
            name = key.split('ncell_bkpoints_')[1]  # Extract coordinate name
            nb_bkpoints[name] = dic_mesh[key] + 1       # Store number of breakpoints
        elif 'min_' in key:  # Check for minimum values
            name = key.split('min_')[1]        # Extract coordinate name
            coords[name] = {'min': dic_mesh[key]}  # Initialize min value
        elif 'max_' in key:  # Check for maximum values
            name = key.split('max_')[1]      # Extract coordinate name
            coords[name]['max'] = dic_mesh[key]  # Add max value

    # Create breakpoints and grid associated to each direction
    for name in coords.keys(): 
        coords[name]['breakpoints'] = np.linspace(coords[name]['min'], 
                                                  coords[name]['max'], 
                                                  nb_bkpoints[name],
                                                  param_dims[name]['endpoint'])
        coords[name]['grid'] = mut.get_greville_points(coords[name]['breakpoints'],
                                                       param_dims[name]['boundary'],
                                                       spline_degree = param_dims[name]['spline_degree'])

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
    ispecies = np.arange(len(dic_species_info))

    ds_species_info = xr.Dataset(coords={'species':ispecies})
    ds_species_info = ds_species_info.assign(masses=('species',As))
    ds_species_info = ds_species_info.assign(charges=('species',Zs))
    ds_species_info = ds_species_info.assign(Ns_min=('species',Ns_min))
    ds_species_info = ds_species_info.assign(Ts_min=('species',Ts_min))

    return ds_species_info


def init_radial_profiles(dic_species_info, dic_geom, tor1_values):

    # Initialise the safety factor
    q_tor1 = fut.parabolic_prof(dic_geom['q0'], dic_geom['qa'], tor1_values)

    # Initialise the density (N) and temperature (T) profiles for each species
    nspecies = len(dic_species_info)
    N_sptor1 = np.array([
        [fut.parabolic_prof(1.0, spec['N_min'], ri) 
         for ri in tor1_values]
         for spec in dic_species_info
    ])
    T_sptor1 = np.array([
        [fut.parabolic_prof(1.0, spec['T_min'], ri) 
         for ri in tor1_values]
         for spec in dic_species_info
    ])
    
    # Deduce the averaged pressure (p) profile
    p_tor1 = np.sum([N_sptor1[ispec, :] * T_sptor1[ispec, :] for ispec in range(nspecies)], axis=0)

    return [q_tor1, p_tor1, N_sptor1, T_sptor1] 


def init_culham_geometry_tor1tor2(dic_species_info, dic_geom, tor1_values, tor2_values):

    [q_tor1, p_tor1, N_sptor1, T_sptor1] = init_radial_profiles(dic_species_info, dic_geom, tor1_values)

    func_f_tor1, func_g_tor1, Delta_tor1, Delta_prime_tor1, E_tor1, T_tor1, E_prime_tor1, T_prime_tor1 = \
        culham.Compute_radial_profile_metric(
            q_tor1, p_tor1, dic_geom['R0'], dic_geom['kappa'], dic_geom['delta'], dic_geom['beta'])

    dic_culham_geometry = {
        'safetyfactor_tor1': q_tor1,
        'pressure_tor1': p_tor1,
        'func_f_tor1': func_f_tor1,
        'func_g_tor1': func_g_tor1,
        'N_sptor1': N_sptor1,
        'T_sptor1': T_sptor1,
    }
    
    # Compute R, Z 
    nb_grid_tor1 = np.size(tor1_values)
    nb_grid_tor2 = np.size(tor2_values)
    R_tor1tor2 = np.zeros((nb_grid_tor1, nb_grid_tor2), dtype=float)
    Z_tor1tor2 = np.zeros((nb_grid_tor1, nb_grid_tor2), dtype=float)
    for ir, ri in enumerate(tor1_values):
        for itheta, thetaj in enumerate(tor2_values):
            R_tor1tor2[ir, itheta] = culham.R(ri, thetaj, dic_geom['R0'], E_tor1, T_tor1, Delta_tor1)
            Z_tor1tor2[ir, itheta] = culham.Z(ri, thetaj, dic_geom['R0'], E_tor1, T_tor1, Delta_tor1)
    
    # Compute the covariant and contravariant matrices
    CovariantRZ_tor1tor2 = np.zeros((3, 3, nb_grid_tor1, nb_grid_tor2), dtype=float)
    ContravariantRZ_tor1tor2 = np.zeros((3, 3, nb_grid_tor1, nb_grid_tor2), dtype=float)
    for ir, ri in enumerate(tor1_values):
        for itheta, thetaj in enumerate(tor2_values):
            cov_r2, cov_rtheta, cov_theta2 = culham.covariant_coefficients \
                                             (ri, thetaj, dic_geom['R0'], E_tor1, E_prime_tor1, T_tor1, T_prime_tor1, Delta_tor1, Delta_prime_tor1)
            CovariantRZ_tor1tor2[0, 0, ir, itheta] = cov_r2
            CovariantRZ_tor1tor2[1, 1, ir, itheta] = cov_theta2
            CovariantRZ_tor1tor2[0, 1, ir, itheta] = cov_rtheta
            CovariantRZ_tor1tor2[1, 0, ir, itheta] = cov_rtheta
            CovariantRZ_tor1tor2[2, 2, ir, itheta] = R_tor1tor2[ir, itheta]**2

            contra_r2, contra_rtheta, contra_theta2 = culham.contravariant_coefficients \
                                                      (ri, thetaj, dic_geom['R0'], E_tor1, E_prime_tor1, T_tor1, T_prime_tor1, Delta_tor1, Delta_prime_tor1)
            ContravariantRZ_tor1tor2[0, 0, ir, itheta] = contra_r2
            ContravariantRZ_tor1tor2[1, 1, ir, itheta] = contra_theta2
            ContravariantRZ_tor1tor2[0, 1, ir, itheta] = contra_rtheta
            ContravariantRZ_tor1tor2[1, 0, ir, itheta] = contra_rtheta
            ContravariantRZ_tor1tor2[2, 2, ir, itheta] = 1 / (R_tor1tor2[ir, itheta]**2)

    dic_culham_geometry['R_tor1tor2'] = R_tor1tor2
    dic_culham_geometry['Z_tor1tor2'] = Z_tor1tor2
    dic_culham_geometry['ContravariantRZ_tor1tor2'] = ContravariantRZ_tor1tor2
    dic_culham_geometry['CovariantRZ_tor1tor2'] = CovariantRZ_tor1tor2

    return dic_culham_geometry


def init_culham_magneticfield_tor1tor2(dic_geom, dic_culham_geometry):

    # Compute the current and d Psi / dr
    R0 = dic_geom['R0']
    func_f_tor1 = dic_culham_geometry['func_f_tor1']
    func_g_tor1 = dic_culham_geometry['func_g_tor1']
    dPsidr_tor1 = R0 * func_f_tor1 
    current_tor1 = R0 * func_g_tor1 

    nb_grid_tor1, nb_grid_tor2 = dic_culham_geometry['R_tor1tor2'].shape

    B_norm = np.zeros((nb_grid_tor1, nb_grid_tor2), dtype=float)
    #VG#Bcontra = np.zeros((nb_grid_tor1, nb_grid_tor2), dtype=float)

    for ir in range(nb_grid_tor1):
        for itheta in range(nb_grid_tor2):
            vec_B = culham.compute_magnetic_field_contra(R0, func_f_tor1[ir], func_g_tor1[ir], 
                                                                        dic_culham_geometry['ContravariantRZ_tor1tor2'][:, :, ir, itheta])
            B_norm[ir,itheta] = culham.compute_norm(vec_B, dic_culham_geometry['CovariantRZ_tor1tor2'][:, :, ir, itheta])

    return [dPsidr_tor1, current_tor1, B_norm]


def init_magnetconfig_forTokamaxi(inputYAMLfile):

    with open(inputYAMLfile) as f:
        d_input = yaml.load(f, Loader=SafeLoader)
        dic_mesh = d_input['Mesh']
        dic_species_info = d_input['SpeciesInfo']
        dic_geom = d_input['Geometry']
        dic_geom['R0'] = dic_geom['aspect_ratio']  #VG ???

        # Initialisation of the mesh (breakpoints + grid)
        ds_mesh = init_mesh(dic_mesh)

        # Initialisation of the Culham geometry
        dic_culham_geometry = init_culham_geometry_tor1tor2(dic_species_info, dic_geom, 
                                                   ds_mesh.coords['tor1'].values, ds_mesh.coords['tor2'].values)
        
        ds_magnetconf = ds_mesh.assign(R_tor1tor2=(['tor1', 'tor2'], dic_culham_geometry['R_tor1tor2']))
        ds_magnetconf = ds_magnetconf.assign(Z_tor1tor2=(['tor1', 'tor2'], dic_culham_geometry['Z_tor1tor2']))
        ds_magnetconf = ds_magnetconf.assign_coords(metric1=('metric1',[0,1,2]))
        ds_magnetconf = ds_magnetconf.assign_coords(metric2=('metric2',[0,1,2]))
        ds_magnetconf = ds_magnetconf.assign(Covariant_matrix=(['metric1','metric2','tor1','tor2'], dic_culham_geometry['CovariantRZ_tor1tor2'])) 
        ds_magnetconf = ds_magnetconf.assign(Contravariant_matrix=(['metric1','metric2','tor1','tor2'], dic_culham_geometry['ContravariantRZ_tor1tor2'])) 

        # Initialisation of the magnetic field 
        [dPsidr_tor1, current_tor1, Bnorm_tor1tor2] = init_culham_magneticfield_tor1tor2(dic_geom, dic_culham_geometry)
        ds_magnetconf = ds_magnetconf.assign(dPsidr_tor1=('tor1', dPsidr_tor1)) 
        ds_magnetconf = ds_magnetconf.assign(current_tor1=('tor1', current_tor1)) 
        ds_magnetconf = ds_magnetconf.assign(Bnorm_tor1tor2=(['tor1', 'tor2'], Bnorm_tor1tor2)) 

        # Save 
        ds_species_info = init_species_info(dic_species_info)
        ds_gysela = xr.merge([ds_magnetconf, ds_species_info])

    return ds_gysela