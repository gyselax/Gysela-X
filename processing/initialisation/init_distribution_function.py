# SPDX-License-Identifier: MIT

"""
Created on 2024-01-04

 Contains functions to initialise the distribution function

@author: P. Donnel & V. Grandgirard
"""

import numpy as np
import xarray as xr
import time
import yaml

from yaml.loader import SafeLoader

import utils.function_utils as fut

import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Construct a Maxwellian distribution function
def Maxwellian_func( N_loc, Upar_loc, T_loc, B_loc, vpar_loc, mu_loc):
    """
    Construct a Maxellian distribution function
    """

    # Compute  Energy = (0.5 * (vpar_loc - Upar_loc)**2 + mu_loc * B_loc) / T_loc in a vectorize way
    Energy = np.add.outer(0.5 * (vpar_loc - Upar_loc)**2,  mu_loc * B_loc) / T_loc

    return N_loc * (1. / (2.0 * np.pi * T_loc))**1.5 * np.exp( - Energy)


def init_Maxwellian(ds_magnetconf):

    start_time = time.time()
    toroidal_coords = {coord: ds_magnetconf.coords[coord] 
                       for coord in ds_magnetconf.coords if coord.startswith('tor')}
    shape_fdistribu = (ds_magnetconf.sizes['species'],
                       ds_magnetconf.sizes['tor1'],
                       ds_magnetconf.sizes['tor2'],
                       ds_magnetconf.sizes['vpar'],
                       ds_magnetconf.sizes['mu'])
    ds_fdistribu = xr.Dataset(coords=toroidal_coords,
                              data_vars = {
                                  'time_saved': ((), 0.),
                                  'fdistribu_sptor2Dv2D': 
                                  (['species','tor1','tor2', 'vpar', 'mu'],
                                   np.zeros(shape_fdistribu, dtype=float)) 
                              })
    N_sptor2D = ds_magnetconf['density_sptor2D']
    T_sptor2D = ds_magnetconf['temperature_sptor2D']
    Upar_sptor2D = ds_magnetconf['Upar_sptor2D']
    B_norm = ds_magnetconf['B_norm']

    # Align arrays for broadcasting
    vpar_expanded = ds_magnetconf['vpar'].broadcast_like(ds_fdistribu)
    mu_expanded = ds_magnetconf['mu'].broadcast_like(ds_fdistribu)
    Upar_expanded = Upar_sptor2D.broadcast_like(ds_fdistribu)
    B_norm_expanded = B_norm.broadcast_like(ds_fdistribu)

    # Calculate energy = ((vpar - Upar)**2 + (2* mu * B_norm / ms)) / 2 vTs**2 with vTs = sqrt(Ts/ms)  
    energy = 0.5 * (vpar_expanded - Upar_expanded)**2 + mu_expanded * B_norm_expanded

    # Initialise the distribution function as a Maxwellian
    #  f = ns * / ( sqrt(2* pi) * vTs)**3 with vTs = sqrt(Ts/ms)  
    ds_fdistribu['fdistribu_sptor2Dv2D'] = ((N_sptor2D / (2 * np.pi * T_sptor2D)**1.5).broadcast_like(ds_fdistribu) *
        np.exp(-energy))

    final_time = time.time()
    print('--> Total time to initialise the distribution function is : {} s'.format(final_time-start_time))

    return ds_fdistribu
