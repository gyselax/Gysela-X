# SPDX-License-Identifier: MIT

"""
Created on 2025-07-18

 Contains functions to initialise the electric potential

@author: P. Donnel 
"""

import numpy as np
import xarray as xr
import time
import yaml
from yaml.loader import SafeLoader

# Construct the perturbation for the test of the dynamic of Geodesic Acoustic Modes

def init_cos( radial_mode_number, rho_loc):
    """
    Phi = 1 - cos(phase) with 
    phase = (radial_mode_number + 1) * 2 * pi * rho with rho = r/a
    """
    phase = (radial_mode_number + 1) * 2.0 * np.pi * rho_loc

    return 1.0 - np.cos(phase)


def GAM_initialisation(ds_magnetconf, inputYAMLfile):

    start_time = time.time()

    # Extract the inputs from the field 'Electric_perturbation'
    with open(inputYAMLfile) as f:
        d_input = yaml.load(f, Loader=SafeLoader)
        dic_phi = d_input['Electric_perturbation']

        amplitude = dic_phi['amplitude']
        radial_mode_number = dic_phi['radial_mode_number']


    tor1 = ds_magnetconf['tor1']
    rho = tor1 / tor1[-1]

    potential_radial = amplitude * init_cos( radial_mode_number, rho )

    
    toroidal_coords = {coord: ds_magnetconf.coords[coord] 
                       for coord in ds_magnetconf.coords if coord.startswith('tor')}
    shape_potential = (ds_magnetconf.sizes['tor1'],
                       ds_magnetconf.sizes['tor2'])

    ds_potential = xr.Dataset(coords=toroidal_coords,
                              data_vars = {
                                  'time_saved': ((), 0.),
                                  'electrostatic_potential_tor2D': 
                                  (['tor1','tor2'],
                                   np.zeros(shape_potential, dtype=float)) 
                              })

    # Initialise the electric potential

    ds_potential['electrostatic_potential_tor2D'] = potential_radial.broadcast_like(ds_potential)

    final_time = time.time()
    print('--> Total time to initialise the electric potential : {} s'.format(final_time-start_time))

    return ds_potential
