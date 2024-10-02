# SPDX-License-Identifier: MIT

"""
Created on 2023-11-17

 This python script initialise the distribution function that
 will be read by GYSELA

@author: P. Donnel & V. Grandgirard
"""

import numpy as np
import matplotlib.pyplot as plt
import h5py as h5
import time
import xarray as xr
import yaml

from argparse import ArgumentParser
from pathlib import Path
from yaml.loader import SafeLoader

import sys
import os

# getting the name of the directory
# where the this file is present.
current = os.path.dirname(os.path.realpath(__file__))

# Getting the parent directory name
# where the current directory is present.
parent = os.path.dirname(current)

# adding the parent directory to
# the sys.path.
sys.path.append(parent)

import utils.function_utils as fut
import utils.plot_utils as put
import utils.math_utils as mut
import culham_equilibrium_generation as culham
import matplotlib.pyplot as plt
import matplotlib.cm as cm

if __name__ == '__main__':
    parser = ArgumentParser(description="Initialisation of the distribution function for GyselaX")
    parser.add_argument('-i','--input_file',
                        action='store',
                        nargs='?',
                        default=Path('input_examples/input_params_ref5D.yaml'),
                        type=Path,
                        help='input YAML file (default: input_params_ref5D.yaml)')
    parser.add_argument('-o','--output_file',
                        action='store',
                        nargs='?',
                        default=Path('GyselaX_restart5D_00000.h5'),
                        type=Path,
                        help='output NetCDF or HDF5 file (default: GyselaX_restart5D_00000.h5)')
    parser.add_argument('-p','--plots',
                        action='store_true',
                        help='Activate plots')
    args = parser.parse_args()

    plot_bool = args.plots

    start_time = time.time()

    # Open the input YAML file and load the file
    input_file = args.input_file
    input_filename = input_file.name

    output_file = args.output_file

    with open(input_file) as f:
        d_params = yaml.load(f, Loader=SafeLoader)

    time_saved = 0.
    nb_bkpoints_tor1 = d_params['Mesh']['ncell_bkpoints_tor1'] + 1
    nb_bkpoints_tor2 = d_params['Mesh']['ncell_bkpoints_tor2'] + 1
    if 'ncell_bkpoints_tor3' in d_params['Mesh']:
        nb_bkpoints_tor3 = d_params['Mesh']['ncell_bkpoints_tor3'] + 1
    else:
        nb_bkpoints_tor3 = 0
    nb_bkpoints_vpar = d_params['Mesh']['ncell_bkpoints_vpar'] + 1
    nb_bkpoints_mu = d_params['Mesh']['ncell_bkpoints_mu'] + 1
    
    min_tor1 = d_params['Mesh']['min_tor1']
    max_tor1 = d_params['Mesh']['max_tor1']
    min_tor2 = d_params['Mesh']['min_tor2']
    max_tor2 = d_params['Mesh']['max_tor2']
    if nb_bkpoints_tor3 > 0:
        min_tor3 = d_params['Mesh']['min_tor3']
        max_tor3 = d_params['Mesh']['max_tor3']
    max_vpar = d_params['Mesh']['max_vpar']
    max_mu = d_params['Mesh']['max_mu']

    # For Greville or periodic boundary conditions
    #   n_break_points = n_grid_points + int(periodic) - int(bc_greville) * ((spline_degree+1)//2)

    # Definition of the breakpoints
    breakpoints_tor1 = np.linspace( min_tor1, max_tor1, nb_bkpoints_tor1 )
    breakpoints_tor2 = np.linspace( min_tor2, max_tor2, nb_bkpoints_tor2, endpoint = True )
    if nb_bkpoints_tor3 > 0:
        breakpoints_tor3 = np.linspace( min_tor3, max_tor3, nb_bkpoints_tor3, endpoint = True )
    breakpoints_vpar = np.linspace( -max_vpar, max_vpar, nb_bkpoints_vpar )
    breakpoints_mu = np.linspace( 0.0, max_mu, nb_bkpoints_mu + 1)

    # The grid points are defined as Greville points
    grid_tor1 = mut.get_greville_points(breakpoints_tor1, periodic= False, spline_degree = 3)
    nb_grid_tor1 = len(grid_tor1)
    grid_tor2 = mut.get_greville_points(breakpoints_tor2, periodic= True, spline_degree = 3)
    grid_tor2 = grid_tor2 - 0.698131700797732 # ATTENTION VG
    grid_tor2[0] = 0. # ATTENTION VG
    nb_grid_tor2 = len(grid_tor2)
    if nb_bkpoints_tor3 > 0:
        grid_tor3 = mut.get_greville_points(breakpoints_tor3, periodic= True, spline_degree = 3)
        nb_grid_tor3 = len(grid_tor3)
    else:
        nb_grid_tor3 = 0
    grid_vpar = mut.get_greville_points(breakpoints_vpar, periodic= False, spline_degree = 3)
    nb_grid_vpar = len(grid_vpar)
    grid_mu = mut.get_greville_points(breakpoints_mu, periodic= False, spline_degree = 3)
    nb_grid_mu = len(grid_mu)

    # Inputs for geometry parameters
    R0    = d_params['Geometry']['aspect_ratio'] # major radius / minor radius
    kappa = d_params['Geometry']['kappa']        # Elongation
    delta = d_params['Geometry']['delta']        # Triangularity
    q0    = d_params['Geometry']['q0']           # safety factor on the magnetic axis (parabolic profile)
    qa    = d_params['Geometry']['qa']           # safety factor at the edge (parabolic profile)
    beta  = d_params['Geometry']['beta']         # Value of beta

    # species caracteristics (filled with dummy values now)
    nspecies = len(d_params['SpeciesInfo'])
    As = np.ones(nspecies)
    Zs = np.ones(nspecies)
    Ns_min = np.ones(nspecies)
    Ts_min = np.ones(nspecies)
    species_name = [];
    ispecies = np.arange(nspecies);
    for ispec in range(nspecies):
      species_name.append(d_params['SpeciesInfo'][ispec]['name'])
      As[ispec]     = d_params['SpeciesInfo'][ispec]['mass']
      Zs[ispec]     = d_params['SpeciesInfo'][ispec]['charge']
      Ns_min[ispec] = d_params['SpeciesInfo'][ispec]['N_min']
      Ts_min[ispec] = d_params['SpeciesInfo'][ispec]['T_min']

    # Construct the safety factor, density, mean parallel velocity and temperature profiles in 1D
    # assuming parabolic profiles. Should be ultimately replaced by more advanced analytical \
    # profiles or profiles coming from another file:
    q_vec     = np.zeros(nb_grid_tor1, dtype=float)
    p_vec     = np.zeros(nb_grid_tor1, dtype=float)
    Ns_vec    = np.zeros((nspecies, nb_grid_tor2, nb_grid_tor1), dtype=float)
    Upars_vec = np.zeros((nspecies, nb_grid_tor2, nb_grid_tor1), dtype=float)
    Ts_vec    = np.zeros((nspecies, nb_grid_tor2, nb_grid_tor1), dtype=float)

    for ir in range(nb_grid_tor1):
        q_vec[ir] =  fut.parabolic_prof( q0, qa, grid_tor1[ir] )
        p_loc = 0
        for ispec in range(nspecies):
            Ns_vec[ispec, :, ir] = fut.parabolic_prof( 1.0, Ns_min[ispec], grid_tor1[ir] )
            Ts_vec[ispec, :, ir] = fut.parabolic_prof( 1.0, Ts_min[ispec], grid_tor1[ir] )
            p_loc += np.average(Ns_vec[ispec, :, ir] * Ts_vec[ispec, :, ir])

        p_vec[ir] = p_loc

    profile_construction_time = time.time()
    print('time to generate profiles is : {} s'.format(profile_construction_time-start_time))

    R_matrix     = np.zeros((nb_grid_tor2, nb_grid_tor1), dtype=float)
    Z_matrix     = np.zeros((nb_grid_tor2, nb_grid_tor1), dtype=float)
    normB_matrix = np.zeros((nb_grid_tor2, nb_grid_tor1), dtype=float)
    Covariant_matrix = np.zeros((3, 3, nb_grid_tor2, nb_grid_tor1), dtype=float)
    Contravariant_matrix = np.zeros((3, 3, nb_grid_tor2, nb_grid_tor1), dtype=float)

    # From the pressure and safety factor profiles + geometry parameters, construct the metric
    if (nb_grid_tor1==1):
        R_matrix = R0*np.ones((nb_grid_tor2, nb_grid_tor1), dtype=float)
        Z_matrix = 0.0*np.ones((nb_grid_tor2, nb_grid_tor1), dtype=float)
        normB_matrix = 1.0*np.ones((nb_grid_tor2, nb_grid_tor1), dtype=float)
        Covariant_matrix[0:3,0:3,:,:] = np.identity(3, dtype=float)[:,:,None,None]
        Contravariant_matrix[0:3,0:3,:,:] = np.identity(3, dtype=float)[:,:,None,None] 
    else:
        f_vec, g_vec, Delta_vec, Delta_prime_vec, E_vec, T_vec, E_prime_vec, T_prime_vec = culham.Compute_radial_profile_metric(q_vec, p_vec, R0, kappa, delta, beta)

        dr = 1.0/nb_grid_tor1
        dtheta = 2.0 * np.pi / nb_grid_tor2

        for ir in range(nb_grid_tor1):
            rr = ir*dr 
            for itheta in range(nb_grid_tor2):
                theta = itheta*dtheta

                R_matrix[itheta, ir] = culham.R(rr, theta, R0, E_vec, T_vec, Delta_vec)
                Z_matrix[itheta, ir] = culham.Z(rr, theta, R0, E_vec, T_vec, Delta_vec)
            
                cov_r2, cov_rtheta, cov_theta2 = culham.covariant_coefficients \
                                                 (rr, theta, R0, E_vec, E_prime_vec, T_vec, T_prime_vec, Delta_vec, Delta_prime_vec)
                Covariant_matrix[0, 0, itheta, ir] = cov_r2
                Covariant_matrix[1, 1, itheta, ir] = cov_theta2
                Covariant_matrix[0, 1, itheta, ir] = cov_rtheta
                Covariant_matrix[1, 0, itheta, ir] = cov_rtheta
                Covariant_matrix[2, 2, itheta, ir] = R_matrix[itheta, ir]**2

                contra_r2, contra_rtheta, contra_theta2 = culham.contravariant_coefficients \
                                                          (rr, theta, R0, E_vec, E_prime_vec, T_vec, T_prime_vec, Delta_vec, Delta_prime_vec)
                Contravariant_matrix[0, 0, itheta, ir] = contra_r2
                Contravariant_matrix[1, 1, itheta, ir] = contra_theta2
                Contravariant_matrix[0, 1, itheta, ir] = contra_rtheta
                Contravariant_matrix[1, 0, itheta, ir] = contra_rtheta
                Contravariant_matrix[2, 2, itheta, ir] = 1 / (R_matrix[itheta, ir]**2)

                vec_B = culham.compute_magnetic_field_contra(R0, f_vec[ir], g_vec[ir], Contravariant_matrix[:, :, itheta, ir])
                norm_B = culham.compute_norm(vec_B, Covariant_matrix[:, :, itheta, ir])
                normB_matrix[itheta, ir] = norm_B

    metric_construction_time = time.time()
    print('time to generate the metric is : {} s'.format(metric_construction_time-profile_construction_time))

    # Construction of the 5D distribution function
    if nb_grid_tor3 > 0:
        F_distribution_5D = np.zeros( (nspecies, nb_grid_tor3, nb_grid_tor2,
        nb_grid_tor1, nb_grid_vpar, nb_grid_mu), dtype=float )
    else:
        F_distribution_4D = np.zeros( (nspecies, nb_grid_tor2,
        nb_grid_tor1, nb_grid_vpar, nb_grid_mu), dtype=float )

    for ispec in range(nspecies):
      As_loc = As[ispec]
      for ir in range(nb_grid_tor1):
          for itheta in range(nb_grid_tor2):
              N_loc    = Ns_vec[ispec, itheta, ir]
              Upar_loc = Upars_vec[ispec, itheta, ir]
              T_loc    = Ts_vec[ispec, itheta, ir]
              if (nb_grid_tor1==1):
                  B_loc = 1
              else:
                  B_loc = normB_matrix[itheta, ir]

              Maxwellian_loc = fut.Maxwellian_func( As_loc, N_loc, Upar_loc, T_loc, B_loc, grid_vpar, grid_mu)
              if nb_grid_tor3 > 0:
                  for iphi in range(nb_grid_tor3):
                      F_distribution_5D[ispec, iphi, itheta, ir, :, :] = Maxwellian_loc
              else:
                      F_distribution_4D[ispec, itheta, ir, :, :] = Maxwellian_loc

    distribution_construction_time = time.time()

    if (nb_grid_tor1==1):
        print('tprofile_construction time to generate the distribution function is : {} s'.format(distribution_construction_time-profile_construction_time))
    else:
        print('time to generate the distribution function is : {} s'.format(distribution_construction_time-metric_construction_time))
    

    if output_file.suffix == '.nc':
        # Create the associated xarray
        if nb_grid_tor3 > 0:
            ds_gysela = xr.Dataset(
                data_vars=dict(
                    grid_tor1=(['tor1'], grid_tor1),
                    grid_tor2=(['tor2'], grid_tor2),
                    grid_tor3=(['tor3'], grid_tor3),
                    grid_vpar=(['vpar'], grid_vpar),
                    grid_mu=(['mu'], grid_mu),
                    R_matrix=(['tor2','tor1'], R_matrix),
                    Z_matrix=(['tor2','tor1'], Z_matrix),
                    normB_matrix=(['tor2','tor1'], normB_matrix),
                    Covariant_matrix=(['metric2','metric1','tor2','tor1'], Covariant_matrix),
                    Contravariant_matrix=(['metric2','metric1','tor2','tor1'], Contravariant_matrix),
                    densityTorCS=(['species','tor2', 'tor1'], Ns_vec),
                    UparTorCS=(['species','tor2', 'tor1'], Upars_vec),
                    temperatureTorCS=(['species','tor2', 'tor1'], Ts_vec),
                    species_name=(['species'], species_name),
                    masses=(['species'], As),
                    charges=(['species'], Zs),
                    fdistribu=(['species', 'tor3', 'tor2', 'tor1', 'vpar', 'mu'], F_distribution_5D )
                ),
                coords=dict(
                    time_saved=time_saved,
                    species=ispecies,
                    tor3=grid_tor3,
                    tor2=grid_tor2,
                    tor1=grid_tor1,
                    vpar=grid_vpar,
                    mu=grid_mu,
                    metric2=[0,1,2],
                    metric1=[0,1,2]
                ),
                attrs=dict(description="Mesh, metric and initial profiles of GyselaX"),
            )
        else:
            ds_gysela = xr.Dataset(
                data_vars=dict(
                    grid_tor1=(['grid_tor1'], grid_tor1),
                    grid_tor2=(['grid_tor2'], grid_tor2),
                    grid_grev_tor1=(['grev_tor1'], grid_grev_tor1),
                    grid_grev_tor2=(['grev_tor2'], grid_grev_tor2),
                    grid_vpar=(['vpar'], grid_vpar),
                    grid_mu=(['mu'], grid_mu),
                    R_matrix=(['tor2','tor1'], R_matrix),
                    Z_matrix=(['tor2','tor1'], Z_matrix),
                    normB_matrix=(['tor2','tor1'], normB_matrix),
                    Covariant_matrix=(['metric2','metric1','tor2','tor1'], Covariant_matrix),
                    Contravariant_matrix=(['metric2','metric1','tor2','tor1'], Contravariant_matrix),
                    densityTorCS=(['species','tor2', 'tor1'], Ns_vec),
                    UparTorCS=(['species','tor2', 'tor1'], Upars_vec),
                    temperatureTorCS=(['species','tor2', 'tor1'], Ts_vec),
                    species_name=(['species'], species_name),
                    masses=(['species'], As),
                    charges=(['species'], Zs),
                    fdistribu=(['species', 'tor2', 'tor1', 'vpar', 'mu'], F_distribution_4D )
                ),
                coords=dict(
                    time_saved=time_saved,
                    species=ispecies,
                    tor2=grid_tor2,
                    tor1=grid_tor1,
                    vpar=grid_vpar,
                    mu=grid_mu,
                    metric2=[0,1,2],
                    metric1=[0,1,2]
                ),
                attrs=dict(description="Mesh, metric and initial profiles of GyselaX"),
            )


        #--> Saving in NetCDF file
        print('--> Save NetCDF file {}'.format(output_file.name))
        ds_gysela.to_netcdf( path=output_file, mode='w', engine='h5netcdf' );
        ds_gysela.close();
    elif output_file.suffix == '.h5':
        #--> Saving in HDF5 files
        print('--> Save HDF5 file {}'.format(output_file.name))

#        utf8_type = h5.string_dtype('utf-8', 30)
        with h5.File(output_file.name, 'w') as h5file:
            h5file.create_dataset('breakpoints_tor1', data=breakpoints_tor1)
            h5file.create_dataset('grid_tor1', data=grid_tor1)
            h5file.create_dataset('breakpoints_tor2', data=breakpoints_tor2)
            h5file.create_dataset('grid_tor2', data=grid_tor2)
            if nb_grid_tor3 > 0:
                h5file.create_dataset('breakpoints_tor3', data=breakpoints_tor3)
                h5file.create_dataset('grid_tor3', data=grid_tor3)
            h5file.create_dataset('breakpoints_vpar', data=breakpoints_vpar)
            h5file.create_dataset('grid_vpar', data=grid_vpar)
            h5file.create_dataset('breakpoints_mu', data=breakpoints_mu)
            h5file.create_dataset('grid_mu', data=grid_mu)
            h5file.create_dataset('species', data=ispecies)
            h5file.create_dataset('masses', data=As)
            h5file.create_dataset('charges', data=Zs)
#            h5file.create_dataset('species_name', data=species_name, dtype=utf8_type)
            h5file.create_dataset('time_saved', data=time_saved)
            h5file.create_dataset('densityTorCS', data=Ns_vec)
            h5file.create_dataset('UparTorCS', data=Upars_vec)
            h5file.create_dataset('temperatureTorCS', data=Ts_vec)
            if nb_grid_tor3 > 0:
                h5file.create_dataset('fdistribu', data=F_distribution_5D)
            else:
                h5file.create_dataset('fdistribu', data=F_distribution_4D)
            h5file.create_dataset('R_matrix', data=R_matrix)
            h5file.create_dataset('Z_matrix', data=Z_matrix)
            h5file.create_dataset('normB_matrix', data=normB_matrix)
            h5file.create_dataset('Covariant_matrix', data=Covariant_matrix)
            h5file.create_dataset('Contravariant_matrix', data=Contravariant_matrix)
        end_time = time.time()
        print('time to write datas is : {} s'.format(end_time-distribution_construction_time))
        print('The time of execution of above program is : {} s'.format(end_time-start_time))


if (plot_bool and nb_grid_tor1>1):
    # Plot of the geometry
    N_surf = 10 #Number of surfaces to be plotted
    delta_Nr = int(nb_grid_tor1 / N_surf)
    R_vec = np.zeros((nb_grid_tor2,N_surf), dtype=float)
    Z_vec = np.zeros((nb_grid_tor2,N_surf), dtype=float)
    colors = np.zeros((nb_grid_tor2,N_surf), dtype=float)
    Bnorm_vec = np.zeros((nb_grid_tor2,N_surf), dtype=float)
    for i_surf in range(N_surf):
        R_vec[:,i_surf] = R_matrix[:,(i_surf+1)*delta_Nr]
        Z_vec[:,i_surf] = Z_matrix[:,(i_surf+1)*delta_Nr]
        colors[:,i_surf] = (i_surf+1)*delta_Nr/nb_grid_tor1
        Bnorm_vec[:,i_surf] = normB_matrix[:,(i_surf+1)*delta_Nr]


    fig0 = plt.figure(num=0, figsize=(10, 10))
    ax0 = fig0.add_subplot(111)
    print("shape R_vec=",np.shape(R_vec))
    ax0.scatter(R_vec.flatten(), Z_vec.flatten(), c=cm.plasma(colors.flatten()))
    ax0.axis('scaled')
    ax0.set_xlabel("$R/a$")
    ax0.set_ylabel("$Z/a$")
    ax0.set_title('Geometry')
    plt.savefig('fig0_essai.png')

    #Plot of the profiles used
    fig1 = plt.figure(num=1, figsize=(10, 10))

    list_rad = range(nb_grid_tor1)
    radius = [x*dr for x in list_rad]

    # Safety factor
    ax11 = fig1.add_subplot(221)
    ax11.plot(radius,q_vec)
    ax11.set_xlabel("$r/a$")
    ax11.set_ylabel("$q$")

    # Densities
    ax12 = fig1.add_subplot(222)
    for ispec in range(nspecies):
        ax12.plot(radius,np.average(Ns_vec[ispec, :, :], axis=0), label=species_name[ispec])
    ax12.set_xlabel("$r/a$")
    ax12.set_ylabel("$<N_s>_\\theta$")
    ax12.legend()

    # Parallel velocity
    ax13 = fig1.add_subplot(223)
    for ispec in range(nspecies):
        ax13.plot(radius,np.average(Upars_vec[ispec, :, :], axis=0), label=species_name[ispec])
    ax13.set_xlabel("$r/a$")
    ax13.set_ylabel("$<U_{\parallel,s}>_\\theta$")
    ax13.legend()

    # Temperature
    ax14 = fig1.add_subplot(224)
    for ispec in range(nspecies):
        ax14.plot(radius,np.average(Ts_vec[ispec, :, :], axis=0), label=species_name[ispec])
    ax14.set_xlabel("$r/a$")
    ax14.set_ylabel("$<T_{s}>_\\theta$")
    ax14.legend()
    plt.savefig('fig1_essai.png')

    # Plot the norm of the magnetic field
    # Just for nice plotting, we handle manually the theta periodicity

    R_theta0 = R_matrix[0,:]
    R_matrix = np.insert(R_matrix, nb_grid_tor2-1, [R_theta0] , axis=0)
    Z_theta0 = Z_matrix[0,:]
    Z_matrix = np.insert(Z_matrix, nb_grid_tor2-1, [Z_theta0] , axis=0)
    normB_theta0 = normB_matrix[0,:]
    normB_matrix = np.insert(normB_matrix, nb_grid_tor2-1, [normB_theta0] , axis=0)

    np.reshape(R_matrix, np.size(R_matrix))
    np.reshape(Z_matrix, np.size(Z_matrix))
    np.reshape(normB_matrix, np.size(normB_matrix))

    fig2 = plt.figure(num=2, figsize=(10, 10))
    ax2 = fig2.add_subplot(111)
    c = ax2.pcolormesh(R_matrix, Z_matrix, normB_matrix)
    ax2.axis('scaled')
    ax2.set_xlabel("$R/a$")
    ax2.set_ylabel("$Z/a$")
    ax2.set_title("$\|B\|/B_0$")
    fig2.colorbar(c)

    plt.savefig('fig2_essai.png')
    plt.show()
