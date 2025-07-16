import h5py
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


# Construct a parabolic profile
def parabolic_prof( val_0, val_a, radius):

    return val_0 + (val_a - val_0) * radius**2

# Construct a Maxwellian distribution function
def Maxwellian_func( As_loc, N_loc, Upar_loc, T_loc, B_loc, vpar_loc, mu_loc):
    """
    Construct a Maxellian distribution function
    """

    # Compute  Energy = (0.5 * (vpar_loc - Upar_loc)**2 + mu_loc * B_loc) / T_loc in a vectorize way
    Energy = np.add.outer(0.5 * (vpar_loc - Upar_loc)**2,  mu_loc * B_loc) / T_loc

    return N_loc * (As_loc / (2.0 * np.pi * T_loc))**1.5 * np.exp( - Energy)


# Plot the cross-section of the 3 fluid moments: density, Upar and temperature
def plot_profiles( ds_gysela, figure_name ):
    """
    Plot the cross-section of the 3 fluid moments: density, Upar and temperature
    """

    # Figure : Profiles
    fig1 = plt.figure(1,figsize=(10, 10))

    ax11 = fig1.add_subplot(311)
    ax11.plot(ds_gysela.grid_tor1.data, ds_gysela.density_sptor2D.data[:, 0])
    ax11.set_ylabel("$N_e / N_e^{ref}$", fontsize = 20)

    ax12 = fig1.add_subplot(312)
    ax12.plot(ds_gysela.grid_tor1.data, ds_gysela.Upar_sptor2D.data[:,0])
    ax12.set_ylabel("$U_{\parallel, e} / v_{Te}^{ref}$", fontsize = 20)

    ax13 = fig1.add_subplot(313)
    ax13.plot(ds_gysela.grid_tor1.data, ds_gysela.temperature_sptor2D.data[:,0])
    ax13.set_ylabel("$T_e / T_e^{ref}$", fontsize = 20)

    print('--> Saving of the figure {}'.format(figure_name))
    plt.savefig(figure_name)


# Create an Xarray from the reading of an HDF5 GyselaX restart file
def create_Xarray_from_hdf5_restartfile( hdf5_restart_file ):
  """ 
  Create an Xarray from the reading of an HDF5 GyselaX restart file
  """

  if hdf5_restart_file.suffix == '.nc':
    ds_gysela = xr.open_dataset(hdf5_restart_file)
  elif hdf5_restart_file.suffix == '.h5':
    with h5py.File(hdf5_restart_file, "r") as h5f:
      if 'species_name' in h5f.keys():
        species_name = h5f['species_name'][()]
        for i in range(0,len(species_name)):
          species_name[i]=species_name[i].decode('utf-8')
      # [TODO] Treat the 5D case with tor3
      ds_gysela = xr.Dataset(
          data_vars=dict(
          electrostatic_potential_tor2D=(['tor1','tor2'], h5f['electrostatic_potential_tor2D'][()]),
          density_sptor2D=(['species','tor1','tor2'], h5f['density_sptor2D'][()]),
          Upar_sptor2D=(['species','tor1','tor2'], h5f['Upar_sptor2D'][()]),
          temperature_sptor2D=(['species','tor1','tor2'], h5f['temperature_sptor2D'][()]),
          fdistribu_sptor2Dv2D=(['species', 'tor1', 'tor2', 'vpar', 'mu'], h5f['fdistribu_sptor2Dv2D'][()] )
          ),
          coords=dict(
            tor1=h5f['tor1'][()],
            tor2=h5f['tor2'][()],
            vpar=h5f['vpar'][()],
            mu=h5f['mu'][()],
            species=h5f['species'][()],
          ),
          attrs=dict(description="Mesh and initial profiles of GyselaX"),
      )

  return ds_gysela
