import h5py
from mpi4py import MPI
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import yaml
import re
import os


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

def _load_profile_from_h5(file, timestep, varname):
    """
    Loads a 3D (species, tor1, tor2) profile from a HDF5 file.
    """
    with h5py.File(file, "r") as h5f:
        data = h5f[f"/timestep{timestep:05d}/{varname}"][()]
    return data

def _load_fdistribu_from_h5(file, timestep, varname):
    """
    Loads the 5D distribution function from a HDF5 file.
    """
    with h5py.File(file, "r") as h5f:
        data = h5f[f"/timestep{timestep:05d}/{varname}"][()]
    return data

def _load_mesh_from_h5(initstate_file):
    """
    Loads mesh and coordinate arrays from initstate.h5 and keeps the same keys as previous convention.
    """
    with h5py.File(initstate_file, "r") as h5f:
        grid_tor1 = h5f["tor1"][()] if "tor1" in h5f else h5f["grid_tor1"][()]
        grid_tor2 = h5f["tor2"][()] if "tor2" in h5f else h5f["grid_tor2"][()]
        grid_vpar = h5f["vpar"][()] if "vpar" in h5f else h5f["grid_vpar"][()]
        grid_mu = h5f["mu"][()] if "mu" in h5f else h5f["grid_mu"][()]
        species = h5f["species"][()] if "species" in h5f else None
        if species is not None and hasattr(species[0], 'decode'):
            species = np.array([s.decode('utf-8') for s in species])
    return grid_tor1, grid_tor2, grid_vpar, grid_mu, species

def create_Xarray_from_h5_restart_v2(
    density_file,
    temperature_file,
    upar_file,
    fdistribu_file,
    initstate_file,
    timestep,
):
    """
    Assemble an xarray.Dataset from the given hdf5 files, each individual file containing
    all data from all timesteps for a given variable. Keeps the same keys as the monolithic loader.
    """
    # Mesh and coordinate arrays
    grid_tor1, grid_tor2, grid_vpar, grid_mu, species = _load_mesh_from_h5(initstate_file)
    # Profiles
    density = _load_profile_from_h5(density_file, timestep, "density_sptor2D")
    temperature = _load_profile_from_h5(temperature_file, timestep, "temperature_sptor2D")
    upar = _load_profile_from_h5(upar_file, timestep, "Upar_sptor2D")
    # Distribution function
    fdistribu = _load_fdistribu_from_h5(fdistribu_file, timestep, "fdistribu_sptor2Dv2D")

    ds_gysela = xr.Dataset(
        data_vars=dict(
            density_sptor2D=(['species', 'tor1', 'tor2'], density),
            Upar_sptor2D=(['species', 'tor1', 'tor2'], upar),
            temperature_sptor2D=(['species', 'tor1', 'tor2'], temperature),
            fdistribu_sptor2Dv2D=(['species', 'tor1', 'tor2', 'vpar', 'mu'], fdistribu)
        ),
        coords=dict(
            grid_tor1=grid_tor1,
            grid_tor2=grid_tor2,
            grid_vpar=grid_vpar,
            grid_mu=grid_mu,
            species=species,
        ),
        attrs=dict(description="Smilei-style mesh and profiles (GyselaX)"),
    )
    return ds_gysela

def write_exports(
    ds_gysela,
    exports_configuration_file,
    filename='quantities.h5',
    other_ds=None
):
    """
    Write the export variables to the corresponding HDF5 or NetCDF files. The quantities
    are given by the exports_configuration_file, and are written to one quantities.h5 or quantities.nc files, containing the corresponding dataset from ds_gysela,
    under the group /timestep00000/varname.

    Exception until PDI enables dataselection (MPI parallelization) for nested datasets (in hdf5 files),
    fdistribu_sptor2Dv2D has to be written at the root of the file with name fdistribu_sptor2Dv2D_timestep00000.
    """
    extension = os.path.splitext(filename)[-1]
    assert extension in ['.h5', '.nc'], "Extension must be either .h5 or .nc"

    with open(exports_configuration_file, 'r') as file:
        exports_config = yaml.safe_load(file)

    quantities = exports_config.get('ExportQuantities', [])
    timestep_group = "timestep00000"

    for entry in quantities:
        varname = entry['name']

        # Extract data from ds_gysela or fallback to other_ds
        if varname not in ds_gysela:
            print(f"Warning: {varname} not found in ds_gysela, checking other_ds.")
            if other_ds is not None and varname in other_ds:
                data = other_ds[varname].data
                da = other_ds[varname]
            else:
                print(f"Warning: {varname} not found in other_ds, skipping.")
                continue
        else:
            data = ds_gysela[varname].data
            da = ds_gysela[varname]

        # Handle special exception for fdistribu_sptor2Dv2D
        if varname == 'fdistribu_sptor2Dv2D':
            base_varname = f"{varname}_timestep00000"
            da.name = base_varname
            if extension == 'nc':
                base_filename = f'{varname}_timestep00000.nc'
                da.to_netcdf(base_filename, mode='w')
                print(f"Wrote {varname} under the name {base_varname} to the root of {base_filename}")
            else:
                base_filename = f'{varname}_timestep00000.h5'
                with h5py.File(base_filename, 'w') as h5f:
                    if varname in h5f:
                        del h5f[varname]
                    h5f.create_dataset(varname, data=data)
                print(f"Wrote {varname} under the name {base_varname} to the root of {filename}")
        else:
            # Default behavior
            if extension == 'nc':
                da.to_netcdf(filename, mode='a', group=f"/{timestep_group}")
                print(f"Wrote {varname} to {filename} in group /{timestep_group}")
            else:
                dset_path = f"{timestep_group}/{varname}"
                with h5py.File(filename, 'a') as h5f:
                    grp = h5f.require_group(timestep_group)
                    if varname in grp:
                        del grp[varname]
                    grp.create_dataset(varname, data=data)
                print(f"Wrote {varname} to {filename} at {dset_path}")

def write_input_files(
    ds_gysela,
    exports_configuration_file,
    output_filename="quantities.h5",
    other_ds=None
):
    """
    Writes one input file for all the other data needed to run GyselaX, but skips the export variables
    defined in the exports_configuration_file.
    """
    extension = os.path.splitext(output_filename)[-1]
    # Read export configuration
    with open(exports_configuration_file, 'r') as file:
        exports_config = yaml.safe_load(file)
    quantities = exports_config.get('ExportQuantities', [])
    export_names = [entry['name'] for entry in quantities]

    ds_input = ds_gysela.drop_vars(export_names, errors='ignore')
    print('Datasets to rewrite :')
    for name in ds_input.data_vars:
        print(f' - {name}')
    # Write the input file
    if extension == '.nc':
        ds_input.to_netcdf(output_filename, mode='a')
        print(f"Wrote input data to {output_filename}")
    else:
        with h5py.File(output_filename, 'a') as h5f:
            # Write data variables
            for varname in ds_input.data_vars:
                if varname in h5f:
                    del h5f[varname]
                h5f.create_dataset(varname, data=ds_input[varname].values)
            
            # Write coordinates
            for coordname in ds_input.coords:
                if coordname in h5f:
                    continue  # skip if already exists
                coord_data = ds_input.coords[coordname].values
                h5f.create_dataset(coordname, data=coord_data)

def group_fdistribu_datasets(directory_path):
    quantities_file = os.path.join(directory_path, "quantities.h5")
    pattern = re.compile(r"fdistribu_sptor2Dv2D_timestep(\d{5})\.h5")

    matched_files = []
    for filename in os.listdir(directory_path):
        match = pattern.fullmatch(filename)
        if match:
            timestep = match.group(1)
            matched_files.append((int(timestep), filename))

    matched_files.sort()

    with h5py.File(quantities_file, "r+") as h5out:
        for timestep_int, filename in matched_files:
            timestep_str = f"timestep{timestep_int:05}"
            filepath = os.path.join(directory_path, filename)
            with h5py.File(filepath, "r") as h5in:
                dataset_name = list(h5in.keys())[0]

                if timestep_str not in h5out:
                    raise KeyError(f"Group {timestep_str} not found in {quantities_file}.")

                grp = h5out[timestep_str]

                # If the dataset already exists, delete it first
                if dataset_name in grp:
                    del grp[dataset_name]

                h5in.copy(h5in[dataset_name], grp, name=dataset_name)

    # Optional cleanup
    # for _, filename in matched_files:
    #     os.remove(os.path.join(directory_path, filename))

    # print(f"Datasets inserted into {quantities_file} successfully.")


def group_fdistribu_datasets_parallel(directory_path):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    output_file = os.path.join(directory_path, "fdistribu_sptor2Dv2D_parallel.h5")
    pattern = re.compile(r"fdistribu_sptor2Dv2D_timestep(\d{5})\.h5")

    # Gather all filenames on rank 0
    matched_files = []
    if rank == 0:
        for filename in os.listdir(directory_path):
            match = pattern.fullmatch(filename)
            if match:
                timestep = match.group(1)
                matched_files.append((int(timestep), filename))
        matched_files.sort()

    # Broadcast file list
    matched_files = comm.bcast(matched_files, root=0)

    # Parallel HDF5 output
    with h5py.File(output_file, "w", driver="mpio", comm=comm) as h5out:
        for i, (timestep_int, filename) in enumerate(matched_files):
            if i % size != rank:
                continue  # Distribute timesteps across ranks

            timestep_str = f"timestep{timestep_int:05}"
            filepath = os.path.join(directory_path, filename)

            with h5py.File(filepath, "r", driver="mpio", comm=comm) as h5in:
                dataset_name = list(h5in.keys())[0]
                data = h5in[dataset_name][...]  # Read entire dataset into memory
            print(f"[Rank {rank}] Writing timestep {timestep_str} from file {filename}")
            # Create group and dataset under output file
            grp = h5out.create_group(timestep_str)
            grp.create_dataset(dataset_name, data=data)

    comm.Barrier()

    #if rank == 0:
    #    for _, filename in matched_files:
    #        os.remove(os.path.join(directory_path, filename))
    #    print(f"Grouping of the fdistribu Datasets complete. Old files deleted. Output: {output_file}")

