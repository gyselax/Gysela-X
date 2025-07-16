
import numpy as np
import xarray as xr
import h5py
import os
import matplotlib.pyplot as plt

from Diagnostic import Diagnostic

class Scalar(Diagnostic):
    """ 
    Diagnostic Class for Scalar data (mean temperature, mean density, ...)
    """

    def __init__(self, data_path, metadata_path):
        super().__init__(data_path, metadata_path)
        self.case = None
        with h5py.File(data_path, 'r') as h5f:
            shape = h5f[f'timestep00000/{os.path.splitext(self.data_filename)[0]}'].shape
        self.quantity_shape = shape
        self. data_all_timesteps = None
        print('Loading Field diagnostic data...')
        self.load_data()

    def load_data(self, force_3d = False):
        data_array = []
        if self.extension == 'h5':
            with h5py.File(self.data_path, 'r') as h5f:
                for internal_path in self.internal_paths :
                    data_array.append(h5f[internal_path][()])
        
        elif self.extension == 'nc':
            with xr.open_dataset(self.data_path) as ds:
                for internal_path in self.internal_paths:
                    data_array.append(ds[internal_path].values)
        
        # [TODO] Create the dictionnaries outside of the xr.Dataset creation, and
        #  dynamically create the tor coords to be able to differenciate between 2D and 3D
        basename = os.path.splitext(self.data_filename)[0] 
        print(f'Creating xarray Dataset for {basename}')
        
        with h5py.File(self.metadata_path, 'r') as h5md:
            if basename == 'fdistribu_sptor2Dv2D':
                tmp_data_vars = { 
                            basename : (['timesteps', 'species', 'tor1', 'tor2', 'vpar', 'mu'],
                                        np.stack(data_array,axis=0) )
                            }
                tmp_coords = dict(
                            tor1=h5md['tor1'][()],
                            tor2=h5md['tor2'][()],
                            species=h5md['species'][()],
                            timesteps=self.timesteps,
                            vpar=h5md['vpar'][()],
                            mu=h5md['mu'][()]
                            )
            else:
                tmp_data_vars = { 
                            basename : (['timesteps', 'species', 'tor1', 'tor2'],
                                        np.stack(data_array,axis=0) )
                            }
                tmp_coords = dict(
                            tor1=h5md['tor1'][()],
                            tor2=h5md['tor2'][()],
                            species=h5md['species'][()],
                            timesteps=self.timesteps
                            )

            self.data_all_timesteps = xr.Dataset(
                    data_vars = tmp_data_vars,
                    coords = tmp_coords,
                    attrs=dict(description=f'Mesh data for {self.data_filename}'),
                    )

    def plot_poloidal_CS_profile(self, timestep=0, figname=None):
        """
        Plot the cross-section profile of the scalar data.
        """
        basename = os.path.splitext(self.data_filename)[0]
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        
        if self.data_all_timesteps is None:
            self.load_data()
        
        with h5py.File(self.metadata_path, 'r') as h5md:
            safety_factor = xr.DataArray(h5md['safety_factor_tor1'][()])
            pressure_tor1 = xr.DataArray(h5md['pressure_tor1'][()])

        safety_factor.plot(ax=axs[0], marker='o', linestyle='-')
        axs[0].set_xlabel("$r/a$")
        axs[0].set_ylabel("$q$")

        pressure_tor1.plot(ax=axs[1], marker='o', linestyle='-', color='orange')
        axs[1].set_xlabel("$r/a$")
        axs[1].set_ylabel("averaged pressure")

        data_to_plot = self.data_all_timesteps.isel(timesteps=timestep)[basename]
        data_to_plot = xr.DataArray(np.mean(data_to_plot, axis=2), dims = ['species', 'tor1'])
        new_dims = tuple('species' if d is None else d for d in data_to_plot.dims)
        data_to_plot = data_to_plot.rename(dict(zip(data_to_plot.dims, new_dims)))
        data_to_plot.plot(ax=axs[2], x='tor1', hue='species', marker='o')
        axs[2].set_ylabel(f'{self.data_filename} at timestep {timestep}')

        if figname is None:
            figname = f'SCALAR_{self.data_filename}_timestep{timestep}.png'
        print(f'--> Figure saved: {figname}')
        plt.savefig(figname)
