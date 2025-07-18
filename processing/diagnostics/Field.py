import numpy as np
import xarray as xr
import h5py
import os
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from Diagnostic import Diagnostic

class Field(Diagnostic):
    """ 
    Diagnostic Class for Field data (temperature, density, parallel velocity)
    """

    def __init__(self, data_path):
        super().__init__(data_path)
        self.case = None
        
        print("\nAvailable quantities for diagnostics:")
        for idx, q in enumerate(self.quantities):
            print(f" - [{idx}] : {q}")

        selected = None
        while selected is None:
            try:
                choice = int(input("Select the index of the quantity to use: "))
                if 0 <= choice < len(self.quantities):
                    selected = self.quantities[choice]
                else:
                    print("Invalid index, try again.")
            except ValueError:
                print("Please enter a valid integer.")
        
        self.quantity = selected
        with h5py.File(data_path, 'r') as h5f:
            shape = h5f[f'timestep00000/{self.quantity}'].shape
        self.quantity_shape = shape
        self. data_all_timesteps = None

    def set_case(self, case):
        self.case = case

    def load(self, timestep, select_dims=None, quantity=None):
        """
        Load a subset of data at a given timestep, slicing only selected dims from disk.
        select_dims: dict {dim_name: index} to load only specific slices.
        If quantity is not in self.quantities, loads data from the root of the HDF5 file as a DataArray.
        """
        select_dims = select_dims or {}
        if quantity is None:
            quantity = self.quantity

        if quantity in self.quantities:
            assert timestep in self.timesteps

            if self.extension != 'h5':
                raise NotImplementedError("Only HDF5 loading is currently supported")

            if quantity == 'fdistribu_sptor2Dv2D':
                dims = ['species', 'tor1', 'tor2', 'vpar', 'mu']
            else:
                dims = ['species', 'tor1', 'tor2']

            slicing = []
            for dim in dims:
                if dim in select_dims:
                    idx = select_dims[dim]
                    slicing.append(slice(idx, idx + 1))
                else:
                    slicing.append(slice(None))
            slicing = tuple(slicing)

            with h5py.File(self.data_path, 'r') as h5f:
                group = h5f[f'/timestep{timestep:05}']
                data_array = group[quantity][slicing]

                coords = {}
                for coord_name in dims:
                    coord_data = h5f[coord_name][()]
                    if coord_name in select_dims:
                        idx = select_dims[coord_name]
                        coords[coord_name] = coord_data[idx:idx+1]
                    else:
                        coords[coord_name] = coord_data

            data = xr.Dataset(
                data_vars={quantity: (dims, data_array)},
                coords=coords,
                attrs=dict(description=f'Mesh data for {quantity} at timestep {timestep}')
            )

            for dim in select_dims:
                data = data.squeeze(dim=dim)

            return data

        else:
            # Quantity not in self.quantities => load from root of the file (not under timestep groups)
            with h5py.File(self.data_path, 'r') as h5f:
                if quantity not in h5f:
                    raise KeyError(f"Quantity '{quantity}' not found in the root of the file.")

                data_array = h5f[quantity][()]
            return xr.DataArray(data_array, dims=None, name=quantity)

    def extract_slice_str(self, str_select='timesteps=0,species=0', figname=None):
        """
        Extracts a slice from the dataset and plots it.
        - If 'timesteps' is not specified, each timestep is loaded lazily.
        - Otherwise, only the specified timestep is loaded.
        """
        str_select = str_select.replace(' ', '')
        dict_select = {
            key: int(value)
            for key, value in (pair.split('=') for pair in str_select.split(',') if '=' in pair)
        }

        timestep_locked = 'timesteps' in dict_select
        basename = self.quantity
        str_select_OK = '_'.join(f'{k}eq{v}' for k, v in dict_select.items())
        if figname is None:
            figname = f'FIELD_{basename}_slice_{str_select_OK}.png'

        if timestep_locked:
            timestep = dict_select.pop('timesteps')
            dataset = self.load(timestep=timestep, select_dims=dict_select)
            data_var = dataset[self.quantity]
            ndim = data_var.ndim
            dims = data_var.dims

            # === CASE: Static data plot ===
            if ndim == 1:
                ax = plt.axes()
                data_var.plot(ax=ax)
                plt.savefig(figname)
                print(f'--> 1D plot saved: {figname}')

            elif ndim == 2:
                ax = plt.axes()
                data_var.plot(ax=ax)
                plt.savefig(figname)
                print(f'--> 2D plot saved: {figname}')

            else:
                print(f'[WARN] Cannot handle static data of shape {data_var.shape} with dims {dims}')

        else:
            timesteps = self.timesteps
            non_time_dims = {k: v for k, v in dict_select.items() if k != 'timesteps'}

            first_ds = self.load(timestep=timesteps[0], select_dims=non_time_dims)
            first_slice = first_ds[self.quantity]
            ndim = first_slice.ndim
            dims = first_slice.dims

            fig, ax = plt.subplots()

            if ndim == 1:
                x = first_slice.coords[dims[0]].values
                line, = ax.plot([], [], lw=2)
                y_min, y_max = float(first_slice.min()), float(first_slice.max())

                def init():
                    ax.set_xlim(x[0], x[-1])
                    ax.set_ylim(y_min, y_max)
                    return line,

                def update(frame_idx):
                    t = timesteps[frame_idx]
                    y = self.load(timestep=t, select_dims=non_time_dims)[self.quantity].data
                    line.set_data(x, y)
                    ax.set_title(f'Time step {t}')
                    return line,

                ani = animation.FuncAnimation(
                    fig, update,
                    frames=len(timesteps),
                    init_func=init,
                    blit=False
                )

            elif ndim == 2:
                im = ax.imshow(first_slice.values, origin='lower', aspect='auto')
                fig.colorbar(im, ax=ax)

                def update(frame_idx):
                    t = timesteps[frame_idx]
                    data = self.load(timestep=t, select_dims=non_time_dims)[self.quantity].data
                    im.set_array(data)
                    ax.set_title(f'Time step {t}')
                    return [im]

                ani = animation.FuncAnimation(
                    fig, update,
                    frames=len(timesteps),
                    blit=False
                )

            else:
                print(f'[WARN] Cannot handle time-dependent data of shape {first_slice.shape} with dims {dims}')
                return

            ani.save(figname.replace('.png', '.mp4'), writer='ffmpeg', extra_args=['-vcodec', 'mpeg4'])
            print(f'--> Animation saved: {figname.replace(".png", ".mp4")}')

    def plot_poloidal_CS_profiles(self, species_idx=None, timestep=0, figname='poloidal_CS_profiles.png'):
        """
        Plot poloidal cross-section profiles for the field data.
        """
        other_quantities = [q for q in self.quantities if q not in ['fdistribu_sptor2Dv2D', 'electrostatic_potential_tor2D']]

        fig, axs = plt.subplots(2, 3, figsize=(12, 8))

        safety_factor = self.load(timestep=0, quantity='safety_factor_tor1')
        pressure_tor1 = self.load(timestep=0, quantity='pressure_tor1')

        safety_factor.plot(ax=axs[0][0], marker='o', linestyle='-')
        axs[0][0].set_xlabel("$r/a$")
        axs[0][0].set_ylabel("$q$")

        pressure_tor1.plot(ax=axs[0][1], marker='o', linestyle='-', color='orange')
        axs[0][1].set_xlabel("$r/a$")
        axs[0][1].set_ylabel("averaged pressure")

        for i, quantity in enumerate(other_quantities):
            if i >= 3:
                break

            data_ds = self.load(timestep, quantity=quantity)
            data_mean = data_ds[quantity].mean(dim='tor2')  # average over tor2

            ax = axs[1][i]
            if 'species' in data_mean.dims:
                species_dim = data_mean.sizes['species']
                colors = ['blue', 'orange']
                for sp in range(min(2, species_dim)):  # max 2 species
                    data_mean.sel(species=sp).plot(
                        ax=ax,
                        label=f"species {sp}",
                        marker='o',
                        linestyle='-',
                        color=colors[sp % len(colors)]
                    )
                ax.legend()
            else:
                data_mean.plot(ax=ax, marker='o')

            ax.set_xlabel('tor1')
            ax.set_ylabel(quantity)

        plt.tight_layout()
        plt.savefig(figname)
        print(f'--> Figure saved: {figname}')

