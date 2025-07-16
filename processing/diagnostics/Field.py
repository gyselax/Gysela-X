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

    def __init__(self, data_path, metadata_path):
        super().__init__(data_path, metadata_path)
        self.case = None
        with h5py.File(data_path, 'r') as h5f:
            shape = h5f[f'timestep00000/{os.path.splitext(self.data_filename)[0]}'].shape
        self.quantity_shape = shape
        self. data_all_timesteps = None
        print('Loading Field diagnostic data...')
        self.load_data(0)

    def set_case(self, case):
        self.case = case

    def load_timestep(self, species_idx, timestep):
        """
        Load a specific timestep for a given species index.
        """
        assert species_idx in [0,1]
        assert timestep in self.timesteps

        if self.data_all_timesteps is None:
            self.load_data(species_idx)

        time_slice = self.data_all_timesteps.isel(timesteps=timestep)
        data_name = str(os.path.splitext(self.data_filename)[0])
        print(f'Data Name : {data_name}')
        data_to_plot = time_slice[data_name].isel(species=species_idx)

        return data_to_plot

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

    def extract_slice_str(self, str_select='timesteps=0,species=0', figname=None):
        """
        Extracts a slice from the dataset and plots it.
        - If 'timesteps' is not locked in str_select, animate over time.
        - If resulting data is:
            - 2D: plot 1D line
            - 3D: plot 2D colorplot
            - 4D with time: animate 2D colorplot
        """
        str_select = str_select.replace(' ', '')
        list_select_OK = []
        str_select_OK = ''
        basename = str(os.path.splitext(self.data_filename)[0])

        for i in str_select.split(','):
            if i.split('=')[0] in self.data_all_timesteps.coords:
                list_select_OK.append(i)
                str_select_OK += '_i' + i.replace('=', 'eq')

        dict_select = {key: int(value) for key, value in (pair.split('=') for pair in list_select_OK)}

        timestep_locked = 'timesteps' in dict_select

        data_var = self.data_all_timesteps[basename]
        data_select = data_var.isel(dict_select)

        remaining_dims = data_select.dims
        ndim = data_select.ndim

        if figname is None:
            figname = f'FIELD_{basename}_slice_{str_select_OK}.png'

        # === CASE 1: Time animation ===
        if not timestep_locked and 'timesteps' in remaining_dims:
            static_shape = data_select.isel(timesteps=0).ndim

            fig, ax = plt.subplots()

            # Check if data changes across time
            data_time = data_select.values
            if np.all(data_time[0] == data_time[2]) and np.all(data_time[1] == data_time[0]) and np.all(data_time[1] == data_time[2]):
                print("[INFO] Data does not change across timesteps — skipping animation.")
                # Plot the first frame only
                fig, ax = plt.subplots()
                if static_shape == 1:
                    x = data_select.coords[data_select.dims[1]]
                    ax.plot(x, data_time[0])
                else:
                    im = ax.imshow(data_time[0], origin='lower', aspect='auto')
                    fig.colorbar(im, ax=ax)
                plt.title("Static data at timestep 0")
                plt.savefig(figname)
                print(f'--> Static plot saved: {figname}')
                return

            if static_shape == 1:
                # 1D animated plot
                line, = ax.plot([], [], lw=2)
                x = data_select.coords[data_select.dims[1]]

                def init():
                    ax.set_xlim(x[0], x[-1])
                    ax.set_ylim(float(data_select.min()), float(data_select.max()))
                    return line,

                def update(frame):
                    y = data_select.isel(timesteps=frame).values
                    line.set_data(x, y)
                    ax.set_title(f'Time step {frame}')
                    ax.set_xlabel(data_select.dims[1])
                    ax.set_ylabel(data_select.dims[2])
                    return line,

            elif static_shape == 2:
                # 2D animated plot
                im = ax.imshow(data_select.isel(timesteps=0).values, origin='lower', aspect='auto')
                fig.colorbar(im, ax=ax)

                def update(frame):
                    im.set_array(data_select.isel(timesteps=frame).values)
                    ax.set_title(f'Time step {frame}')
                    ax.set_xlabel(data_select.dims[1])
                    ax.set_ylabel(data_select.dims[2])
                    return [im]
            print(f'X axis has name : {data_select.coords[data_select.dims[1]]}')
            ani = animation.FuncAnimation(fig, update, frames=data_select.sizes['timesteps'], init_func=init if static_shape == 1 else None, blit=False)
            ani.save(figname.replace('.png', '.mp4'), writer='ffmpeg')
            print(f'--> Animation saved: {figname.replace(".png", ".mp4")}')

        # === CASE 2: 2D (1D plot) ===
        elif ndim == 1:
            ax = plt.axes()
            data_select.plot(ax=ax)
            plt.savefig(figname)
            print(f'--> 1D plot saved: {figname}')

        # === CASE 3: 3D (2D color plot) ===
        elif ndim == 2:
            ax = plt.axes()
            data_select.plot(ax=ax)
            plt.savefig(figname)
            print(f'--> 2D plot saved: {figname}')

        # === CASE 4: 4D with time: animated color plot ===
        elif ndim == 3 and 'timesteps' in remaining_dims:
            fig, ax = plt.subplots()
            im = ax.imshow(data_select.isel(timesteps=0).values, origin='lower', aspect='auto')
            fig.colorbar(im, ax=ax)

            def update(frame):
                im.set_array(data_select.isel(timesteps=frame).values)
                ax.set_title(f'Time step {frame}')
                return [im]

            ani = animation.FuncAnimation(fig, update, frames=data_select.sizes['timesteps'], blit=False)
            ani.save(figname.replace('.png', '.mp4'), writer='ffmpeg')
            print(f'--> Animation saved: {figname.replace(".png", ".mp4")}')

        else:
            print(f'[WARN] Cannot handle data of shape {data_select.shape} with dims {remaining_dims}')


    def extract_slice(self, species_idx, timestep=0, figname=None):
        """
        Extract a slice of the data for a given species index and timestep.
        """
        assert species_idx in [0,1]
        assert timestep in self.timesteps

        if self.data_all_timesteps is None:
            self.load_data()

        time_slice = self.data_all_timesteps.isel(timesteps=timestep)
        basename = str(os.path.splitext(self.data_filename)[0])
        print(f'Data Name : {basename}')
        data_to_plot = time_slice[basename].isel(species=species_idx)
        
        # Specific data selection for fdistribu_sptor2Dv2D with larger dimensions
        if basename == 'fdistribu_sptor2Dv2D':
            pass

        if figname is None:
            figname = f'FIELD_{basename}_species{species_idx}_timestep{timestep}.png'
        ax = plt.axes()
        data_to_plot.plot()
        print(f'--> Figure saved: {figname}')
        plt.savefig(figname)

    def plot_poloidal_CS_profiles(self, species_idx, timestep=0, figname='poloidal_CS_profiles.png'):
        """
        Plot poloidal cross-section profiles for the field data.
        """
        if self.data_all_timesteps is None:
            self.load_data(0)
        other_data_files = [f for f in os.listdir(self.data_dir) if f.endswith('.h5') and 'tor' in f and f!= 'fdistribu_sptor2Dv2D.h5']
        print(f'Other data files found in the directory of the file {self.data_filename}: {other_data_files}')

        fig, axs = plt.subplots(2, 3, figsize = (12,8))

        
        # Safety Factor and Averaged Pressure
        with h5py.File(self.metadata_path, 'r') as h5md:
            safety_factor = xr.DataArray(h5md['safety_factor_tor1'][()])
            pressure_tor1 = xr.DataArray(h5md['pressure_tor1'][()])

        safety_factor.plot(ax=axs[0][0], marker='o', linestyle='-')
        axs[0][0].set_xlabel("$r/a$")
        axs[0][0].set_ylabel("$q$")

        pressure_tor1.plot(ax=axs[0][1], marker='o', linestyle='-', color='orange')
        axs[0][1].set_xlabel("$r/a$")
        axs[0][1].set_ylabel("averaged pressure")
        
        # Poloidal Cross-Section profiles
        for i, data_file in enumerate(other_data_files):
            with h5py.File(os.path.join(self.data_dir, data_file), 'r') as h5f:
                old_data = h5f[f'timestep{timestep:05}/{os.path.splitext(data_file)[0]}'][()]
                data = xr.DataArray(np.mean(old_data, axis=2), dims = ['species', 'tor1'])
                new_dims = tuple('species' if d is None else d for d in data.dims)
                data = data.rename(dict(zip(data.dims, new_dims)))
                data.plot(ax=axs[1][i], x='tor1', hue='species', marker='o')
                axs[1][i].set_ylabel(f"{os.path.splitext(data_file)[0]} (species {species_idx})")
        
        plt.tight_layout()
        plt.savefig(figname)
        print(f'--> Figure saved: {figname}')
