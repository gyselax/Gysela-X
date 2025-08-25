"""Module for visualising and processing diagnostic field data."""
import time
import xarray as xr
import numpy as np
import h5py
import matplotlib.pyplot as plt
from matplotlib import animation
from Diagnostic import Diagnostic

class Field(Diagnostic):
    """
    Diagnostic Class for Field data (temperature, density, parallel velocity)
    Example usage:
        field_tor2 = Field(args.data)
        field_tor2.plot_slice('species=0,timestep=0', cartesian_coords = True)
        Field.plot_poloidal_CS_profiles(field_tor2)
        Field.compare_slice("species=0,tor1=0,tor2=0,timestep1=0,timestep2=2", "path/to/file.h5")

        field_tor3 = Field("path/to/file_with_tor3.h5")
        field_tor3.export_to_vtk()
    """

    def __init__(self, data_path):
        super().__init__(data_path)
        self.case = None
        self. data_all_timesteps = None
        self.quantity = None

    def set_quantity(self):
        available_quantities = [q for q in self.quantities if q != 'time_saved']
        print("\nAvailable quantities for diagnostics:")
        for idx, q in enumerate(available_quantities):
            print(f" - [{idx}] : {q}")

        selected = None
        while selected is None:
            try:
                choice = int(input("Select the index of the quantity to use: "))
                if 0 <= choice < len(available_quantities):
                    selected = available_quantities[choice]
                else:
                    print("Invalid index, try again.")
            except ValueError:
                print("Please enter a valid integer.")

        self.quantity = selected

    def set_case(self, case):
        self.case = case

    def _build_slicing(self, dims, select_dims):
        return tuple(
            slice(select_dims[dim], select_dims[dim] + 1) if dim in select_dims else slice(None)
            for dim in dims
        )

    def _infer_dims_and_coords(self, h5f, data_shape):
        candidates = ['species', 'tor1', 'tor2', 'vpar', 'mu']
        if self.sim_dim == 3:
            candidates.append('tor3')

        dims = []
        coords = {}

        candidate_coords = {}
        for dim in candidates:
            if dim in h5f:
                coord = h5f[dim]
                if coord.shape and len(coord.shape) == 1:
                    candidate_coords[dim] = coord[()]

        for dim_index, dim_len in enumerate(data_shape):
            matched_dim = None
            for candidate_dim, coord_array in candidate_coords.items():
                if len(coord_array) == dim_len:
                    matched_dim = candidate_dim
                    break

            if matched_dim is not None:
                dims.append(matched_dim)
                coords[matched_dim] = candidate_coords[matched_dim]
                candidate_coords.pop(matched_dim)
            else:
                dims.append(f'dim_{dim_index}')

        return dims, coords

    def load(self, timestep=None, select_dims=None, quantity=None):
        select_dims = select_dims or {}

        if quantity is None:
            if self.quantity is None:
                self.set_quantity()
            quantity = self.quantity

        with h5py.File(self.data_path, 'r') as h5f:
            if quantity in self.quantities:
                # Quantity is stored under timesteps
                if timestep is not None:
                    if self.extension != 'h5':
                        raise NotImplementedError("Only HDF5 loading is currently supported")
                    assert timestep in self.quantity_timesteps[quantity]

                    group = h5f[f'/timestep{timestep:05}']
                    data_array = group[quantity]
                    full_shape = data_array.shape
                    dims, coords = self._infer_dims_and_coords(h5f, full_shape)

                    slicing = self._build_slicing(dims, select_dims)
                    data_array = data_array[slicing]

                    for dim in select_dims:
                        idx = select_dims[dim]
                        coords[dim] = coords[dim][idx:idx+1]

                    data = xr.Dataset(
                        data_vars={quantity: (dims, data_array)},
                        coords=coords,
                        attrs={"description": f'Mesh data for {quantity} at timestep {timestep}'}
                    )
                    return data.squeeze()

                else:
                    # Load quantity from all available timesteps
                    timestep_list = self.quantity_timesteps[quantity]
                    all_data = []
                    time_coords = []

                    for ts in timestep_list:
                        group = h5f[f'/timestep{ts:05}']
                        data_array = group[quantity]
                        full_shape = data_array.shape
                        dims, coords = self._infer_dims_and_coords(h5f, full_shape)

                        slicing = self._build_slicing(dims, select_dims)
                        sliced = data_array[slicing]

                        all_data.append(sliced)
                        time_coords.append(ts)

                    stacked = np.stack(all_data, axis=0)
                    time_dim = 'time'
                    coords[time_dim] = time_coords
                    dims = [time_dim] + dims  # prepend time to dims

                    return xr.DataArray(stacked, dims=dims, coords=coords, name=quantity)

            else:
                # Quantity is constant, stored at the root
                if quantity not in h5f:
                    raise KeyError(f"Quantity '{quantity}' not found in the root of the file.")

                data_array = h5f[quantity][()]
                data_shape = data_array.shape
                dims, coords = self._infer_dims_and_coords(h5f, data_shape)

                return xr.DataArray(data_array, dims=dims, coords=coords, name=quantity)

    def plot_slice(self, str_select='timestep=0,species=0', figname=None, ax=None, cartesian_coords=False, quantity=None, cmap='RdBu'):
        """
        Extracts a slice from the dataset and plots it.
        - If 'timesteps' is not specified, each timestep is loaded.
        - Otherwise, only the specified timestep is loaded.
        - If `ax` is given, plotting is done on that axis.
        """
        if quantity is None:
            if self.quantity is None:
                self.set_quantity()
            quantity = self.quantity

        str_select = str_select.replace(' ', '')
        dict_select = {
            key: int(value)
            for key, value in (pair.split('=') for pair in str_select.split(',') if '=' in pair)
            }

        timestep_locked = 'timestep' in dict_select
        str_select_OK = '_'.join(f'{k}eq{v}' for k, v in dict_select.items())
        if figname is None:
            figname = f'FIELD_{quantity}_slice_{str_select_OK}.png'
            figname = figname.replace('species','sp')
            figname = figname.replace('fdistribu','f')

        if timestep_locked:
            timestep = dict_select.pop('timestep')
            if timestep not in self.quantity_timesteps[quantity]:
                raise KeyError(f"Chosen quantity is not available at timestep {timestep}, choose in {self.quantity_timesteps[quantity]}")

            dataset = self.load(timestep=timestep, select_dims=dict_select, quantity=quantity)
            data_var = dataset[quantity]
            ndim = data_var.ndim
            dims = data_var.dims

            if cartesian_coords:
                if ('tor1' not in dict_select.keys()) and ('tor2' not in dict_select.keys()):
                    try :
                        R = self.load(quantity='R_coord').rename({'dim_0': 'tor1', 'dim_1': 'tor2'})
                        Z = self.load(quantity='Z_coord').rename({'dim_0': 'tor1', 'dim_1': 'tor2'})
                    except ValueError:
                        R = self.load(quantity="R_coord")
                        Z = self.load(quantity="Z_coord")
                    data_var = data_var.assign_coords(
                        R=(('tor1', 'tor2'), R.values),
                        Z=(('tor1', 'tor2'), Z.values)
                    )

                else:
                    raise KeyError("Don't include 'tor1' or 'tor2' in dict_select when using cartesian_coords")

            if ax is None:
                ax = plt.axes()

            if ndim == 1:
                data_var.plot(ax=ax)
                ax.set_title(f'{quantity} at timestep {timestep} with {str_select_OK}')
                if figname:
                    plt.savefig(figname)
                    print(f'--> 1D plot saved: {figname}')

            elif ndim == 2:
                if cartesian_coords:
                    data_var.plot.pcolormesh(ax=ax, x='R', y='Z', add_colorbar=True, cbar_kwargs={'label':f"{quantity}",'cmap':cmap})
                else:
                    data_var.plot(ax=ax, cmap=cmap)
                ax.set_title(f'{quantity} at timestep {timestep} with {str_select_OK}')
                if figname:
                    plt.savefig(figname)
                    print(f'--> 2D plot saved: {figname}')

            else:
                print(f'[WARN] Cannot handle static data of shape {data_var.shape}')

        else:
            # Time dimension is handled differently in order to iteratively load the
            # data associated to each timestep
            timesteps = self.quantity_timesteps[quantity]
            non_time_dims = {k: v for k, v in dict_select.items() if k != 'timestep'}

            first_ds = self.load(timestep=timesteps[0], select_dims=non_time_dims, quantity=quantity)
            first_slice = first_ds[quantity]
            ndim = first_slice.ndim + 1 # + 1 for time dimension
            dims = first_slice.dims
            tmp_dims = ["time"]
            tmp_dims += list(dims)

            if ax is None:
                fig, ax = plt.subplots()
            else:
                fig = ax.figure

            if ndim == 1:
                # Scalar per timestep: value vs time
                values = [float(self.load(timestep=t, select_dims=non_time_dims, quantity=quantity)[quantity].values) for t in timesteps]
                ax.plot(values, self.time_values, marker='o')
                ax.set_xlabel(quantity)
                ax.set_ylabel('Time (s)')
                ax.set_title(f'Evolution of {quantity} over time')

                if figname:
                    plt.savefig(figname)
                    print(f'--> Time plot saved: {figname}')
                return

            elif ndim == 2:
                x = first_slice.coords[dims[0]].values
                line, = ax.plot([], [], lw=2)
                y_min, y_max = float(first_slice.min()), float(first_slice.max())

                def init():
                    ax.set_xlim(x[0], x[-1])
                    ax.set_ylim(y_min, y_max)
                    return line, # pylint: disable=trailing-comma-tuple

                def update(frame_idx):
                    time = timesteps[frame_idx]
                    sec = self.time_values[frame_idx]
                    y = self.load(timestep=time, select_dims=non_time_dims, quantity=quantity)[quantity].data
                    line.set_data(x, y)
                    ax.set_xlabel(first_slice.coords[dims[0]].name)
                    ax.set_ylabel(quantity)
                    ax.set_title(f'{quantity} at time step {time:05} : {sec:.3f} seconds')
                    return line, # pylint: disable=trailing-comma-tuple

                ani = animation.FuncAnimation(
                    fig, update,
                    frames=len(timesteps),
                    init_func=init,
                    blit=False
                )

            elif ndim == 3:
                if cartesian_coords:
                    if ('tor1' not in non_time_dims.keys()) and ('tor2' not in non_time_dims.keys()):
                        try:
                            R = self.load(quantity='R_coord').rename({'dim_0': 'tor1', 'dim_1': 'tor2'})
                            Z = self.load(quantity='Z_coord').rename({'dim_0': 'tor1', 'dim_1': 'tor2'})
                        except ValueError:
                            R = self.load(quantity="R_coord")
                            Z = self.load(quantity="Z_coord")
                    else:
                        raise KeyError("Don't include 'tor1' or 'tor2' in dict_select when using cartesian_coords")

                    first_slice = first_slice.assign_coords(
                        R=(('tor1', 'tor2'), R.values),
                        Z=(('tor1', 'tor2'), Z.values)
                    )
                    pcm = first_slice.plot.pcolormesh(
                        ax=ax, x='R', y='Z', add_colorbar=True,
                        cbar_kwargs={'label': f"{quantity}"}
                    )

                    def update(frame_idx):
                        time = timesteps[frame_idx]
                        sec = self.time_values[frame_idx]
                        data = self.load(timestep=time, select_dims=non_time_dims, quantity=quantity)[quantity]
                        data = data.assign_coords(
                            R=(('tor1', 'tor2'), R.values),
                            Z=(('tor1', 'tor2'), Z.values)
                        )
                        pcm.set_array(data.values.ravel())
                        ax.set_title(f'{quantity} at time step {time:05} : {sec:.3f} seconds')
                        return [pcm]

                    ani = animation.FuncAnimation(
                        fig, update,
                        frames=len(timesteps),
                        blit=False
                    )

                else:
                    x_vals = first_slice.coords[dims[1]].values
                    y_vals = first_slice.coords[dims[0]].values
                    extent = [x_vals[0], x_vals[-1], y_vals[0], y_vals[-1]]
                    im = ax.imshow(first_slice.values, origin='lower', aspect='auto', extent=extent)
                    fig.colorbar(im, ax=ax, label=quantity)

                    def update(frame_idx):
                        time = timesteps[frame_idx]
                        sec = self.time_values[frame_idx]
                        data = self.load(timestep=time, select_dims=non_time_dims, quantity=quantity)[quantity].data
                        im.set_array(data)
                        ax.set_xlabel(first_slice.coords[dims[0]].name)
                        ax.set_ylabel(first_slice.coords[dims[1]].name)
                        ax.set_title(f'time step {time:05} : {sec:.3f} seconds')
                        return [im]

                    ani = animation.FuncAnimation(
                        fig, update,
                        frames=len(timesteps),
                        blit=False
                    )

            else:
                print(f"[WARN] Can't handle shape {first_slice.shape} with dims {dims}")
                print("Maximum number of time-dependent dimensions is 2")
                return

            if figname:
                ani.save(figname.replace('.png', '.mp4'), writer='ffmpeg', extra_args=['-vcodec', 'mpeg4'])
                print(f'--> Animation saved: {figname.replace(".png", ".mp4")}')

        self.quantity = None

    def export_dataset(self, str_select=None, filename=None, quantity=None):
        """
        Allows to export part of the dataset (or the whole) to a file (HDF5 or netCDF4).
        """
        if quantity is None:
            if self.quantity is None:
                self.set_quantity()
            quantity = self.quantity

        str_select = str_select.replace(' ', '')
        dict_select = {
            key: int(value)
            for key, value in (pair.split('=') for pair in str_select.split(',') if '=' in pair)
        }
        str_select_OK = '_'.join(f'{k}eq{v}' for k, v in dict_select.items())
        timestep_locked = 'timestep' in dict_select
        if filename is None:
            filename = f'exported_dataset_{self.quantity}_{str_select_OK}.h5'
            print(f'Exporting dataset to {filename}')
        if timestep_locked:
            timestep = dict_select.pop('timestep')
            if timestep not in self.quantity_timesteps[quantity]:
                raise KeyError(f"Chosen quantity is not available at timestep {timestep}, choose in {self.quantity_timesteps[quantity]}")
            dataset = self.load(timestep=timestep, select_dims=dict_select, quantity=quantity)
            dataset.to_netcdf(filename, mode='w')
        else:
            timesteps = self.quantity_timesteps[quantity]
            datasets = []
            for i, timestep in enumerate(timesteps):
                ds = self.load(timestep=timestep, select_dims=dict_select)
                time = self.time_values[i]
                ds = ds.expand_dims(dim={'time': [time]})
                datasets.append(ds)
            dataset = xr.concat(datasets, dim='time')
            dataset.to_netcdf(filename, mode='w')
        print(f'Dataset exported to {filename}')

    def map_to_cartesian(self):
        if self.sim_dim != 3:
            raise ValueError(f"Expected 3D data, but got {self.sim_dim}D data")
        r_coord = self.load(quantity = 'R_coord')
        z_coord = self.load(quantity = 'Z_coord')
        tor1 = self.load(quantity="tor1")
        tor2 = self.load(quantity="tor2")
        tor3 = self.load(quantity="tor3")

        phi_values = np.broadcast_to(tor3.values.reshape((1,1,-1)), r_coord.shape)
        phi = xr.DataArray(
            phi_values,
            dims=('tor1', 'tor2', 'tor3'),
            coords={'tor1' : tor1.values, 'tor2' : tor2.values, 'tor3' : tor3.values}
        )

        phi = phi.broadcast_like(r_coord)
        x = r_coord * np.cos(phi)
        y = r_coord * np.sin(phi)

        return x, y, z_coord

    def export_to_vtk(self, filename = None, quantity = None, timestep = 0):
        import vtk
        from vtk.util import numpy_support
        if quantity is not None:
            if quantity in self.quantities:
                self.quantity = quantity
        else:
            self.set_quantity()

        assert timestep in self.quantity_timesteps[self.quantity]

        if filename is None:
            filename = f"{self.quantity}.vts"

        x, y, z = self.map_to_cartesian()

        str_select = 'species=0,vpar=0,mu=0'
        dict_select = {
            key: int(value)
            for key, value in (pair.split('=') for pair in str_select.split(',') if '=' in pair)
        }

        ds = self.load(timestep=timestep, select_dims=dict_select, quantity=self.quantity)[self.quantity]

        data = ds.values.astype(np.float32)
        x = x.values.astype(np.float32)
        y = y.values.astype(np.float32)
        z = z.values.astype(np.float32)

        nx, ny, nz = data.shape

        data_vtk = np.ascontiguousarray(data.transpose(2,1,0)).ravel(order='F')
        x_vtk = np.ascontiguousarray(x.transpose(2,1,0)).ravel(order='F')
        y_vtk = np.ascontiguousarray(y.transpose(2,1,0)).ravel(order='F')
        z_vtk = np.ascontiguousarray(z.transpose(2,1,0)).ravel(order='F')

        structured_grid = vtk.vtkStructuredGrid()
        structured_grid.SetDimensions(nz, ny, nx)

        points  = vtk.vtkPoints()
        for i in range(nx*ny*nz):
            points.InsertNextPoint(x_vtk[i], y_vtk[i], z_vtk[i])
        structured_grid.SetPoints(points)

        vtk_data = numpy_support.numpy_to_vtk(data_vtk, deep=True, array_type=vtk.VTK_FLOAT)
        vtk_data.SetName(ds.name if ds.name else f"self.quantity")
        structured_grid.GetPointData().SetScalars(vtk_data)

        writer = vtk.vtkXMLStructuredGridWriter()
        writer.SetFileName(filename)
        writer.SetInputData(structured_grid)
        writer.Write()
        print(f"--> Exported to VTK : {filename}")

    @staticmethod
    def plot_poloidalCS(field_diag, species_idx=None, timestep=0, figname='poloidal_CS_profiles.png'):
        """
        Plot poloidal cross-section profiles for the field data.
        """
        other_quantities = [
            q for q in field_diag.quantities if q not in ['fdistribu_sptor2Dv2D', 'electrostatic_potential_tor2D']
        ]

        _, axs = plt.subplots(2, 3, figsize=(12, 8))

        # Static plots
        safety_factor = field_diag.load(quantity='safety_factor_tor1')
        pressure_tor1 = field_diag.load(quantity='pressure_tor1')

        safety_factor.plot(ax=axs[0][0], marker='o', linestyle='-')
        axs[0][0].set_xlabel("$r/a$")
        axs[0][0].set_ylabel("$q$")

        pressure_tor1.plot(ax=axs[0][1], marker='o', linestyle='-', color='orange')
        axs[0][1].set_xlabel("$r/a$")
        axs[0][1].set_ylabel("averaged pressure")

        for i, quantity in enumerate(other_quantities[:3]):
            data_ds = field_diag.load(timestep, quantity=quantity)
            ax = axs[1][i]
            data_mean = data_ds[quantity].mean(dim='tor2')
            if 'species' in data_mean.dims:
                species_dim = data_mean.sizes['species']
                colors = ['blue', 'orange']
                for sp in range(min(2, species_dim)):
                    data_mean.sel(species=sp).plot(
                        ax=ax,
                        label=f'species {sp}',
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

    @staticmethod
    def compare_slice(str_select, file1, file2=None, quantity=None, figname=None, cmap='RdBu'):
        field_diag1 = Field(file1)
        if file2 is None:
            file2 = file1
            field_diag2 = field_diag1
        else:
            field_diag2 = Field(file2)

        if quantity is not None:
            assert (quantity in field_diag1.quantities) and (quantity in field_diag2.quantities)
        else:
            available_quantities = [q for q in field_diag1.quantities if q != 'time_saved']
            if file2 is not None:
                available_quantities = [q for q in available_quantities if q in field_diag2.quantities]
            print("\nAvailable quantities for diagnostics:")
            for idx, q in enumerate(available_quantities):
                print(f" - [{idx}] : {q}")

            while quantity is None:
                try:
                    choice = int(input("Select the index of the quantity to use: "))
                    if 0 <= choice < len(available_quantities):
                        quantity = available_quantities[choice]
                    else:
                        print("Invalid index, try again.")
                except ValueError:
                    print("Please enter a valid integer.")

        str_select = str_select.replace(' ', '')
        dict_select = {
            key: int(value)
            for key, value in (pair.split('=') for pair in str_select.split(',') if '=' in pair)
        }

        str_select_OK = '_'.join(f'{k}eq{v}' for k, v in dict_select.items())

        timestep_1 = dict_select.pop('timestep1', None)
        timestep_2 = dict_select.pop('timestep2', None)
        timestep = dict_select.pop('timestep', None)

        if timestep is not None:
            assert timestep in field_diag1.quantity_timesteps[quantity] and timestep in field_diag2.quantity_timesteps[quantity]
            timestep_1 = timestep_2 = timestep

        if timestep_1 is None:
            print(f"Available timesteps for {quantity} : {field_diag1.quantity_timesteps[quantity]}")
            while timestep_1 is None:
                try:
                    choice = int(input(f"Select the first timestep ({file1}): "))
                    if choice in field_diag1.quantity_timesteps[quantity]:
                        timestep_1 = choice
                    else:
                        print("Invalid timestep for file1.")
                except ValueError:
                    print("Please enter a valid integer.")

        if timestep_2 is None:
            print(f"Available timesteps for {quantity} : {field_diag2.quantity_timesteps[quantity]}")
            while timestep_2 is None:
                try:
                    choice = int(input(f"Select the second timestep ({file2}): "))
                    if choice in field_diag2.quantity_timesteps[quantity]:
                        timestep_2 = choice
                    else:
                        print("Invalid timestep for file2.")
                except ValueError:
                    print("Please enter a valid integer.")

        ds1 = field_diag1.load(timestep=timestep_1, select_dims=dict_select, quantity=quantity)[quantity]
        ds2 = field_diag2.load(timestep=timestep_2, select_dims=dict_select, quantity=quantity)[quantity]
        diff_select = ds1 - ds2

        fig = plt.figure(figsize=(24, 6))
        ax1 = fig.add_subplot(1, 3, 1)
        ds1.plot(ax=ax1, cmap=cmap)
        ax1.set_title(f'{file1}, timestep {timestep_1}')
        ax2 = fig.add_subplot(1, 3, 2)
        ds2.plot(ax=ax2, cmap=cmap)
        ax2.set_title(f'{file2}, timestep {timestep_2}')
        ax3 = fig.add_subplot(1, 3, 3)
        diff_select.plot(ax=ax3, cmap=cmap)
        ax3.set_title('Difference')

        if figname is None:
            figname = f'compare_slice_{quantity}_{str_select_OK}_t{timestep_1}_vs_t{timestep_2}.png'

        plt.savefig(figname)
        print('--> Figure saved in: {}'.format(figname))
