"""Module for visualising and processing diagnostic field data."""
import os
import re
import xarray as xr
import netCDF4 as nc
import h5py


class Diagnostic:
    """
    Mother class for all diagnostics (Scalars, Fields)
    """
    def __init__(self, data_path):
        self.data_path = data_path
        self.data_dir = os.path.dirname(data_path)
        self.data_filename = os.path.basename(data_path)
        self.extension = os.path.splitext(self.data_filename)[-1].lower().replace('.', '')
        self.internal_paths = None
        self.timesteps = None
        self.time_values = None
        self.n_timesteps = None
        self.keys = None
        self.sim_dim = None
        self.quantities = None
        self.quantity_timesteps = None

        self.retrieve_inner_paths()
        self.retrieve_timesteps()
        self.retrieve_ntimesteps()
        self.retrieve_time_values()
        self.retrieve_keys()
        self.retrieve_diagnostic_quantities()
        self.init_sim_dim()

        print(f'Simulation has {self.sim_dim} dimensions and {self.n_timesteps} timesteps.')

    def init_sim_dim(self):
        if self.keys is None:
            self.retrieve_keys()
        self.sim_dim = 3 if 'tor3' in self.keys else 2

    def retrieve_inner_paths(self):
        if self.internal_paths is not None:
            print("Internal Paths are already loaded")
            return

        self.internal_paths = []

        if self.extension == 'h5':
            with h5py.File(self.data_path, 'r') as h5f:
                def visit(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        self.internal_paths.append(name)
                h5f.visititems(visit)

        elif self.extension == 'nc':
            with nc.Dataset(self.data_path, 'r') as ncf: # pylint: disable=no-member
                def visit(group, path=''):
                    for key in group.groups:
                        visit(group.groups[key], f"{path}/{key}")
                    for var in group.variables:
                        self.internal_paths.append(f"{path}/{var}")
                visit(ncf)

        else:
            raise ValueError(f"Unsupported file extension: {self.extension}")

    def retrieve_keys(self):
        if self.keys is not None:
            print("Keys are already loaded")
            return

        self.keys = set()
        if self.extension == 'h5':
            with h5py.File(self.data_path, 'r') as h5md:
                self.keys = list(h5md.keys())
        if self.extension == 'nc':
            ds = xr.open_dataset(self.data_path)
            self.keys = list(ds.variables.keys())
            ds.close()

    def retrieve_timesteps(self):
        if self.internal_paths is None:
            self.retrieve_inner_paths()

        timesteps = set()
        for path in self.internal_paths:
            match = re.search(r'timestep(\d+)', path)
            if match:
                timesteps.add(int(match.group(1)))

        self.timesteps = sorted(timesteps)

    def retrieve_time_values(self):
        if self.extension == 'h5':
            with h5py.File(self.data_path, 'r') as h5f:
                self.time_values = [h5f[f'timestep{t:05}/time_saved'][()] for t in self.timesteps]
        elif self.extension == 'nc':
            with xr.open_dataset(self.data_path) as ds:
                self.time_values = ds['time_saved'].values.tolist()

    def retrieve_ntimesteps(self):
        self.n_timesteps = len(self.timesteps)

    def retrieve_diagnostic_quantities(self):
        """
        Retrieves list of unique quantity names stored inside timestep groups,
        and maps each quantity to the list of timesteps it appears in.
        """
        if self.internal_paths is None:
            self.retrieve_inner_paths()

        diagnostic_quantities = set()
        timestep_pattern = re.compile(r'^timestep(\d+)/(.*)$')
        quantity_timesteps = {}

        for path in self.internal_paths:
            match = timestep_pattern.match(path)
            if match:
                timestep = int(match.group(1))
                quantity = match.group(2)

                diagnostic_quantities.add(quantity)

                if quantity not in quantity_timesteps:
                    quantity_timesteps[quantity] = []
                quantity_timesteps[quantity].append(timestep)

        quantities_list = sorted(diagnostic_quantities)
        self.quantities = quantities_list
        self.quantity_timesteps = quantity_timesteps
        print(f"Dictionnary associating timesteps to quantities:\n{quantity_timesteps}")
