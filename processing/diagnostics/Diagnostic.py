import os
import h5py
import re
import numpy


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
        self.n_timesteps = None
        self.keys = None
        self.sim_dim = None
        self.quantities = None

        self.retrieve_inner_paths()
        self.retrieve_timesteps()
        self.retrieve_ntimesteps()
        self.retrieve_keys()
        self.retrieve_diagnostic_quantities()
        self.init_sim_dim()      
        
        self.print_available_species_indexes()
        print(f'Simulation has {self.sim_dim} dimensions and {self.n_timesteps} timesteps.')

    def print_available_species_indexes(self):
        with h5py.File(self.data_path, 'r') as h5f:
            species = h5f['species']
        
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
            with netCDF4.Dataset(self.data_path, 'r') as nc:
                def visit(group, path=''):
                    for key in group.groups:
                        visit(group.groups[key], f"{path}/{key}")
                    for var in group.variables:
                        self.internal_paths.append(f"{path}/{var}")
                visit(nc)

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
            with netCDF4.Dataset(self.data_path, 'r') as nc:
                ds = xr.open_dataset(self.metadata_path)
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
        print(f'Retrieved timesteps:\n{self.timesteps}')

    def retrieve_ntimesteps(self):
        self.n_timesteps = len(self.timesteps)

    def retrieve_diagnostic_quantities(self):
        """
        Retrieves list of unique quantity names stored inside timestep groups.
        For example, from 'timestep00000/temperature_sptor2D' -> 'temperature_sptor2D'.
        """
        if self.internal_paths is None:
            self.retrieve_inner_paths()

        diagnostic_quantities = set()
        timestep_pattern = re.compile(r'^timestep\d+/(.+)$')

        for path in self.internal_paths:
            match = timestep_pattern.match(path)
            if match:
                diagnostic_quantities.add(match.group(1))

        quantities_list = sorted(diagnostic_quantities)
        print(f'Retrieved diagnostic quantities:\n{quantities_list}')
        self.quantities = quantities_list
