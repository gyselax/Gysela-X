"""Module for visualising and processing diagnostic field data."""

import os
import re
import xarray as xr
import netCDF4 as nc


class Diagnostic:
    """
    Mother class for all diagnostics (Scalars, Fields)
    """

    def __init__(self, data_path):
        self.data_path = data_path
        self.data_dir = os.path.dirname(data_path)
        self.data_filename = os.path.basename(data_path)

        self.time_values = None
        self.n_timesteps = None
        self.keys = None
        self.sim_dim = None
        self.quantities = None
        self.quantity_timesteps = None

        self.retrieve_keys()
        self.retrieve_quantities_and_timevalues()
        self.retrieve_ntimesteps()
        self.init_sim_dim()

    def init_sim_dim(self):
        if self.keys is None:
            self.retrieve_keys()
        self.sim_dim = 3 if "tor3" in self.keys else 2

    def retrieve_keys(self):
        if self.keys is not None:
            print("Keys are already loaded")
            return

        with xr.open_dataset(self.data_path) as ds:
            self.keys = list(ds.variables.keys())

    def retrieve_quantities_and_timevalues(self):
        """
        Scans the NetCDF file for timestep groups and extracts:
        - self.time_values: list of saved time values
        - self.quantities: unique diagnostic quantity names
        - self.quantity_timesteps: mapping {quantity: [timesteps]}
        """
        timestep_pattern = re.compile(r"^timestep(\d+)$")

        time_values = []
        diagnostic_quantities = set()
        quantity_timesteps = {}

        with nc.Dataset(self.data_path, "r") as root:  # pylint: disable=no-member
            for group_name, group in root.groups.items():
                match = timestep_pattern.match(group_name)
                if not match:
                    continue
                timestep = int(match.group(1))

                if "time_saved" in group.variables:
                    time_values.append(group.variables["time_saved"][()].item())

                for var in group.variables:
                    if var == "time_saved":
                        continue
                    diagnostic_quantities.add(var)
                    if var not in quantity_timesteps:
                        quantity_timesteps[var] = []
                    quantity_timesteps[var].append(timestep)

        self.time_values = time_values
        self.quantities = sorted(diagnostic_quantities)
        self.quantity_timesteps = quantity_timesteps

    def retrieve_ntimesteps(self):
        """
        Retrieves the total number of timesteps.
        """
        self.n_timesteps = len(self.time_values)
