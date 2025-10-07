import os
import re
from typing import Dict, List, Optional, Any

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import warnings
from netCDF4 import Dataset
from matplotlib import animation


class Field(xr.Dataset):
    """
    Field diagnostics: inherits from xarray.Dataset.
    Usage examples can be found in test.py and Phi.py.
    """

    TIMESTEP_GROUP_RE = re.compile(r"^timestep(\d+)$")
    __slots__ = (
        "data_path",
        "data_dir",
        "data_filename",
        "time_values",
        "n_timesteps",
        "keys",
        "spatial_dim",
        "quantities",
        "quantity_timesteps",
    )
    xr.set_options(
        display_style="text",
        display_expand_data_vars=True,
        display_expand_coords=True,
        display_expand_attrs=True,
        display_expand_data=True,
        display_max_rows=500,
        display_width=200,
    )
    xr.core.formatting.DISPLAY_MAX_VARS = None

    def __init__(self, data_path: str):
        self.data_path = data_path
        self.data_dir = os.path.dirname(data_path)
        self.data_filename = os.path.basename(data_path)

        self.time_values: List[float] = []
        self.n_timesteps: Optional[int] = None
        self.keys: Optional[List[str]] = None
        self.spatial_dim: Optional[int] = None
        self.quantities: List[str] = []
        self.quantity_timesteps: Dict[str, List[int]] = {}

        self._retrieve_keys()
        self._retrieve_quantities_and_timevalues()
        self._init_spatial_dim()

        root = xr.open_dataset(data_path, group="/")
        super().__init__(root)

    # ---------- Overrides ----------

    def __getattr__(self, name: str):
        """
        Handle attribute access for diagnostic quantities.
        If the requested name matches a known quantity, load it as a DataArray.
        Otherwise, fall back to the parent class behaviour.
        """
        try:
            quantities = object.__getattribute__(self, "quantities")
        except AttributeError:
            quantities = []

        if name in quantities or name == "time_saved":
            return self.load(name)

        return super().__getattr__(name)

    def __getitem__(self, key):
        """
        Handle indexing like obj[key].
        If the key is a known quantity, load it as a DataArray.
        Otherwise, fall back to the parent class behaviour.
        """
        try:
            quantities = object.__getattribute__(self, "quantities")
        except AttributeError:
            quantities = []

        if isinstance(key, str) and ((key in quantities) or (key == "time_saved")):
            return self.load(key)

        return super().__getitem__(key)

    # ---------- init helpers (used on init) ----------

    def _retrieve_keys(self) -> None:
        """
        Retrieve root-level variable names (keys) using xarray.
        """
        if self.keys is not None and len(self.keys) > 0:
            return
        with xr.open_dataset(self.data_path) as ds:
            self.keys = list(ds.variables.keys())

    def _retrieve_quantities_and_timevalues(self) -> None:
        """
        Retrieve diagnostic quantities and their available timesteps
        using netCDF4. Excludes coordinate variables cleanly.
        """
        self.time_values = []
        diagnostic_quantities = set()
        self.quantity_timesteps = {}

        with Dataset(self.data_path, "r") as root:
            for gname in root.groups:
                m = self.TIMESTEP_GROUP_RE.match(gname)
                if not m:
                    continue

                ts = int(m.group(1))
                grp = root.groups[gname]

                if "time_saved" in grp.variables:
                    self.time_values.append(float(grp.variables["time_saved"][...]))

                for var_name, var in grp.variables.items():
                    if var_name == "time_saved":
                        continue
                    if var_name in grp.dimensions:
                        continue
                    diagnostic_quantities.add(var_name)
                    self.quantity_timesteps.setdefault(var_name, []).append(ts)

        self.quantities = sorted(diagnostic_quantities)
        self.n_timesteps = len(self.time_values)

    def _init_spatial_dim(self) -> None:
        """
        Set simulation's spatial dimension (2 or 3).
        """
        keys_and_quantities = (self.keys or []) + self.quantities
        self.spatial_dim = 3 if any("tor3" in k for k in keys_and_quantities) else 2

    # ---------- Class Methods ----------

    def _keys(self):
        """
        Print a summary of available time-independent and time-dependent variables,
        including their dimensions, shapes, and timesteps.
        """
        print("\nTime independent keys available:")
        with xr.open_dataset(self.data_path, group="/") as root:
            for key, da in root.variables.items():
                if key.startswith("timestep"):
                    continue
                dims_str = "{SCALAR}" if len(da.dims) == 0 else ("{" + ", ".join(da.dims) + "}")
                print(f"/{key:<35} Variable {dims_str} Shape {da.shape}")

        print("\nTime dependent quantities available:")
        if self.quantity_timesteps is None:
            self._retrieve_quantities_and_timevalues()

        try:
            with xr.open_dataset(self.data_path, group="timestep00000") as ref_ts:
                for q, da in ref_ts.variables.items():
                    if q == "time_saved":
                        continue
                    dims_str = "{SCALAR}" if len(da.dims) == 0 else ("{time, " + ", ".join(da.dims) + "}")
                    ts_idx = sorted(self.quantity_timesteps.get(q, []))
                    timesteps = np.array(self.time_values)[ts_idx].tolist()
                    shape = (len(timesteps),) + da.shape
                    print(f"/{q:<35} Variable {dims_str} Shape {shape} Timesteps {timesteps}")
        except OSError:
            print("None")

    def load(
        self, quantity: str, timestep: Optional[int] = None, select_dims: Optional[Dict[str, float]] = None
    ) -> xr.DataArray:
        """
        Load a diagnostic quantity from the dataset.
        Supports loading at a specific timestep or across all timesteps,
        with optional dimension selection.

        Dimension selection behaviour:
        - If the value in `select_dims` is an int → use `.isel` (index-based selection).
        - If the value is a float → use `.sel(..., method="nearest")` (coordinate-based selection).
        """
        select_dims = select_dims or {}

        if quantity == "time_saved":
            times = np.array(self.time_values)
            return xr.DataArray(data=times, dims=["time"], coords={"time": times}, name="time_saved")

        if quantity in self.quantities:
            ts_list = self.quantity_timesteps[quantity]

            def _open_group_ts(ts: int) -> xr.Dataset:
                group_name = f"timestep{ts:05}"
                return xr.open_dataset(self.data_path, group=group_name, chunks={})

            def _apply_selection(da: xr.DataArray) -> xr.DataArray:
                """Apply selection with int→isel, float→sel (nearest)."""
                isel_dict = {d: v for d, v in select_dims.items() if isinstance(v, int) and d in da.dims}
                sel_dict = {d: v for d, v in select_dims.items() if isinstance(v, float) and d in da.dims}

                if isel_dict:
                    da = da.isel(isel_dict)
                if sel_dict:
                    da = da.sel(sel_dict, method="nearest")
                return da

            if timestep is not None:
                if timestep == -1:
                    timestep = self.quantity_timesteps[quantity][-1]
                if timestep not in self.quantity_timesteps[quantity]:
                    raise IndexError(f"timestep index {timestep} out of range for quantity '{quantity}'")

                ds = _open_group_ts(timestep)
                da = ds[quantity]

                with xr.open_dataset(self.data_path) as root_ds:
                    coords = {dim: root_ds[dim].values for dim in da.dims if dim in root_ds}
                    da = da.assign_coords(coords)

                da = _apply_selection(da)

                da.attrs["description"] = f"Mesh data for {quantity} at timestep {timestep}"
                return da.squeeze()

            else:
                dataarrays = []
                time_coords = []
                with xr.open_dataset(self.data_path) as root_ds:
                    for ts in ts_list:
                        ds = _open_group_ts(ts)
                        if quantity not in ds:
                            raise KeyError(f"Quantity '{quantity}' not found in timestep {ts}")
                        da = ds[quantity]
                        coords = {dim: root_ds[dim].values for dim in da.dims if dim in root_ds}
                        da = da.assign_coords(coords)
                        da = _apply_selection(da)
                        dataarrays.append(da)
                        time_coords.append(self.time_values[ts])

                stacked = xr.concat(dataarrays, dim="time")
                stacked = stacked.assign_coords(time=time_coords)
                stacked.name = quantity
                return stacked

        else:
            with xr.open_dataset(self.data_path) as root_ds:
                if quantity not in root_ds:
                    raise KeyError(f"Quantity '{quantity}' not found in file {self.data_path}")
                da = root_ds[quantity]
                coords = {dim: root_ds[dim].values for dim in da.dims if dim in root_ds}
                if coords:
                    da = da.assign_coords(coords)
                da = da.rename(quantity)
                return da

    # ---------- convenience / plotting / export methods ----------

    def plot_slice(
        self,
        quantity: str,
        *,
        str_select: str = "",
        figname: Optional[str] = None,
        ax: Optional[Any] = None,
        cartesian_coords: bool = False,
        cmap: str = "RdBu",
    ):
        """
        Plot a slice of the dataset for a given quantity.
        Can produce static 1D/2D plots or time-evolution plots/animations.
        """
        str_select = str_select.replace(" ", "")
        dict_select = parse_str_select(str_select) if str_select else {}

        timestep_locked = "timestep" in dict_select
        str_select_OK = "_".join(f"{k}eq{v}" for k, v in dict_select.items())
        if figname is None:
            figname = f"FIELD_{quantity}_slice_{str_select_OK}.png"
            figname = figname.replace("species", "sp")
            figname = figname.replace("fdistribu", "f")

        if timestep_locked:
            timestep = dict_select.pop("timestep")

            if not isinstance(timestep, int):
                times = np.array(self.time_values)
                nearest_idx = int(np.argmin(np.abs(times - timestep)))
                timestep = self.quantity_timesteps[quantity][nearest_idx]

            if quantity not in self.quantity_timesteps:
                raise KeyError(f"Quantity '{quantity}' is not recognised as time-dependent in this file.")
            if timestep >= len(self.quantity_timesteps[quantity]):
                raise IndexError(f"Timestep index {timestep} out of range for quantity '{quantity}'")

            sim_time = self.time_values[self.quantity_timesteps[quantity][timestep]]
            sel_str = ", ".join(
                f"{k}={self.load(k)[v]:.2f}" if isinstance(v, int) else f"{k}={v:.2f}" for k, v in dict_select.items()
            )

            data_var = self.load(quantity, timestep=timestep, select_dims=dict_select)
            ndim = data_var.ndim
            dims = data_var.dims

            if cartesian_coords:
                if ("tor1" not in dict_select.keys()) and ("tor2" not in dict_select.keys()):
                    R = self.load("R_coord")
                    Z = self.load("Z_coord")
                    data_var = data_var.assign_coords(R=(("tor1", "tor2"), R.values), Z=(("tor1", "tor2"), Z.values))
                else:
                    warnings.warn(
                        "Current dimension selection doesn't allow for cartesian plots. "
                        "Remove tor1 or tor2 component.",
                        UserWarning,
                    )
                    cartesian_coords = False

            usr_ax = True
            if ax is None:
                ax = plt.axes()
                usr_ax = False

            if ndim == 1:
                data_var.plot(ax=ax)
                ax.set_title(f"{quantity} at {sim_time}s\n{sel_str}")
                if not usr_ax:
                    plt.savefig(figname)
                    plt.close(ax.figure)
                    print(f"--> 1D plot saved: {figname}")
                return

            elif ndim == 2:
                if cartesian_coords:
                    data_var.plot.pcolormesh(
                        ax=ax,
                        x="R",
                        y="Z",
                        add_colorbar=True,
                        cmap=cmap,
                        cbar_kwargs={"label": f"{quantity}", "cmap": f"{cmap}"},
                    )
                else:
                    data_var.plot(ax=ax, cbar_kwargs={"label": f"{quantity}", "cmap": f"{cmap}"}, cmap=cmap)
                ax.set_title(f"{quantity} at {sim_time}s\n{sel_str}")
                if not usr_ax:
                    plt.savefig(figname)
                    plt.close(ax.figure)
                    print(f"--> 2D plot saved: {figname}")
                return

            else:
                print(f"[WARN] Cannot handle static data of shape {data_var.shape}")
                return

        else:
            # time evolution / animation
            sel_str = ", ".join(
                f"{k}={self.load(k)[v]:.2f}" if isinstance(v, int) else f"{k}={v:.2f}" for k, v in dict_select.items()
            )
            if quantity not in self.quantity_timesteps:
                raise KeyError(f"Quantity '{quantity}' is not time-dependent in this file.")

            timesteps = self.quantity_timesteps[quantity]
            time_values = [self.time_values[i] for i in timesteps]
            non_time_dims = {k: v for k, v in dict_select.items() if k != "timestep"}

            first_slice = self.load(quantity, timestep=0, select_dims=non_time_dims)
            ndim = first_slice.ndim + 1  # +time
            dims = first_slice.dims

            if ax is None:
                fig, ax = plt.subplots()
            else:
                fig = ax.figure

            if ndim == 1:
                values = self.load(quantity, select_dims=non_time_dims).values
                ax.plot(values, time_values, marker="o")
                ax.set_xlabel(quantity)
                ax.set_ylabel("Time (s)")
                ax.set_title(f"Evolution of {quantity} over time\n{sel_str}")

                plt.savefig(figname)
                plt.close(ax.figure)
                print(f"--> Time plot saved: {figname}")
                return

            elif ndim == 2:
                data_2d = self.load(quantity, select_dims=non_time_dims)
                name = first_slice.coords[dims[0]].name
                if name == "tor2":
                    x = self.load("breakpoints_" + name)
                    dt = np.diff(time_values).mean()
                    time_values = np.append(time_values, time_values[-1] + dt)
                else:
                    x = first_slice.coords[dims[0]].values
                pcm = ax.pcolormesh(x, time_values, data_2d, cmap=cmap)
                fig.colorbar(pcm, ax=ax, label=quantity)
                ax.set_xlabel(first_slice.coords[dims[0]].name if dims else "")
                ax.set_ylabel("Time (s)")
                ax.set_title(f"Evolution of {quantity} over time\n{sel_str}")

                plt.savefig(figname)
                plt.close(ax.figure)
                print(f"--> 2D colormesh over time saved: {figname}")
                return

            elif ndim == 3:
                # 3D time evolution -> create animation
                if cartesian_coords:
                    if ("tor1" not in non_time_dims.keys()) and ("tor2" not in non_time_dims.keys()):
                        try:
                            R = self.load("R_coord")
                            Z = self.load("Z_coord")
                        except Exception:
                            R = self.load("R_coord")
                            Z = self.load("Z_coord")

                        first_slice = first_slice.assign_coords(
                            R=(("tor1", "tor2"), R.values), Z=(("tor1", "tor2"), Z.values)
                        )
                        pcm = first_slice.plot.pcolormesh(
                            ax=ax,
                            x="R",
                            y="Z",
                            add_colorbar=True,
                            cmap=cmap,
                            cbar_kwargs={"label": f"{quantity}", "cmap": f"{cmap}"},
                        )

                        def update(frame_idx):
                            sec = time_values[frame_idx]
                            timestep = timesteps[frame_idx]
                            data = self.load(quantity, timestep=timestep, select_dims=non_time_dims)
                            data = data.assign_coords(R=(("tor1", "tor2"), R.values), Z=(("tor1", "tor2"), Z.values))
                            pcm.set_array(data.values.ravel())
                            ax.set_title(f"{quantity} at {sec:.3f}s\n{sel_str}")
                            return [pcm]

                        ani = animation.FuncAnimation(fig, update, frames=len(timesteps), blit=False)
                    else:
                        warnings.warn(
                            "Current dimension selection doesn't allow for cartesian plots. "
                            "Falling back to normal plotting.",
                            UserWarning,
                        )
                        cartesian_coords = False

                if not cartesian_coords:
                    x_vals = first_slice.coords[dims[1]].values
                    y_vals = first_slice.coords[dims[0]].values
                    extent = [x_vals[0], x_vals[-1], y_vals[0], y_vals[-1]]
                    im = ax.imshow(first_slice.values, origin="lower", aspect="auto", extent=extent, cmap=cmap)
                    fig.colorbar(im, ax=ax, label=quantity)

                    def update(frame_idx):
                        timestep = timesteps[frame_idx]
                        sec = time_values[frame_idx]
                        data = self.load(quantity, timestep=timestep, select_dims=non_time_dims).data
                        im.set_array(data)
                        ax.set_xlabel(first_slice.coords[dims[0]].name)
                        ax.set_ylabel(first_slice.coords[dims[1]].name)
                        ax.set_title(f"{quantity} at {sec:.3f}s\n{sel_str}")
                        return [im]

                    ani = animation.FuncAnimation(fig, update, frames=len(timesteps), blit=False)

                else:
                    pass

                ani.save(figname.replace(".png", ".mp4"), writer="ffmpeg", extra_args=["-vcodec", "mpeg4"])
                plt.close(ax.figure)
                print(f'--> Animation saved: {figname.replace(".png", ".mp4")}')
                return

            else:
                print(f"[WARN] Can't handle shape {first_slice.shape} with dims {dims}")
                print("Maximum number of time-dependent dimensions is 2")
                return

    def export_dataset(self, quantity: str, str_select: Optional[str] = None, filename: Optional[str] = None):
        """
        Export a subset (or whole) dataset to a NetCDF4/HDF5 file using xarray's to_netcdf.
        """
        str_select = (str_select or "").replace(" ", "")
        dict_select = {
            key: int(value) for key, value in (pair.split("=") for pair in str_select.split(",") if "=" in pair)
        }
        str_select_OK = "_".join(f"{k}eq{v}" for k, v in dict_select.items())

        if filename is None:
            filename = f"exported_dataset_{quantity}_{str_select_OK}.nc"

        timestep = dict_select.pop("timestep", None)
        dataset = self.load(quantity, timestep=timestep, select_dims=dict_select).to_dataset(name=quantity)
        dataset.to_netcdf(filename, mode="w")
        print(f"--> Dataset exported to {filename}")

    def map_to_cartesian(self):
        """
        Convert toroidal coordinates (R, Z, tor1, tor2, tor3) into
        Cartesian coordinates (x, y, z).
        """
        if self.spatial_dim != 3:
            raise ValueError(f"Expected 3D data, but got {self.spatial_dim}D data")
        r_coord = self.load("R_coord")
        z_coord = self.load("Z_coord")
        tor1 = self.load("tor1")
        tor2 = self.load("tor2")
        tor3 = self.load("tor3")

        phi_values = np.broadcast_to(tor3.values.reshape((1, 1, -1)), r_coord.shape)
        phi = xr.DataArray(
            phi_values,
            dims=("tor1", "tor2", "tor3"),
            coords={"tor1": tor1.values, "tor2": tor2.values, "tor3": tor3.values},
        )

        phi = phi.broadcast_like(r_coord)
        x = r_coord * np.cos(phi)
        y = r_coord * np.sin(phi)

        return x, y, z_coord

    def export_to_vtk(self, quantity: str, filename: Optional[str] = None, timestep: int = 0):
        """
        Export a field (one timestep, selected species/vpar/mu) to a VTK structured grid file.
        Requires vtk and vtk.util.numpy_support available at runtime.
        """
        try:
            import vtk
            from vtk.util import numpy_support
        except ImportError as e:
            raise ImportError("vtk python bindings are required for export_to_vtk") from e

        if quantity not in self.quantity_timesteps:
            raise KeyError(f"Quantity '{quantity}' not found or not time-dependent")

        if timestep >= len(self.quantity_timesteps[quantity]):
            raise IndexError(f"Timestep index {timestep} out of range for quantity '{quantity}'")

        if filename is None:
            filename = f"{quantity}.vts"

        x, y, z = self.map_to_cartesian()

        str_select = "species=0,vpar=0,mu=0"
        dict_select = {
            key: int(value) for key, value in (pair.split("=") for pair in str_select.split(",") if "=" in pair)
        }

        ds = self.load(quantity, timestep=timestep, select_dims=dict_select)

        data = ds.values.astype(np.float32)
        x = x.values.astype(np.float32)
        y = y.values.astype(np.float32)
        z = z.values.astype(np.float32)

        nx, ny, nz = data.shape
        data_vtk = np.ascontiguousarray(data.transpose(2, 1, 0)).ravel(order="F")
        x_vtk = np.ascontiguousarray(x.transpose(2, 1, 0)).ravel(order="F")
        y_vtk = np.ascontiguousarray(y.transpose(2, 1, 0)).ravel(order="F")
        z_vtk = np.ascontiguousarray(z.transpose(2, 1, 0)).ravel(order="F")

        structured_grid = vtk.vtkStructuredGrid()
        structured_grid.SetDimensions(nz, ny, nx)

        points = vtk.vtkPoints()
        for i in range(nx * ny * nz):
            points.InsertNextPoint(x_vtk[i], y_vtk[i], z_vtk[i])
        structured_grid.SetPoints(points)

        vtk_data = numpy_support.numpy_to_vtk(data_vtk, deep=True, array_type=vtk.VTK_FLOAT)
        vtk_data.SetName(ds.name if ds.name else f"{quantity}")
        structured_grid.GetPointData().SetScalars(vtk_data)

        writer = vtk.vtkXMLStructuredGridWriter()
        writer.SetFileName(filename)
        writer.SetInputData(structured_grid)
        writer.Write()
        print(f"--> Exported to VTK : {filename}")

    def plot_poloidalCS(self, timestep: int = 0, figname: str = "poloidal_CS_profiles.png"):
        """
        Plot poloidal cross-section profiles for the field data. Similar behaviour to original method.
        """
        other_quantities = [
            q for q in self.quantities if q not in ["fdistribu_sptor2Dv2D", "electrostatic_potential_tor2D"]
        ]

        _, axs = plt.subplots(2, 3, figsize=(12, 8))

        # Static plots
        try:
            safety_factor = self.load("safety_factor_tor1")
            pressure_tor1 = self.load("pressure_tor1")
        except KeyError as e:
            warnings.warn(f"Missing expected static quantity: {e}")
            return

        safety_factor.plot(ax=axs[0][0], marker="o", linestyle="-")
        axs[0][0].set_xlabel("$r/a$")
        axs[0][0].set_ylabel("$q$")

        pressure_tor1.plot(ax=axs[0][1], marker="o", linestyle="-", color="orange")
        axs[0][1].set_xlabel("$r/a$")
        axs[0][1].set_ylabel("averaged pressure")

        for i, quantity in enumerate(other_quantities[:3]):
            data_ds = self.load(quantity, timestep)
            ax = axs[1][i]
            data_mean = data_ds.mean(dim="tor2")
            if "species" in data_mean.dims:
                species_dim = data_mean.sizes["species"]
                colors = ["blue", "orange"]
                for sp in range(min(2, species_dim)):
                    data_mean.sel(species=sp).plot(
                        ax=ax, label=f"species {sp}", marker="o", linestyle="-", color=colors[sp % len(colors)]
                    )
                ax.legend()
            else:
                data_mean.plot(ax=ax, marker="o")
            ax.set_xlabel("tor1")
            ax.set_ylabel(quantity)
        plt.tight_layout()
        plt.savefig(figname)
        print(f"--> Figure saved: {figname}")

    @staticmethod
    def compare_slice(
        str_select, file1, *, file2=None, quantity=None, figname=None, axs=None, cmap="RdBu", cartesian_coords=False
    ):
        """
        Compare a quantity between two datasets (or two timesteps of the same dataset).
        Produces side-by-side plots and their difference.
        """
        field_diag1 = Field(file1)
        if file2 is None:
            file2 = file1
            field_diag2 = field_diag1
        else:
            field_diag2 = Field(file2)

        if quantity is not None:
            assert (quantity in field_diag1.quantities) and (quantity in field_diag2.quantities)
        else:
            available_quantities = [q for q in field_diag1.quantities if q != "time_saved"]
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

        str_select = str_select.replace(" ", "")
        dict_select = parse_str_select(str_select) if str_select else {}

        str_select_OK = "_".join(f"{k}eq{v}" for k, v in dict_select.items())

        timestep_1 = dict_select.pop("timestep1", None)
        timestep_2 = dict_select.pop("timestep2", None)
        timestep = dict_select.pop("timestep", None)

        if timestep is not None:
            assert (
                timestep in field_diag1.quantity_timesteps[quantity]
                and timestep in field_diag2.quantity_timesteps[quantity]
            )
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

        ds1 = field_diag1.load(quantity, timestep=timestep_1, select_dims=dict_select)
        ds2 = field_diag2.load(quantity, timestep=timestep_2, select_dims=dict_select)
        diff_select = ds1 - ds2

        if cartesian_coords:
            if ("tor1" not in dict_select.keys()) and ("tor2" not in dict_select.keys()):
                R = field_diag1.load(quantity="R_coord")
                Z = field_diag1.load(quantity="Z_coord")

                ds1 = ds1.assign_coords(R=(("tor1", "tor2"), R.values), Z=(("tor1", "tor2"), Z.values))
                ds2 = ds2.assign_coords(R=(("tor1", "tor2"), R.values), Z=(("tor1", "tor2"), Z.values))
                diff_select = diff_select.assign_coords(R=(("tor1", "tor2"), R.values), Z=(("tor1", "tor2"), Z.values))
            else:
                warnings.warn(
                    "Current dimension selection doesn't allow for cartesian plots. " "Remove tor1 or tor2 component.",
                    UserWarning,
                )
                cartesian_coords = False

        usr_ax = True
        if axs is None:
            usr_ax = False
            fig, axs = plt.subplots(1, 3, figsize=(24, 6))

        if cartesian_coords:
            ds1.plot.pcolormesh(ax=axs[0], x="R", y="Z", cmap=cmap, add_colorbar=True, cbar_kwargs={"label": quantity})
            axs[0].set_title(f"{file1}, timestep {timestep_1}")
            ds2.plot.pcolormesh(ax=axs[1], x="R", y="Z", cmap=cmap, add_colorbar=True, cbar_kwargs={"label": quantity})
            axs[1].set_title(f"{file2}, timestep {timestep_2}")
            diff_select.plot.pcolormesh(
                ax=axs[2], x="R", y="Z", cmap=cmap, add_colorbar=True, cbar_kwargs={"label": f"{quantity} (diff)"}
            )
            axs[2].set_title("Difference")
        else:
            ds1.plot(ax=axs[0], cmap=cmap, cbar_kwargs={"label": quantity})
            axs[0].set_title(f"{file1}, timestep {timestep_1}")
            ds2.plot(ax=axs[1], cmap=cmap, cbar_kwargs={"label": quantity})
            axs[1].set_title(f"{file2}, timestep {timestep_2}")
            diff_select.plot(ax=axs[2], cmap=cmap, cbar_kwargs={"label": f"{quantity} (diff)"})
            axs[2].set_title("Difference")

        if figname is None:
            figname = f"compare_slice_{quantity}_{str_select_OK}_t{timestep_1}_vs_t{timestep_2}.png"

        if not usr_ax:
            plt.savefig(figname)
            print("--> Figure saved in: {}".format(figname))


# ------------ Helper Functions ------------


def parse_str_select(str_select: str) -> dict:
    """Parse string like 'timestep=1.5,vpar=0' into dict with int/float."""
    result = {}
    for pair in str_select.split(","):
        if "=" not in pair:
            continue
        key, value = pair.split("=")
        value = value.strip()
        try:
            result[key] = int(value)
        except ValueError:
            try:
                result[key] = float(value)
            except ValueError:
                result[key] = value
    return result
