import re
from typing import Dict, List, Optional, Any

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import warnings
from matplotlib import animation


def preprocess(ds):
    """
    Preprocess datasets before combination.
    - Expand along the correct time coordinate ('time_fdistribu' or 'time_diags')
    - Merge the datasets
    """
    if "time_fdistribu" in ds.variables:
        time_var = "time_fdistribu"
    elif "time_diags" in ds.variables:
        time_var = "time_diags"
    else:
        return ds

    t = float(ds[time_var].values)
    ds = ds.drop_vars(time_var)
    ds = ds.expand_dims({time_var: [t]})
    ds = ds.assign_coords({time_var: [t]})

    return ds


class Field(xr.Dataset):
    """
    Field diagnostics: inherits from xarray.Dataset.
    Usage examples can be found in test.py and Phi.py.
    """

    TIMESTEP_GROUP_RE = re.compile(r"^timestep(\d+)$")
    __slots__ = (
        "data_paths",
        "data_dir",
        "time_values",
        "n_timesteps",
        "spatial_dim",
        "quantities",
        "quantity_timesteps",
        "time_dep_keys",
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

    def __init__(self, data_dir: str):
        self.data_dir = data_dir if data_dir.endswith("/") else data_dir + "/"
        self.data_paths = self.data_dir + "*.nc"

        self.spatial_dim: Optional[int] = None
        self.quantities: List[str] = []
        self.quantity_timesteps: Dict[str, List[int]] = {}

        mf_dataset = xr.open_mfdataset(
            self.data_paths, engine="netcdf4", preprocess=preprocess, combine="by_coords", mask_and_scale=False
        )
        super().__init__(mf_dataset)
        self._init_spatial_dim()
        self.time_dep_keys = [
            k
            for k, v in self.data_vars.items()
            if (v.dims and v.dims[0] in ("time_diags", "time_fdistribu") and not any(x in k for x in ("iter", "nb")))
        ]

    # ---------- init helpers (used on init) ----------

    def _init_spatial_dim(self) -> None:
        """
        Set simulation's spatial dimension (2 or 3).
        """
        self.spatial_dim = 3 if "tor3" in self.keys() else 2

    # ---------- Class Methods ----------

    def _keys(self):
        """
        Print a summary of available time-independent and time-dependent variables,
        including their dimensions, shapes, and timesteps.
        Works on the combined Field dataset.
        """
        # Identify time dimensions in the dataset
        time_dims = [d for d in self.dims if d.startswith("time")]

        print("\nTime independent keys available:")
        for key, da in self.data_vars.items():
            if any(td in da.dims for td in time_dims):
                continue
            dims_str = "{SCALAR}" if len(da.dims) == 0 else "{" + ", ".join(da.dims) + "}"
            print(f"/{key:<35} Variable {dims_str} Shape {da.shape}")

        print("\nTime dependent quantities available:")
        for key, da in self.data_vars.items():
            if ("iter" in key) or (key == "nb_restart"):
                continue
            time_in_da = [td for td in time_dims if td in da.dims]
            if not time_in_da:
                continue

            other_dims = [d for d in da.dims if d not in time_in_da]
            dims_str = "{time, " + ", ".join(other_dims) + "}" if other_dims else "{time}"

            timesteps = []
            for td in time_in_da:
                timesteps.extend(self[td].values.tolist())

            shape = da.shape
            print(f"/{key:<35} Variable {dims_str} Shape {shape} Timesteps {timesteps}")

    # ---------- convenience / plotting / export methods ----------

    def plot_slice(
        self,
        quantity: str,
        *,
        str_select: str = "",
        figname: Optional[str] = None,
        ax: Optional[Any] = None,
        cartesian_coords: bool = False,
        cmap: str = "hot",
    ):
        """
        Plot a slice of the dataset for a given quantity.
        Can produce static 1D/2D plots or time-evolution plots/animations.
        """
        str_select = str_select.replace(" ", "")
        dict_select = parse_str_select(str_select) if str_select else {}

        timestep_locked = "time" in dict_select
        str_select_OK = "_".join(f"{k}eq{v}" for k, v in dict_select.items())
        if figname is None:
            figname = f"FIELD_{quantity}_slice_{str_select_OK}.png"
            figname = figname.replace("species", "sp")
            figname = figname.replace("fdistribu", "f")

        if not any(dim in ["time_diags", "time_fdistribu"] for dim in self[quantity].dims):
            raise KeyError(f"{quantity} is not recognised as time-dependent.")

        if timestep_locked:
            time_dim = self[quantity].dims[0]
            dict_select[time_dim] = dict_select.pop("time")
            max_timestep = len(self[quantity][time_dim])
            assert dict_select[time_dim] < max_timestep
            if isinstance(dict_select[time_dim], int):
                sim_time = self[time_dim][dict_select[time_dim]].values
            else:
                sim_time = dict_select[time_dim]
            sel_str = ", ".join(
                f"{k}={self[k].isel({self[k].dims[0]: v}):.2f}" if isinstance(v, int) else f"{k}={v:.2f}"
                for k, v in dict_select.items()
            )
            data_var = _apply_selection(self[quantity], dict_select)
            ndim = data_var.ndim
            dims = data_var.dims
            if cartesian_coords:
                if ("tor1" not in dict_select.keys()) and ("tor2" not in dict_select.keys()):
                    R = self["R_coord"]
                    Z = self["Z_coord"]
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
                ax.set_title(f"{quantity} at {sim_time}s\n{sel_str}", pad=15)
                if not usr_ax:
                    plt.savefig(figname)
                    plt.close(ax.figure)
                    print(f"--> 1D plot saved: {figname}")
                return

            elif ndim == 2:
                if cartesian_coords:
                    max_value = data_var.max().compute().item()
                    min_value = data_var.min().compute().item()
                    if min_value < 0.01:
                        max_value = max([abs(min_value), abs(max_value)])
                        min_value = -max_value
                        cmap: str = "seismic"
                    data_var.plot.pcolormesh(
                        ax=ax,
                        x="R",
                        y="Z",
                        cbar_kwargs={"label": f"{quantity}", "cmap": f"{cmap}"},
                        cmap=cmap,
                        vmin=min_value,
                        vmax=max_value,
                    )
                else:
                    data_var.plot(ax=ax, cbar_kwargs={"label": f"{quantity}", "cmap": f"{cmap}"}, cmap=cmap)
                ax.set_title(f"{quantity} at {sim_time}s\n{sel_str}", pad=15)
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
                f"{k}={self[k].isel({self[k].dims[0]: v}):.2f}" if isinstance(v, int) else f"{k}={v:.2f}"
                for k, v in dict_select.items()
            )

            time_name = self[quantity].dims[0]
            time_values = self[time_name].values
            list(range(len(time_values)))
            non_time_dims = {k: v for k, v in dict_select.items() if k != "time"}

            first_slice = _apply_selection(self[quantity].isel({time_name: 0}), non_time_dims)
            ndim = first_slice.ndim + 1  # +time
            dims = first_slice.dims

            if ax is None:
                fig, ax = plt.subplots()
            else:
                fig = ax.figure

            if ndim == 1:
                values = _apply_selection(self[quantity], non_time_dims).values
                ax.plot(values, time_values, marker="o")
                ax.set_xlabel(quantity)
                ax.set_ylabel("Time (s)")
                ax.set_title(f"Evolution of {quantity} over time\n{sel_str}", pad=15)

                plt.savefig(figname)
                plt.close(ax.figure)
                print(f"--> Time plot saved: {figname}")
                return

            elif ndim == 2:
                data_2d = _apply_selection(self[quantity], non_time_dims)
                name = first_slice.coords[dims[0]].name
                if name == "tor2":
                    x = self["breakpoints_tor2"]
                    dt = np.diff(time_values).mean()
                    time_values = np.append(time_values, time_values[-1] + dt)
                else:
                    x = first_slice.coords[dims[0]].values
                max_value = x.max().compute().item()
                min_value = x.min().compute().item()
                if min_value < 0.01:
                    max_value = max([abs(min_value), abs(max_value)])
                    min_value = -max_value
                    cmap: str = "seismic"
                pcm = ax.pcolormesh(x, time_values, data_2d, cmap=cmap, vmin=min_value, vmax=max_value)
                fig.colorbar(pcm, ax=ax, label=quantity)
                ax.set_xlabel(first_slice.coords[dims[0]].name if dims else "")
                ax.set_ylabel("Time (s)")
                ax.set_title(f"Evolution of {quantity} over time\n{sel_str}", pad=15)

                plt.savefig(figname)
                plt.close(ax.figure)
                print(f"--> 2D colormesh over time saved: {figname}")
                return

            elif ndim == 3:
                # 3D time evolution -> create animation
                if cartesian_coords:
                    if ("tor1" not in non_time_dims.keys()) and ("tor2" not in non_time_dims.keys()):
                        R = self["R_coord"]
                        Z = self["Z_coord"]
                        first_slice = first_slice.assign_coords(
                            R=(("tor1", "tor2"), R.values), Z=(("tor1", "tor2"), Z.values)
                        )
                        max_value = first_slice.max().compute().item()
                        min_value = first_slice.min().compute().item()
                        if min_value < 0.01:
                            max_value = max([abs(min_value), abs(max_value)])
                            min_value = -max_value
                            cmap: str = "seismic"
                        pcm = first_slice.plot.pcolormesh(
                            ax=ax,
                            x="R",
                            y="Z",
                            add_colorbar=True,
                            cmap=cmap,
                            cbar_kwargs={"label": f"{quantity}", "cmap": f"{cmap}"},
                            vmin=min_value,
                            vmax=max_value,
                        )

                        def update(frame_idx):
                            sec = time_values[frame_idx]
                            data = _apply_selection(self[quantity].isel({time_name: frame_idx}), non_time_dims)
                            data = data.assign_coords(R=(("tor1", "tor2"), R.values), Z=(("tor1", "tor2"), Z.values))
                            pcm.set_array(data.values.ravel())
                            ax.set_title(f"{quantity} at {sec:.3f}s\n{sel_str}", pad=15)
                            return [pcm]

                        ani = animation.FuncAnimation(fig, update, frames=len(time_values), blit=False)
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
                        sec = time_values[frame_idx]
                        data = _apply_selection(self[quantity].isel({time_name: frame_idx}), non_time_dims).data
                        im.set_array(data)
                        ax.set_xlabel(first_slice.coords[dims[0]].name)
                        ax.set_ylabel(first_slice.coords[dims[1]].name)
                        ax.set_title(f"{quantity} at {sec:.3f}s\n{sel_str}")
                        return [im]

                    ani = animation.FuncAnimation(fig, update, frames=len(time_values), blit=False)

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
        dict_select = parse_str_select(str_select) if str_select else {}
        str_select_OK = "_".join(f"{k}eq{v}" for k, v in dict_select.items())

        if filename is None:
            filename = f"exported_dataset_{quantity}_{str_select_OK}.nc"

        time_name = self[quantity].dims[0]
        dict_select[time_name] = dict_select.pop("time", None)
        dataset = _apply_selection(self[quantity], dict_select).to_dataset(name=quantity)
        dataset.to_netcdf(filename, mode="w")
        print(f"--> Dataset exported to {filename}")

    def map_to_cartesian(self):
        """
        Convert toroidal coordinates (R, Z, tor1, tor2, tor3) into
        Cartesian coordinates (x, y, z).
        """
        if self.spatial_dim != 3:
            raise ValueError(f"Expected 3D data, but got {self.spatial_dim}D data")
        r_coord = self["R_coord"]
        z_coord = self["Z_coord"]
        tor1 = self["tor1"]
        tor2 = self["tor2"]
        tor3 = self["tor3"]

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
        time_name = self[quantity].dims[0]
        dict_select[time_name] = dict_select.pop("time")
        ds = _apply_selection(self[quantity], dict_select)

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
        other_quantities = ["Upar", "density", "temperature"]

        _, axs = plt.subplots(2, 3, figsize=(12, 8))

        # Static plots
        try:
            safety_factor = self["safety_factor_tor1"]
            pressure_tor1 = self["pressure_tor1"]
        except KeyError as e:
            warnings.warn(f"Missing expected static quantity: {e}")
            return

        safety_factor.plot(ax=axs[0][0], marker="o", linestyle="-")
        axs[0][0].set_xlabel("$r/a$")
        axs[0][0].set_ylabel("$q$")

        pressure_tor1.plot(ax=axs[0][1], marker="o", linestyle="-", color="orange")
        axs[0][1].set_xlabel("$r/a$")
        axs[0][1].set_ylabel("averaged pressure")

        for i, quantity in enumerate(other_quantities):
            time_name = self[quantity].dims[0]
            data_ds = self[quantity].isel({time_name: timestep})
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
        str_select, dir1, *, dir2=None, quantity=None, figname=None, axs=None, cmap="hot", cartesian_coords=False
    ):
        """
        Compare a quantity between two datasets (or two timesteps of the same dataset).
        Produces side-by-side plots and their difference.
        """
        field_diag1 = Field(dir1)
        if dir2 is None:
            dir2 = dir1
            field_diag2 = field_diag1
        else:
            field_diag2 = Field(dir2)

        av_keys_d1 = field_diag1.time_dep_keys
        av_keys_d2 = field_diag2.time_dep_keys
        available_quantities = [q for q in av_keys_d1 if q in av_keys_d2]

        if quantity is not None:
            assert quantity in available_quantities
        else:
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

        timestep_1 = dict_select.pop("time1", None)
        timestep_2 = dict_select.pop("time2", None)
        timestep = dict_select.pop("time", None)

        time_name = field_diag1[quantity].dims[0]
        time_values_d1 = field_diag1[time_name].values
        time_values_d2 = field_diag2[time_name].values
        n_timesteps_d1 = len(time_values_d1)
        n_timesteps_d2 = len(time_values_d2)
        max_idx_timesteps = min(n_timesteps_d1, n_timesteps_d2)

        if timestep is not None:
            assert timestep < max_idx_timesteps
            timestep_1 = timestep_2 = timestep

        if timestep_1 is None:
            print(f"Available timesteps for {quantity} : {range(n_timesteps_d1)}")
            while timestep_1 is None:
                try:
                    choice = int(input(f"Select the first timestep ({dir1}): "))
                    if choice < n_timesteps_d1:
                        timestep_1 = choice
                    else:
                        print("Invalid timestep for dir1.")
                except ValueError:
                    print("Please enter a valid integer.")

        if timestep_2 is None:
            print(f"Available timesteps for {quantity} : {range(n_timesteps_d2)}")
            while timestep_2 is None:
                try:
                    choice = int(input(f"Select the second timestep ({dir2}): "))
                    if choice < n_timesteps_d2:
                        timestep_2 = choice
                    else:
                        print("Invalid timestep for dir2.")
                except ValueError:
                    print("Please enter a valid integer.")

        ds1 = _apply_selection(field_diag1[quantity], dict_select)
        ds2 = _apply_selection(field_diag2[quantity], dict_select)
        ds1 = (
            ds1.isel({time_name: timestep_1})
            if isinstance(timestep_1, int)
            else ds1.sel({time_name: timestep_1}, method="nearest")
        )
        ds2 = (
            ds2.isel({time_name: timestep_2})
            if isinstance(timestep_2, int)
            else ds2.sel({time_name: timestep_2}, method="nearest")
        )
        diff_select = ds1 - ds2

        def resolve_time(field, time_name, t):
            return field[time_name][t].values if isinstance(t, int) else t

        sim_time1 = resolve_time(field_diag1, time_name, timestep_1)
        sim_time2 = resolve_time(field_diag2, time_name, timestep_2)

        if cartesian_coords:
            if ("tor1" not in dict_select.keys()) and ("tor2" not in dict_select.keys()):
                R = field_diag1["R_coord"]
                Z = field_diag1["Z_coord"]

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
            axs[0].set_title(f"{dir1}/{quantity}, time {sim_time1}", pad=12)
            ds2.plot.pcolormesh(ax=axs[1], x="R", y="Z", cmap=cmap, add_colorbar=True, cbar_kwargs={"label": quantity})
            axs[1].set_title(f"{dir2}/{quantity}, time {sim_time2}", pad=12)
            diff_select.plot.pcolormesh(
                ax=axs[2], x="R", y="Z", cmap=cmap, add_colorbar=True, cbar_kwargs={"label": f"{quantity} (diff)"}
            )
            axs[2].set_title("Difference", pad=12)
        else:
            ds1.plot(ax=axs[0], cmap=cmap, cbar_kwargs={"label": quantity})
            axs[0].set_title(f"{dir1}/{quantity}, time {sim_time1}", pad=12)
            ds2.plot(ax=axs[1], cmap=cmap, cbar_kwargs={"label": quantity})
            axs[1].set_title(f"{dir2}/{quantity}, time {sim_time2}", pad=12)
            diff_select.plot(ax=axs[2], cmap=cmap, cbar_kwargs={"label": f"{quantity} (diff)"})
            axs[2].set_title("Difference", pad=12)

        if figname is None:
            figname = f"compare_slice_{quantity}_{str_select_OK}_t{sim_time1}_vs_t{sim_time2}.png"

        if not usr_ax:
            plt.savefig(figname)
            print("--> Figure saved in: {}".format(figname))


# ------------ Helper Functions ------------


def _apply_selection(da: xr.DataArray, select_dims) -> xr.DataArray:
    """Apply selection with int -> isel, float -> sel (nearest)."""
    isel_dict = {d: v for d, v in select_dims.items() if isinstance(v, int) and d in da.dims}
    sel_dict = {d: v for d, v in select_dims.items() if isinstance(v, float) and d in da.dims}

    if isel_dict:
        da = da.isel(isel_dict)
    if sel_dict:
        da = da.sel(sel_dict, method="nearest")
    return da


def parse_str_select(str_select: str) -> dict:
    """Parse string like 'time=1.5,vpar=0' into dict with int/float."""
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
