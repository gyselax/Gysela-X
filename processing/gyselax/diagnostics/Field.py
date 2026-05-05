# Remove file locking for faster file access
import os

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import re
from typing import List, Optional, Any

import numpy as np
import xarray as xr
import dask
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

        mf_dataset = xr.open_mfdataset(
            self.data_paths,
            engine="netcdf4",
            preprocess=preprocess,
            combine="by_coords",
            mask_and_scale=False,
            chunks={"time_fdistribu": 1, "time_diags": 1},
        )
        #         mf_dataset = xr.open_mfdataset(
        #             self.data_paths, engine="h5netcdf", preprocess=preprocess, combine="by_coords", mask_and_scale=False, backend_kwargs={"phony_dims": "sort"}, parallel=True
        #         )
        super().__init__(mf_dataset)
        self._init_spatial_dim()
        self.time_dep_keys = [
            k
            for k, v in self.data_vars.items()
            if (v.dims and v.dims[0] in ("time_diags", "time_fdistribu") and not any(x in k for x in ("iter", "nb")))
        ]

    # ---------- Helper Utilities ----------

    def _init_spatial_dim(self) -> None:
        """
        Set simulation's spatial dimension (2 or 3).
        """
        self.spatial_dim = 3 if "tor3" in self.keys() else 2

    def _prepare_static_slice(self, quantity, select_dict, cartesian_coords, delta=False):
        """
        Returns a metadata dictionary describing a fully prepared static slice:
            - selected DataArray with associated coords
            - simulation time
            - selection string for title
            - ndims, dims
        """
        time_dim = self[quantity].dims[0]
        sel = dict(select_dict)
        sel[time_dim] = select_dict.pop("time")
        timestep = sel[time_dim]
        if isinstance(timestep, int):
            sim_time = self[time_dim][timestep].item()
        else:
            sim_time = timestep

        da = _apply_selection(self[quantity], sel)

        display_quantity = quantity

        if delta:
            t0 = self[time_dim][0].item()
            sel_t0 = sel.copy()
            sel_t0[time_dim] = t0
            da_t0 = _apply_selection(self[quantity], sel_t0)
            da = da - da_t0
            display_quantity = rf"$\Delta$ {quantity}"
            quantity = f"delta_{quantity}"
        del sel[time_dim]
        dims = da.dims

        INT_KEYS = {"species", "metric1", "metric2"}

        def format_value(k):
            return f"{int(da[k].item())}" if k in INT_KEYS else f"{da[k].item():.2f}"

        title_str = "\n" + ", ".join(f"{k}={format_value(k)}" for k, _ in sel.items()) if len(sel) != 0 else ""
        figname_suffix = "_" + "_".join(f"{k}{format_value(k)}" for k, _ in sel.items()) if len(sel) != 0 else ""
        figname = f"{quantity}{figname_suffix}_t{sim_time:.2f}.png"
        figname = figname.replace("species", "sp").replace("fdistribu", "f")

        pcolormesh_dict = {}
        if cartesian_coords:
            da, pcolormesh_dict = self._maybe_convert_cartesian(da, sel)

        return dict(
            data=da,
            sim_time=sim_time,
            display_quantity=display_quantity,
            sel_str=title_str,
            figname=figname,
            dims=dims,
            pcolormesh_dict=pcolormesh_dict,
        )

    def _prepare_dynamic_slice(self, quantity, select_dict, cartesian_coords, delta=False):
        """
        Returns metadata for time evolution:
            - full DataArray with selection
            - first slice
            - time dimension and values
            - ndim including time dimension
        """
        time_name = self[quantity].dims[0]
        time_values = self[time_name].values
        da = _apply_selection(self[quantity], select_dict)

        display_quantity = quantity

        if delta:
            da = da - da.isel({time_name: 0})
            display_quantity = rf"$\Delta$ {quantity}"
            quantity = f"delta_{quantity}"

        INT_KEYS = {"species", "metric1", "metric2"}

        def format_value(k):
            return f"{int(da[k].item())}" if k in INT_KEYS else f"{da[k].item():.2f}"

        title_str = (
            "\n" + ", ".join(f"{k}={format_value(k)}" for k, _ in select_dict.items()) if len(select_dict) != 0 else ""
        )
        figname_suffix = (
            "_" + "_".join(f"{k}{format_value(k)}" for k, _ in select_dict.items()) if len(select_dict) != 0 else ""
        )
        figname = f"{quantity}{figname_suffix}.png"
        figname = figname.replace("species", "sp").replace("fdistribu", "f")
        ndim = da.ndim
        non_time_dims = [d for d in da.dims if d != "time_fdistribu" and d != "time_diags"]

        pcolormesh_dict = {}
        if cartesian_coords:
            da, pcolormesh_dict = self._maybe_convert_cartesian(da, select_dict)
        return dict(
            data=da,
            time_name=time_name,
            time_values=time_values,
            display_quantity=display_quantity,
            sel_str=title_str,
            figname=figname,
            dims=non_time_dims,
            ndim=ndim,
            pcolormesh_dict=pcolormesh_dict,
        )

    def _make_tor2_periodic_cartesian(self, da):
        """
        Extend a DataArray periodically along tor2 for cartesian pcolormesh plots. Used to bypass
        pcolormesh's cell-centred approach by combining periodic datasets and flat or gouraud shading.
        Input :
            var (non-periodic) xarray.DataArray with shape (tor1, tor2) or (time, tor1, tor2)
        Returns a new var_p (periodic) DataArray with shape (tor1, tor2 + 1) or (time, tor1, tor2 + 1).
        """
        R = self["R_coord"]
        Z = self["Z_coord"]

        R0 = R.isel(tor2=0)
        Z0 = Z.isel(tor2=0)
        da0 = da.isel(tor2=0)

        R_p = xr.concat([R, R0], dim="tor2")
        Z_p = xr.concat([Z, Z0], dim="tor2")
        da_p = xr.concat([da, da0], dim="tor2")

        return da_p.assign_coords(
            R=(("tor1", "tor2"), R_p.data),
            Z=(("tor1", "tor2"), Z_p.data),
        )

    def _maybe_convert_cartesian(self, da, select_dict):
        """
        Convert a slice from (tor1, tor2) to cartesian coordinates if possible.
        Resulting array has R/Z coordinates ready to be plotted using xarray.DataArray.plot(...).
        Returns the pcolormesh parameters dict to use the cartesian coordinates.
        """
        if ("tor1" in select_dict) or ("tor2" in select_dict):
            warnings.warn(
                "Current dimension selection doesn't allow for cartesian plots." "Remove tor1 or tor2 component",
                UserWarning,
            )
            return da, {}

        if ("tor1" not in da.dims) or ("tor2" not in da.dims):
            return da, {}

        # Make tor2 periodic to bypass pcolormesh's cell-centred approach
        da_periodic_tor2 = self._make_tor2_periodic_cartesian(da)
        return da_periodic_tor2, {"x": "R", "y": "Z"}

    def _plot_static_1d(self, quantity, meta, figname, ax=None, cmap="RdBu", interpolation="None"):
        da = meta["data"]
        sim_time = meta["sim_time"]
        sel_str = meta["sel_str"]
        display_quantity = meta["display_quantity"]

        own_ax = ax is None
        if own_ax:
            ax = plt.axes()
        da.plot(ax=ax)
        ax.set_title(f"{display_quantity} at {sim_time:.3f}s{sel_str}", pad=10)
        ax.set_ylabel(display_quantity)

        if own_ax:
            ax.figure.savefig(figname)
            plt.close(ax.figure)
            print(f"--> 1D plot saved: {figname}")

    def _plot_static_2d(self, quantity, meta, figname, ax=None, cmap="RdBu", interpolation="None"):
        da = meta["data"]
        sim_time = meta["sim_time"]
        sel_str = meta["sel_str"]
        pcolormesh_dict = meta["pcolormesh_dict"]
        dims = meta["dims"]
        display_quantity = meta["display_quantity"]

        own_ax = ax is None
        if own_ax:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        vmin, vmax = dask.compute(da.min(), da.max())
        min_value = vmin.item()
        max_value = vmax.item()
        if min_value < 0.0:
            max_value = max([abs(min_value), abs(max_value)])
            min_value = -max_value
            cmap: str = "seismic"

        if len(pcolormesh_dict) != 0:
            interp_method = "flat" if interpolation == "None" else "gouraud"
            if interp_method == "flat":
                interp_dict = {"shading": interp_method, "infer_intervals": True}
            else:
                interp_dict = {"shading": interp_method, "infer_intervals": False}
            da.plot.pcolormesh(
                ax=ax,
                **pcolormesh_dict,
                cbar_kwargs={"label": display_quantity, "cmap": cmap},
                cmap=cmap,
                vmin=min_value,
                vmax=max_value,
                **interp_dict,
            )
            ax.set_title(f"{display_quantity} at {sim_time:.3f}s{sel_str}", pad=12)

        else:
            x = da.coords[dims[0]].values
            y = da.coords[dims[1]].values
            pcm = ax.imshow(
                da,
                extent=[x.min(), x.max(), y.min(), y.max()],
                origin="lower",
                aspect="auto",
                cmap=cmap,
                vmin=min_value,
                vmax=max_value,
                interpolation=interpolation,
            )
            fig.colorbar(pcm, ax=ax, label=display_quantity)
            ax.set_xlabel(da.coords[dims[0]].name)
            ax.set_ylabel(da.coords[dims[1]].name)
            ax.set_title(f"{display_quantity} at {sim_time:.3f}s{sel_str}", pad=12)
        if own_ax:
            fig.savefig(figname)
            plt.close(ax.figure)
            print(f"--> 2D Time plot saved: {figname}")

    def _plot_time_1d(self, quantity, meta, figname, ax=None, cmap="RdBu", interpolation="None"):
        da = meta["data"]
        time_values = meta["time_values"]
        sel_str = meta["sel_str"]
        display_quantity = meta["display_quantity"]

        own_ax = ax is None
        if own_ax:
            ax = plt.axes()
        values = da.values
        ax.plot(values, time_values, marker="o")
        ax.set_ylabel("Time (s)")
        ax.set_xlabel(f"{display_quantity}")
        ax.set_title(f"Evolution of {display_quantity}{sel_str}", pad=12)

        if own_ax:
            ax.figure.savefig(figname)
            plt.close(ax.figure)
            print(f"--> 1D Time plot saved: {figname}")

    def _plot_time_2d(self, quantity, meta, figname, ax=None, cmap="RdBu", interpolation="None"):
        da = meta["data"]
        dims = meta["dims"]
        time_values = meta["time_values"]
        sel_str = meta["sel_str"]
        display_quantity = meta["display_quantity"]

        own_ax = ax is None
        if own_ax:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        x = da.coords[dims[0]].values
        try:
            y = da.coords[dims[1]].values
        except Exception:
            y = time_values
        vmin, vmax = dask.compute(da.min(), da.max())
        min_value = vmin.item()
        max_value = vmax.item()
        if min_value < 0.0:
            max_value = max([abs(min_value), abs(max_value)])
            min_value = -max_value
            cmap: str = "seismic"
        pcm = ax.imshow(
            da,
            extent=[x.min(), x.max(), y.min(), y.max()],
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=min_value,
            vmax=max_value,
            interpolation=interpolation,
        )
        fig.colorbar(pcm, ax=ax, label=display_quantity)
        ax.set_xlabel(da.coords[dims[0]].name)
        try:
            # If quantity has no time dependency, it is treated as a dynamic plot ..
            ax.set_ylabel(da.coords[dims[1]].name)
        except Exception:
            ax.set_ylabel("Time (s)")
        ax.set_title(f"Evolution of {display_quantity}{sel_str}", pad=12)
        if own_ax:
            fig.savefig(figname)
            plt.close(ax.figure)
            print(f"--> 2D Time plot saved: {figname}")

    def _plot_time_3d(self, quantity, meta, figname, ax=None, cmap="RdBu", interpolation="None"):
        da = meta["data"]
        dims = meta["dims"]
        time_values = meta["time_values"]
        time_name = meta["time_name"]
        sel_str = meta["sel_str"]
        display_quantity = meta["display_quantity"]
        pcolormesh_dict = meta["pcolormesh_dict"]

        own_ax = ax is None
        if own_ax:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        vmin, vmax = dask.compute(da.min(), da.max())
        min_value = vmin.item()
        max_value = vmax.item()
        if min_value < 0.0:
            max_value = max([abs(min_value), abs(max_value)])
            min_value = -max_value
            cmap: str = "seismic"

        if len(pcolormesh_dict) != 0:
            interp_method = "flat" if interpolation == "None" else "gouraud"
            if interp_method == "flat":
                interp_dict = {"shading": interp_method, "infer_intervals": True}
            else:
                interp_dict = {"shading": interp_method, "infer_intervals": False}
            pcm = da.sel({time_name: time_values[0]}).plot.pcolormesh(
                ax=ax,
                **pcolormesh_dict,
                add_colorbar=True,
                cmap=cmap,
                vmin=min_value,
                vmax=max_value,
                cbar_kwargs={"label": display_quantity, "cmap": cmap},
                **interp_dict,
            )
            title = ax.set_title(f"{display_quantity} at 0.000s{sel_str}", pad=12)

            def update(frame_idx):
                sec = time_values[frame_idx]
                pcm.set_array(da[frame_idx].data.ravel())
                title.set_text(f"{display_quantity} at {sec:.3f}s{sel_str}")
                return pcm, title

        else:
            first_slice = da.sel({time_name: time_values[0]})
            x_vals = first_slice.coords[dims[0]].values
            y_vals = first_slice.coords[dims[1]].values
            extent = [x_vals[0], x_vals[-1], y_vals[0], y_vals[-1]]
            im = ax.imshow(
                first_slice.data,
                origin="lower",
                aspect="auto",
                extent=extent,
                cmap=cmap,
                vmin=min_value,
                vmax=max_value,
                interpolation=interpolation,
            )
            fig.colorbar(im, ax=ax, label=display_quantity)
            title = ax.set_title(f"{display_quantity} at 0.000s{sel_str}", pad=12)
            ax.set_xlabel(first_slice.coords[dims[0]].name)
            ax.set_ylabel(first_slice.coords[dims[1]].name)

            def update(frame_idx):
                sec = time_values[frame_idx]
                im.set_array(da[frame_idx].data)
                title.set_text(f"{display_quantity} at {sec:.3f}s{sel_str}")
                return im, title

        figname = figname.replace("png", "mp4")
        ani = animation.FuncAnimation(fig, update, frames=len(time_values), blit=False)
        ani.save(figname, writer="ffmpeg", extra_args=["-vcodec", "mpeg4"])
        plt.close(ax.figure)
        print(f"--> Animation saved: {figname}")

    _PLOTTERS_STATIC = {
        1: _plot_static_1d,
        2: _plot_static_2d,
    }
    _PLOTTERS_DYNAMIC = {
        1: _plot_time_1d,
        2: _plot_time_2d,
        3: _plot_time_3d,
    }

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
                timesteps.extend(round(value, 3) for value in self[td].values.tolist())

            shape = da.shape
            print(f"/{key:<35} Variable {dims_str} Shape {shape} Timesteps {timesteps}")

    # ---------- Class Methods ----------

    def plot_slice(
        self,
        quantity: str,
        *,
        str_select: str = "",
        figname: Optional[str] = None,
        ax: Optional[Any] = None,
        cartesian_coords: bool = False,
        cmap: str = "hot",
        interpolation: str = "None",
        delta: bool = False,
    ):
        """
        Plot a slice of the dataset for a given quantity.
        Can produce static 1D/2D plots or time-evolution plots/animations.
        """
        str_select = str_select.replace(" ", "")
        dict_select = parse_str_select(str_select) if str_select else {}
        timestep_locked = "time" in dict_select

        if timestep_locked:
            meta = self._prepare_static_slice(quantity, dict_select, cartesian_coords, delta=delta)
            if figname is None:
                figname = meta["figname"]
            ndim = meta["data"].ndim
            try:
                return self._PLOTTERS_STATIC[ndim](
                    self, quantity, meta, figname, ax=ax, cmap=cmap, interpolation=interpolation
                )
            except KeyError as e:
                max_allowed = max(self._PLOTTERS_STATIC.keys())
                error_msg = (
                    f"Static plots only support up to {max_allowed} dimensions, "
                    f"but the requested slice has {ndim} dimensions (dims: {meta['dims']}). "
                    f"Please provide more constraints in '--select' parser arg to reduce the dimensionality."
                )
                raise KeyError(error_msg) from e

        else:
            meta = self._prepare_dynamic_slice(quantity, dict_select, cartesian_coords, delta=delta)
            if figname is None:
                figname = meta["figname"]
            ndim = meta["data"].ndim
            try:
                return self._PLOTTERS_DYNAMIC[ndim](
                    self, quantity, meta, figname, ax=ax, cmap=cmap, interpolation=interpolation
                )
            except KeyError as e:
                max_allowed = max(self._PLOTTERS_DYNAMIC.keys())
                error_msg = (
                    f"Dynamic/animated plots only support up to {max_allowed} dimensions (including time), "
                    f"but the requested slice has {ndim} dimensions (dims: {meta['dims']} + time). "
                    f"Please provide more constraints in '--select' parser arg to reduce the dimensionality."
                )
                raise KeyError(error_msg) from e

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
        R_coord = self["R_coord"]
        Z_coord = self["Z_coord"]
        tor1 = self["tor1"]
        tor2 = self["tor2"]
        tor3 = self["tor3"]

        phi_values = np.broadcast_to(tor3.values.reshape((1, 1, -1)), R_coord.shape)
        phi = xr.DataArray(
            phi_values,
            dims=("tor1", "tor2", "tor3"),
            coords={"tor1": tor1.values, "tor2": tor2.values, "tor3": tor3.values},
        )

        phi = phi.broadcast_like(R_coord)
        x = R_coord * np.cos(phi)
        y = -R_coord * np.sin(phi)

        return x, y, Z_coord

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

    def plot_poloidalCS(self, timestep: int = 0, figname: str = "poloidal_CS_profiles.png", interpolation="spline16"):
        """
        Plot poloidal cross-section profiles for the field data. Similar behaviour to original method.
        """
        other_quantities = ["Upar", "density", "temperature"]

        _, axs = plt.subplots(2, 3, figsize=(15, 8))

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
        self.plot_slice(
            "electrostatic_potential",
            str_select="time=-1",
            ax=axs[0][2],
            cartesian_coords=True,
            interpolation=interpolation,
        )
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
            axs[0].set_title(f"{dir1}/{quantity}, time {sim_time1:.3f}", pad=12)
            ds2.plot.pcolormesh(ax=axs[1], x="R", y="Z", cmap=cmap, add_colorbar=True, cbar_kwargs={"label": quantity})
            axs[1].set_title(f"{dir2}/{quantity}, time {sim_time2:.3f}", pad=12)
            diff_select.plot.pcolormesh(
                ax=axs[2], x="R", y="Z", cmap=cmap, add_colorbar=True, cbar_kwargs={"label": f"{quantity} (diff)"}
            )
            axs[2].set_title("Difference", pad=12)
        else:
            ds1.plot(ax=axs[0], cmap=cmap, cbar_kwargs={"label": quantity})
            axs[0].set_title(f"{dir1}/{quantity}, time {sim_time1:.3f}", pad=12)
            ds2.plot(ax=axs[1], cmap=cmap, cbar_kwargs={"label": quantity})
            axs[1].set_title(f"{dir2}/{quantity}, time {sim_time2:.3f}", pad=12)
            diff_select.plot(ax=axs[2], cmap=cmap, cbar_kwargs={"label": f"{quantity} (diff)"})
            axs[2].set_title("Difference", pad=12)

        if figname is None:
            figname = f"compare_slice_{quantity}_{str_select_OK}_t{sim_time1:.3f}_vs_t{sim_time2:.3f}.png"

        if not usr_ax:
            plt.savefig(figname)
            print("--> Figure saved in: {}".format(figname))


# ------------ Helper Functions ------------


def _apply_selection(da: xr.DataArray, select_dims) -> xr.DataArray:
    """Apply selection with int -> isel, float -> sel (nearest)."""
    invalid_dims = set(select_dims) - set(da.dims)
    for d in invalid_dims:
        del select_dims[d]
    isel_dict = {d: v for d, v in select_dims.items() if isinstance(v, int)}
    sel_dict = {d: v for d, v in select_dims.items() if isinstance(v, float)}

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
