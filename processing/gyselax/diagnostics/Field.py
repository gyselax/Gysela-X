# Remove file locking for faster file access
import fnmatch
import glob
import os
import threading
import warnings
from typing import Any

import dask
import dask.array as dsa
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
import xarray as xr
from matplotlib import animation

from gyselax.initialisation.init_distribution_function import MPI_DISTRIBUTED_DIMS
from gyselax.utils.output_layout import DIAGNOSTICS_DIR, FDISTRIBU_DIR

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

# Reads through netCDF4/HDF5 are serialised with the lock xarray uses for them
try:
    from xarray.backends.netCDF4_ import NETCDF4_PYTHON_LOCK as _NETCDF4_LOCK
except ImportError:
    _NETCDF4_LOCK = threading.Lock()

TIME_DIAG = "time_diag"
TIME_FDISTRIBU = "time_fdistribu"

_FILE_PATTERNS = {
    "static": "GyselaX_initconfig.nc",
    TIME_DIAG: f"{DIAGNOSTICS_DIR}/GyselaX_d*.nc",
    TIME_FDISTRIBU: f"{FDISTRIBU_DIR}/GyselaX_fdistribu_d*.nc",
}

# Distribution functions saved as one file per MPI process: GyselaX_fdistribu_d<N>_r<rank>.nc
_RANK_FILE_PATTERN = "_r[0-9][0-9][0-9][0-9][0-9].nc"

# Relative tolerance below which coordinates are considered equal up to rounding
_COORD_RTOL = 1e-12

# Maximum size of the dask chunks of the distribution function
_FDISTRIBU_CHUNK_BYTES = 128 * 1024**2

_BOOKKEEPING_NAME_MARKERS = ("iter", "nb")
_BOOKKEEPING_NAMES = {"id_run"}

_DEFAULT_CHUNKS_BY_FAMILY: dict[str, dict[str, Any]] = {
    TIME_DIAG: {
        TIME_DIAG: 1,
        "species": "auto",
        "tor1": "auto",
        "tor2": "auto",
        "tor3": "auto",
    },
    TIME_FDISTRIBU: {
        TIME_FDISTRIBU: 1,
        "species": "auto",
        "tor1": "auto",
        "tor2": "auto",
        "tor3": "auto",
        "vpar": "auto",
        "mu": "auto",
    },
}


def _preprocess_time_family(ds: xr.Dataset, time_var: str) -> xr.Dataset:
    """
    Per-file preprocessing applied before concatenation along `time_var`.
    """
    if time_var not in ds.variables:
        return ds
    t = float(ds[time_var].values)
    ds = ds.drop_vars(time_var)
    ds = ds.expand_dims({time_var: [t]})
    return ds


def _snap_to_static_coords(ds: xr.Dataset, static_coords: dict[str, np.ndarray]) -> xr.Dataset:
    """
    Replace the coordinates of the dimensions distributed over MPI processes by the nearest values of
    the static dataset when they only differ by rounding, as the simulation recomputes uniform grids.
    """
    for dim, static_values in static_coords.items():
        if dim in ds.coords:
            ds = ds.assign_coords({dim: _snap_values(ds[dim].values, static_values)})
    return ds


def _snap_values(values: np.ndarray, static_values: np.ndarray) -> np.ndarray:
    """The nearest values of static_values when values only differ from them by rounding, values otherwise."""
    nearest = static_values[np.abs(values[:, None] - static_values[None, :]).argmin(axis=1)]
    tolerance = _COORD_RTOL * max(1.0, float(np.max(np.abs(static_values))))
    return nearest if np.all(np.abs(nearest - values) <= tolerance) else values


class _LazyNetCDFVariable:
    """Array-like access to a variable of a netCDF file, which is opened only when values are read."""

    def __init__(self, path: str, name: str, shape: tuple[int, ...], dtype: np.dtype):
        self.path = path
        self.name = name
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.ndim = len(self.shape)

    def __getitem__(self, key):
        with _NETCDF4_LOCK, netCDF4.Dataset(self.path) as nc:
            nc.set_auto_mask(False)
            return np.asarray(nc[self.name][key])


def _fdistribu_chunks(path: str, time_var: str) -> dict[str, int] | None:
    """
    Dask chunks reading contiguous blocks of the distribution function stored in path: the trailing
    dimensions are kept whole and the leading ones are split, within _FDISTRIBU_CHUNK_BYTES per chunk.
    Slices of a contiguous file are then read in a few large pieces, whatever the dimension order.

    Returns None when the file has no distribution function.
    """
    with netCDF4.Dataset(path) as nc:
        if "fdistribu" not in nc.variables:
            return None
        var = nc["fdistribu"]
        dims, shape, itemsize = var.dimensions, var.shape, var.dtype.itemsize
    chunks = {time_var: 1}
    block_bytes = itemsize
    for dim, size in reversed(list(zip(dims, shape))):
        chunks[dim] = max(1, min(size, _FDISTRIBU_CHUNK_BYTES // block_bytes))
        block_bytes *= chunks[dim]
    return chunks


def _open_rank_files(rank_files: list[str], time_var: str, static_coords: dict[str, np.ndarray]) -> xr.Dataset:
    """
    Lazily stitch together a distribution function saved as one file per MPI process.

    All the snapshots are decomposed as the first one: the files of the first snapshot give the block
    of the global grid held by each MPI process, and only the file of process 0 of every snapshot is
    opened, to read its time and scalars.
    """
    snapshots: dict[str, list[str]] = {}
    for path in rank_files:
        snapshots.setdefault(path[: -len("_r00000.nc")], []).append(path)
    prefixes = sorted(snapshots)
    nranks = len(snapshots[prefixes[0]])
    for prefix in prefixes:
        if len(snapshots[prefix]) != nranks:
            raise ValueError(f"{prefix}: {len(snapshots[prefix])} files per MPI process, {nranks} for {prefixes[0]}.")

    # Block of the global grid held by each MPI process, from the first snapshot
    local_coords = []
    for path in snapshots[prefixes[0]]:
        with netCDF4.Dataset(path) as nc:
            var = nc["fdistribu"]
            dims, dtype = var.dimensions, var.dtype
            coords = {d: np.asarray(nc[d][:]) for d in dims}
        local_coords.append(
            {d: _snap_values(v, static_coords[d]) if d in static_coords else v for d, v in coords.items()}
        )
    global_coords = {d: np.unique(np.concatenate([c[d] for c in local_coords])) for d in dims}
    starts = [{d: int(np.searchsorted(global_coords[d], c[d][0])) for d in dims} for c in local_coords]
    split_dims = [d for d in dims if len(local_coords[0][d]) < len(global_coords[d])]
    grid = {d: sorted({start[d] for start in starts}) for d in split_dims}

    file_chunks = _fdistribu_chunks(snapshots[prefixes[0]][0], time_var)

    def _stitch(paths):
        blocks = {}
        for path, coords, start in zip(paths, local_coords, starts):
            shape = tuple(len(coords[d]) for d in dims)
            chunks = tuple(min(file_chunks[d], n) for d, n in zip(dims, shape))
            array = dsa.from_array(
                _LazyNetCDFVariable(path, "fdistribu", shape, dtype),
                chunks=chunks,
                name=f"fdistribu-{dask.base.tokenize(path)}",
                meta=np.empty((0,) * len(shape), dtype=dtype),
            )
            blocks[tuple(grid[d].index(start[d]) for d in split_dims)] = array

        def _concatenate(level, index):
            if level == len(split_dims):
                return blocks[index]
            parts = [_concatenate(level + 1, index + (i,)) for i in range(len(grid[split_dims[level]]))]
            return dsa.concatenate(parts, axis=dims.index(split_dims[level]))

        return _concatenate(0, ())

    # Time and scalars of every snapshot, from the file of process 0
    scalars = []
    for prefix in prefixes:
        with netCDF4.Dataset(snapshots[prefix][0]) as nc:
            nc.set_auto_mask(False)
            scalars.append({name: var[...].item() for name, var in nc.variables.items() if var.ndim == 0})
    # iter_fdistribu is lost because it is only written during initialisation
    common_scalars = set.intersection(*(set(values) for values in scalars)) - {time_var}

    data_vars = {"fdistribu": ((time_var, *dims), dsa.stack([_stitch(snapshots[p]) for p in prefixes], axis=0))}
    for name in sorted(common_scalars):
        data_vars[name] = ((time_var,), np.array([values[name] for values in scalars]))
    coords = {time_var: np.array([values[time_var] for values in scalars]), **global_coords}
    return xr.Dataset(data_vars, coords=coords)


def _open_time_family(data_dir: str, time_var: str, static_coords: dict[str, np.ndarray]) -> xr.Dataset | None:
    """
    Open every file belonging to one time family (time_diag or
    time_fdistribu) as a dask-backed Dataset concatenated along
    `time_var`.

    Returns None if no files of this family are present.
    """
    pattern = os.path.join(data_dir, _FILE_PATTERNS[time_var])
    file_list = sorted(glob.glob(pattern))
    if not file_list:
        return None

    rank_files = [f for f in file_list if fnmatch.fnmatch(f, f"*{_RANK_FILE_PATTERN}")]
    if rank_files:
        if len(rank_files) != len(file_list):
            raise ValueError(f"{data_dir!r} mixes single files and files per MPI process matching {pattern!r}.")
        return _open_rank_files(rank_files, time_var, static_coords)

    chunks = _DEFAULT_CHUNKS_BY_FAMILY[time_var]
    if time_var == TIME_FDISTRIBU:
        chunks = _fdistribu_chunks(file_list[0], time_var) or chunks

    ds = xr.open_mfdataset(
        file_list,
        engine="netcdf4",
        preprocess=lambda d: _snap_to_static_coords(_preprocess_time_family(d, time_var), static_coords),
        combine="nested",
        concat_dim=time_var,
        data_vars="minimal",
        coords="minimal",
        compat="override",
        mask_and_scale=False,
        parallel=False,
        chunks=chunks,
    )
    return ds


def _open_static(data_dir: str) -> xr.Dataset:
    """
    Open GyselaX_initconfig.nc.
    """
    path = os.path.join(data_dir, _FILE_PATTERNS["static"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"Expected static config file not found: {path!r}")
    return xr.open_dataset(path, engine="netcdf4", mask_and_scale=False, chunks={})


def load_simulation_dataset(data_dir: str) -> xr.Dataset:
    """
    Build the combined Gysela dataset for one simulation directory.

    The distribution function can be saved in a shared file or as one file per MPI
    process; the files are opened lazily and stitched together.
    """
    ds_static = _open_static(data_dir)
    pieces = [ds_static]
    static_coords = {dim: ds_static[dim].values for dim in MPI_DISTRIBUTED_DIMS if dim in ds_static.coords}

    found_any_time_family = False
    for time_var in (TIME_DIAG, TIME_FDISTRIBU):
        ds = _open_time_family(data_dir, time_var, static_coords)
        if ds is not None:
            pieces.append(ds)
            found_any_time_family = True

    if not found_any_time_family:
        raise FileNotFoundError(
            f"No {_FILE_PATTERNS[TIME_DIAG]!r} or {_FILE_PATTERNS[TIME_FDISTRIBU]!r} "
            f"files were found in {data_dir!r}."
        )

    return xr.merge(pieces, compat="override", join="outer")


class Field:
    """
    Gysela diagnostics : uses xr.Dataset.

    Usage examples can be found in Phi.py and test.py.
    """

    def __init__(self, data_dir: str):
        self.data_dir = data_dir if data_dir.endswith("/") else data_dir + "/"
        self.ds: xr.Dataset = load_simulation_dataset(self.data_dir)

        self._spatial_dim_cache: int | None = None
        self._time_dep_keys_cache: list[str] | None = None
        self._keys_summary_cache: str | None = None
        self._time_coord_cache: dict[str, np.ndarray] = {}

    def __getitem__(self, key):
        return self.ds[key]

    def __getattr__(self, name):
        return getattr(self.ds, name)

    def __contains__(self, key):
        return key in self.ds

    def __repr__(self):
        return f"Field(data_dir={self.data_dir!r})\n{self.ds!r}"

    def __len__(self):
        return len(self.ds.data_vars)

    @property
    def data_vars(self):
        """Return the data variables of the Dataset."""
        return self.ds.data_vars

    @property
    def coords(self):
        """Return the coordinates of the Dataset."""
        return self.ds.coords

    @property
    def dims(self):
        """Return the dimension sizes of the Dataset."""
        return self.ds.sizes

    @property
    def attrs(self):
        """Return the attributes of the Dataset."""
        return self.ds.attrs

    def keys(self):
        """Return the keys of the Dataset."""
        return self.ds.keys()

    # ---------- Helper Utilities ----------

    @property
    def spatial_dim(self) -> int:
        """Return the spatial dimension of the simulation (2 or 3)."""
        if self._spatial_dim_cache is None:
            self._spatial_dim_cache = 3 if "tor3" in self.ds.dims else 2
        return self._spatial_dim_cache

    @property
    def time_dep_keys(self) -> list[str]:
        """
        Names of physical time-dependent variables.
        """
        if self._time_dep_keys_cache is None:
            self._time_dep_keys_cache = [
                k
                for k, v in self.ds.data_vars.items()
                if (
                    v.dims
                    and v.dims[0] in (TIME_DIAG, TIME_FDISTRIBU)
                    and k not in _BOOKKEEPING_NAMES
                    and not any(marker in k for marker in _BOOKKEEPING_NAME_MARKERS)
                )
            ]
        return self._time_dep_keys_cache

    def time_coord_values(self, time_dim: str) -> np.ndarray:
        """Return the cached coordinate values for time_dim."""
        if time_dim not in self._time_coord_cache:
            self._time_coord_cache[time_dim] = self.ds[time_dim].values
        return self._time_coord_cache[time_dim]

    def time_dim_of(self, quantity: str) -> str:
        """
        The time dimension (time_diag or time_fdistribu) that
        `quantity` is indexed along.
        """
        dims = self.ds[quantity].dims
        if not dims or dims[0] not in (TIME_DIAG, TIME_FDISTRIBU):
            raise ValueError(f"{quantity!r} is time independent; it has no time dimension.")
        return dims[0]

    def keys_summary(self) -> str:
        """
        Build (and cache) a summary of available time-independent
        and time-dependent variables, including their dimensions,
        shapes, and the timesteps available for each time family.
        """
        if self._keys_summary_cache is not None:
            return self._keys_summary_cache

        lines = []
        time_dims = [d for d in self.ds.dims if d.startswith("time")]

        lines.append("\nTime independent keys available:")
        for key, da in self.ds.data_vars.items():
            if any(td in da.dims for td in time_dims):
                continue
            dims_str = "{SCALAR}" if len(da.dims) == 0 else "{" + ", ".join(da.dims) + "}"
            lines.append(f"/{key:<35} Variable {dims_str} Shape {da.shape}")

        lines.append("\nTime dependent quantities available:")
        timesteps_by_time_dim = {td: [round(v, 3) for v in self.time_coord_values(td).tolist()] for td in time_dims}

        for key, da in self.ds.data_vars.items():
            if key in _BOOKKEEPING_NAMES or any(marker in key for marker in _BOOKKEEPING_NAME_MARKERS):
                continue
            time_in_da = [td for td in time_dims if td in da.dims]
            if not time_in_da:
                continue

            other_dims = [d for d in da.dims if d not in time_in_da]
            dims_str = "{time, " + ", ".join(other_dims) + "}" if other_dims else "{time}"
            timesteps = [t for td in time_in_da for t in timesteps_by_time_dim[td]]
            lines.append(f"/{key:<35} Variable {dims_str} Shape {da.shape} Timesteps {timesteps}")

        self._keys_summary_cache = "\n".join(lines)
        return self._keys_summary_cache

    def _keys(self) -> None:
        print(self.keys_summary())

    def _prepare_static_slice(self, quantity, select_dict, cartesian_coords, delta=False):
        """
        Returns a metadata dictionary describing a fully prepared static slice:
            - selected DataArray with associated coords
            - simulation time
            - selection string for title
            - ndims, dims
        """
        time_dim = self.time_dim_of(quantity)
        sel = {k: v for k, v in select_dict.items() if k != "time"}
        timestep = select_dict["time"]
        sel[time_dim] = timestep
        if isinstance(timestep, int):
            sim_time = self.ds[time_dim][timestep].item()
        else:
            sim_time = timestep
        print(f"timestep {timestep} | sim_time {sim_time}")

        da = _apply_selection(self.ds[quantity], sel)
        display_quantity = quantity

        if delta:
            t0 = self.ds[time_dim][0].item()
            sel_t0 = sel.copy()
            sel_t0[time_dim] = t0
            da_t0 = _apply_selection(self.ds[quantity], sel_t0)
            da = da - da_t0
            display_quantity = rf"$\Delta$ {quantity}"
            quantity = f"delta_{quantity}"
        del sel[time_dim]
        dims = da.dims

        INT_KEYS = {"species", "metric1", "metric2"}

        def format_value(k):
            return f"{int(da[k].item())}" if k in INT_KEYS else f"{da[k].item():.2f}"

        title_str = "\n" + ", ".join(f"{k}={format_value(k)}" for k in sel) if sel else ""
        figname_suffix = "_" + "_".join(f"{k}{format_value(k)}" for k in sel) if sel else ""
        figname = f"{quantity}{figname_suffix}_t{sim_time:.2f}.png"
        figname = figname.replace("species", "sp").replace("fdistribu", "f")

        pcolormesh_dict = {}
        if cartesian_coords:
            da, pcolormesh_dict = self._maybe_convert_cartesian(da, sel)

        return {
            "data": da,
            "sim_time": sim_time,
            "display_quantity": display_quantity,
            "sel_str": title_str,
            "figname": figname,
            "dims": dims,
            "pcolormesh_dict": pcolormesh_dict,
        }

    def _prepare_dynamic_slice(self, quantity, select_dict, cartesian_coords, delta=False):
        """
        Returns metadata for time evolution:
            - full DataArray with selection
            - first slice
            - time dimension and values
            - ndim including time dimension
        """
        time_name = self.time_dim_of(quantity)
        time_values = self.time_coord_values(time_name)
        da = _apply_selection(self.ds[quantity], select_dict)

        display_quantity = quantity
        if delta:
            da = da - da.isel({time_name: 0})
            display_quantity = rf"$\Delta$ {quantity}"
            quantity = f"delta_{quantity}"

        INT_KEYS = {"species", "metric1", "metric2"}

        def format_value(k):
            return f"{int(da[k].item())}" if k in INT_KEYS else f"{da[k].item():.2f}"

        title_str = "\n" + ", ".join(f"{k}={format_value(k)}" for k in select_dict) if select_dict else ""
        figname_suffix = "_" + "_".join(f"{k}{format_value(k)}" for k in select_dict) if select_dict else ""
        figname = f"{quantity}{figname_suffix}.png"
        figname = figname.replace("species", "sp").replace("fdistribu", "f")
        ndim = da.ndim
        non_time_dims = [d for d in da.dims if d not in (TIME_DIAG, TIME_FDISTRIBU)]

        pcolormesh_dict = {}
        if cartesian_coords:
            da, pcolormesh_dict = self._maybe_convert_cartesian(da, select_dict)

        return {
            "data": da,
            "time_name": time_name,
            "time_values": time_values,
            "display_quantity": display_quantity,
            "sel_str": title_str,
            "figname": figname,
            "dims": non_time_dims,
            "ndim": ndim,
            "pcolormesh_dict": pcolormesh_dict,
        }

    def _make_tor2_periodic_cartesian(self, da):
        """
        Extend a DataArray periodically along tor2 for cartesian pcolormesh plots. Used to bypass
        pcolormesh's cell-centred approach by combining periodic datasets and flat or gouraud shading.
        Input :
            var (non-periodic) xarray.DataArray with shape (tor1, tor2) or (time, tor1, tor2)
        Returns a new var_p (periodic) DataArray with shape (tor1, tor2 + 1) or (time, tor1, tor2 + 1).
        """
        R = self.ds["R_coord"]
        Z = self.ds["Z_coord"]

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
                "Current dimension selection doesn't allow for cartesian plots. "
                "Remove tor1 or tor2 from the selection.",
                UserWarning,
            )
            return da, {}

        if ("tor1" not in da.dims) or ("tor2" not in da.dims):
            return da, {}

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
        da.plot(ax=ax, marker="+")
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

        vmin, vmax, da_loaded = dask.compute(da.min(), da.max(), da)
        min_value = vmin.item()
        max_value = vmax.item()
        if min_value < 0.0:
            max_value = max(abs(min_value), abs(max_value))
            min_value = -max_value
            cmap = "seismic"

        if pcolormesh_dict:
            interp_method = "flat" if interpolation == "None" else "gouraud"
            interp_dict = (
                {"shading": "flat", "infer_intervals": True}
                if interp_method == "flat"
                else {"shading": "gouraud", "infer_intervals": False}
            )
            da_loaded.plot.pcolormesh(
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
            x = da_loaded.coords[dims[0]].values
            y = da_loaded.coords[dims[1]].values
            pcm = ax.imshow(
                da_loaded,
                extent=[x.min(), x.max(), y.min(), y.max()],
                origin="lower",
                aspect="auto",
                cmap=cmap,
                vmin=min_value,
                vmax=max_value,
                interpolation=interpolation,
            )
            fig.colorbar(pcm, ax=ax, label=display_quantity)
            ax.set_xlabel(da_loaded.coords[dims[0]].name)
            ax.set_ylabel(da_loaded.coords[dims[1]].name)
            ax.set_title(f"{display_quantity} at {sim_time:.3f}s{sel_str}", pad=12)

        if own_ax:
            fig.savefig(figname)
            plt.close(ax.figure)
            print(f"--> 2D plot saved: {figname}")

    def _plot_time_1d(self, quantity, meta, figname, ax=None, cmap="RdBu", interpolation="None"):
        da = meta["data"]
        time_values = meta["time_values"]
        sel_str = meta["sel_str"]
        display_quantity = meta["display_quantity"]

        own_ax = ax is None
        if own_ax:
            ax = plt.axes()
        ax.plot(da.values, time_values, marker="+")
        ax.set_ylabel("Time (s)")
        ax.set_xlabel(display_quantity)
        ax.set_title(f"Evolution of {display_quantity}{sel_str}", pad=12)

        if own_ax:
            ax.figure.savefig(figname)
            plt.close(ax.figure)
            print(f"--> 1D time plot saved: {figname}")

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
        except (KeyError, IndexError):
            y = time_values

        vmin, vmax, da_loaded = dask.compute(da.min(), da.max(), da)
        min_value = vmin.item()
        max_value = vmax.item()
        if min_value < 0.0:
            max_value = max(abs(min_value), abs(max_value))
            min_value = -max_value
            cmap = "seismic"

        pcm = ax.imshow(
            da_loaded,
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
            ax.set_ylabel(da.coords[dims[1]].name)
        except (KeyError, IndexError):
            ax.set_ylabel("Time (s)")
        ax.set_title(f"Evolution of {display_quantity}{sel_str}", pad=12)

        if own_ax:
            fig.savefig(figname)
            plt.close(ax.figure)
            print(f"--> 2D time plot saved: {figname}")

    def _plot_time_3d(self, quantity, meta, figname, ax=None, cmap="RdBu", interpolation="None"):
        """
        Animate a 2D slice over time. The slice is read once for all the frames.
        """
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

        da = da.compute()
        min_value = float(np.nanmin(da.values))
        max_value = float(np.nanmax(da.values))
        if min_value < 0.0:
            max_value = max(abs(min_value), abs(max_value))
            min_value = -max_value
            cmap = "seismic"

        def _get_frame(frame_idx):
            return da.isel({time_name: frame_idx}).values

        if pcolormesh_dict:
            interp_method = "flat" if interpolation == "None" else "gouraud"
            interp_dict = (
                {"shading": "flat", "infer_intervals": True}
                if interp_method == "flat"
                else {"shading": "gouraud", "infer_intervals": False}
            )
            first_frame = da.isel({time_name: 0})
            pcm = first_frame.plot.pcolormesh(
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
                frame_data = _get_frame(frame_idx)
                pcm.set_array(np.asarray(frame_data))
                title.set_text(f"{display_quantity} at {sec:.3f}s{sel_str}")
                return pcm, title

        else:
            first_slice = da.isel({time_name: 0})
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
                frame_data = _get_frame(frame_idx)
                im.set_array(np.asarray(frame_data))
                title.set_text(f"{display_quantity} at {sec:.3f}s{sel_str}")
                return im, title

        figname = figname.replace(".png", ".mp4")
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

    # ---------- Class Methods ----------

    def plot_slice(
        self,
        quantity: str,
        *,
        str_select: str = "",
        figname: str | None = None,
        output_dir: str | None = None,
        ax: Any | None = None,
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
        output_dir = output_dir or ""

        if timestep_locked:
            meta = self._prepare_static_slice(quantity, dict_select, cartesian_coords, delta=delta)
            if figname is None:
                figname = os.path.join(output_dir, meta["figname"])
            else:
                figname = os.path.join(output_dir, figname)
            ndim = meta["data"].ndim
            plotter = self._PLOTTERS_STATIC.get(ndim)
            if plotter is None:
                max_allowed = max(self._PLOTTERS_STATIC.keys())
                raise KeyError(
                    f"Static plots only support up to {max_allowed} dimensions, "
                    f"but the requested slice has {ndim} dimensions (dims: {meta['dims']}). "
                    f"Add more constraints to 'str_select' to reduce the dimensionality."
                )
            return plotter(self, quantity, meta, figname, ax=ax, cmap=cmap, interpolation=interpolation)

        meta = self._prepare_dynamic_slice(quantity, dict_select, cartesian_coords, delta=delta)
        if figname is None:
            figname = os.path.join(output_dir, meta["figname"])
        else:
            figname = os.path.join(output_dir, figname)
        ndim = meta["data"].ndim
        plotter = self._PLOTTERS_DYNAMIC.get(ndim)
        if plotter is None:
            max_allowed = max(self._PLOTTERS_DYNAMIC.keys())
            raise KeyError(
                f"Dynamic/animated plots only support up to {max_allowed} dimensions (including time), "
                f"but the requested slice has {ndim} dimensions (dims: {meta['dims']} + time). "
                f"Add more constraints to 'str_select' to reduce the dimensionality."
            )
        return plotter(self, quantity, meta, figname, ax=ax, cmap=cmap, interpolation=interpolation)

    def export_dataset(self, quantity: str, str_select: str | None = None, filename: str | None = None):
        """
        Export a subset (or whole) dataset to a NetCDF4/HDF5 file using xarray's to_netcdf.
        """
        str_select = (str_select or "").replace(" ", "")
        dict_select = parse_str_select(str_select) if str_select else {}
        str_select_ok = "_".join(f"{k}eq{v}" for k, v in dict_select.items())

        if filename is None:
            filename = f"exported_dataset_{quantity}_{str_select_ok}.nc"

        time_name = self.time_dim_of(quantity)
        dict_select[time_name] = dict_select.pop("time", None)
        dataset = _apply_selection(self.ds[quantity], dict_select).to_dataset(name=quantity)
        dataset.to_netcdf(filename, mode="w")
        print(f"--> Dataset exported to {filename}")

    def map_to_cartesian(self):
        """
        Convert toroidal coordinates (R, Z, tor1, tor2, tor3) into
        Cartesian coordinates (x, y, z), each with dimensions (tor1, tor2, tor3).
        """
        if self.spatial_dim != 3:
            raise ValueError(f"Expected 3D data, but got {self.spatial_dim}D data")

        phi = self.ds["tor3"]
        R_coord, Z_coord, phi = xr.broadcast(self.ds["R_coord"], self.ds["Z_coord"], phi)
        dims = ("tor1", "tor2", "tor3")
        x = (R_coord * np.cos(phi)).transpose(*dims)
        y = (-R_coord * np.sin(phi)).transpose(*dims)
        return x, y, Z_coord.transpose(*dims)

    def export_to_vtk(self, quantity: str, filename: str | None = None, timestep: int = 0):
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

        dict_select = {"species": 0, "vpar": 0, "mu": 0}
        time_name = self.time_dim_of(quantity)
        dict_select[time_name] = timestep
        ds = _apply_selection(self.ds[quantity], dict_select).transpose("tor1", "tor2", "tor3")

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
        points.SetData(numpy_support.numpy_to_vtk(np.column_stack([x_vtk, y_vtk, z_vtk]), deep=True))
        structured_grid.SetPoints(points)

        vtk_data = numpy_support.numpy_to_vtk(data_vtk, deep=True, array_type=vtk.VTK_FLOAT)
        vtk_data.SetName(ds.name if ds.name else quantity)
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
        other_quantities = ["parallel_momentum", "density", "temperature"]

        _, axs = plt.subplots(2, 3, figsize=(15, 8))

        try:
            safety_factor = self.ds["safety_factor_tor1"]
            pressure_tor1 = self.ds["pressure_tor1"]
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
            time_name = self.time_dim_of(quantity)
            data_ds = self.ds[quantity].isel({time_name: timestep})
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

        potential_select = "time=-1,tor3=0" if "tor3" in self.ds["electrostatic_potential"].dims else "time=-1"
        self.plot_slice(
            "electrostatic_potential",
            str_select=potential_select,
            ax=axs[0][2],
            cartesian_coords=True,
            interpolation=interpolation,
        )
        plt.tight_layout()
        plt.savefig(figname)
        print(f"--> Figure saved: {figname}")

    @staticmethod
    def compare_slice(
        str_select,
        dir1,
        *,
        dir2=None,
        quantity=None,
        timestep_1=None,
        timestep_2=None,
        figname=None,
        axs=None,
        cmap="hot",
        cartesian_coords=False,
        delta=False,
    ):
        """
                Compare a quantity between two datasets (or two timesteps of the same dataset).
                Produces side-by-side plots and their difference.
                If `delta` is True, each side is first replaced by its own variation with
        +       respect to its initial timestep (current - initial) before being compared.
        """
        field1 = Field(dir1)
        field2 = Field(dir2) if dir2 is not None else field1
        dir2 = dir2 if dir2 is not None else dir1

        quantity = quantity or _prompt_for_quantity(field1, field2)

        str_select = str_select.replace(" ", "")
        dict_select = parse_str_select(str_select) if str_select else {}
        str_select_ok = "_".join(f"{k}eq{v}" for k, v in dict_select.items())

        timestep_1 = dict_select.pop("time1", timestep_1)
        timestep_2 = dict_select.pop("time2", timestep_2)
        timestep_both = dict_select.pop("time", None)

        time_name = field1.time_dim_of(quantity)
        n_timesteps_1 = len(field1.time_coord_values(time_name)) - 1
        n_timesteps_2 = len(field2.time_coord_values(time_name)) - 1
        final_t_1 = field1.time_coord_values(time_name)[n_timesteps_1]
        final_t_2 = field2.time_coord_values(time_name)[n_timesteps_2]

        # Case timestep int
        if (timestep_both is not None) and isinstance(timestep_both, int):
            assert timestep_both <= min(n_timesteps_1, n_timesteps_2)
            timestep_1 = timestep_2 = timestep_both
        # Case timestep float
        elif (timestep_both is not None) and isinstance(timestep_both, float):
            print(f"timestep_both : {timestep_both}")
            print(f"final_t1 : {final_t_1}")
            print(f"final_t_2 : {final_t_2}")
            assert timestep_both <= min(final_t_1, final_t_2)
            timestep_1 = timestep_2 = timestep_both

        if timestep_1 is None:
            timestep_1 = _prompt_for_timestep(quantity, dir1, n_timesteps_1)
        if timestep_2 is None:
            timestep_2 = _prompt_for_timestep(quantity, dir2, n_timesteps_2)

        ds1_full = _apply_selection(field1.ds[quantity], dict_select)
        ds2_full = _apply_selection(field2.ds[quantity], dict_select)
        ds1 = (
            ds1_full.isel({time_name: timestep_1})
            if isinstance(timestep_1, int)
            else ds1_full.sel({time_name: timestep_1}, method="nearest")
        )
        ds2 = (
            ds2_full.isel({time_name: timestep_2})
            if isinstance(timestep_2, int)
            else ds2_full.sel({time_name: timestep_2}, method="nearest")
        )
        display_quantity = quantity

        if delta:
            ds1 = ds1 - ds1_full.isel({time_name: 0})
            ds2 = ds2 - ds2_full.isel({time_name: 0})
            display_quantity = rf"$\Delta$ {quantity}"

        ds1, ds2 = dask.compute(ds1, ds2)
        diff = ds1 - ds2

        def resolve_time(field, t):
            return field.ds[time_name][t].values if isinstance(t, int) else t

        sim_time1 = resolve_time(field1, timestep_1)
        sim_time2 = resolve_time(field2, timestep_2)

        if cartesian_coords:
            if "tor1" not in dict_select and "tor2" not in dict_select:
                R = field1.ds["R_coord"]
                Z = field1.ds["Z_coord"]
                ds1 = ds1.assign_coords(R=(("tor1", "tor2"), R.values), Z=(("tor1", "tor2"), Z.values))
                ds2 = ds2.assign_coords(R=(("tor1", "tor2"), R.values), Z=(("tor1", "tor2"), Z.values))
                diff = diff.assign_coords(R=(("tor1", "tor2"), R.values), Z=(("tor1", "tor2"), Z.values))
            else:
                warnings.warn(
                    "Current dimension selection doesn't allow for cartesian plots. "
                    "Remove tor1 or tor2 from the selection.",
                    UserWarning,
                )
                cartesian_coords = False

        own_axs = axs is None
        if own_axs:
            _fig, axs = plt.subplots(1, 3, figsize=(24, 6))

        plot_kwargs = {"x": "R", "y": "Z"} if cartesian_coords else {}
        if cartesian_coords:
            ds1.plot.pcolormesh(
                ax=axs[0], **plot_kwargs, cmap=cmap, add_colorbar=True, cbar_kwargs={"label": display_quantity}
            )
            ds2.plot.pcolormesh(
                ax=axs[1], **plot_kwargs, cmap=cmap, add_colorbar=True, cbar_kwargs={"label": display_quantity}
            )
            diff.plot.pcolormesh(
                ax=axs[2], **plot_kwargs, cmap=cmap, add_colorbar=True, cbar_kwargs={"label": f"{quantity} (diff)"}
            )
        else:
            is_2d = ds1.ndim >= 2
            if is_2d:
                kw = {"cmap": cmap, "cbar_kwargs": {"label": display_quantity}}
                kwd = {"cmap": cmap, "cbar_kwargs": {"label": f"{display_quantity} (diff)"}}
            else:
                kw = kwd = {"marker": "+"}
            ds1.plot(ax=axs[0], **kw)
            ds2.plot(ax=axs[1], **kw)
            diff.plot(ax=axs[2], **kwd)

        axs[0].set_title(f"{dir1}/{display_quantity}, time {sim_time1:.3f}", pad=12)
        axs[1].set_title(f"{dir2}/{display_quantity}, time {sim_time2:.3f}", pad=12)
        axs[2].set_title("Difference", pad=12)

        if figname is None:
            fig_quantity = f"delta_{quantity}" if delta else quantity
            figname = f"compare_slice_{fig_quantity}_{str_select_ok}_t{sim_time1:.3f}_vs_t{sim_time2:.3f}.png"

        if own_axs:
            plt.savefig(figname)
            print(f"--> Figure saved in: {figname}")


# ------------ Helper Functions ------------


def _apply_selection(da: xr.DataArray, select_dims: dict) -> xr.DataArray:
    """Apply selection with int -> isel, float -> sel (nearest)."""
    select_dims = {k: v for k, v in select_dims.items() if k in da.dims}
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


def _prompt_for_quantity(field1: "Field", field2: "Field") -> str:
    available = [q for q in field1.time_dep_keys if q in field2.time_dep_keys]

    print("\nAvailable quantities for diagnostics:")
    for idx, q in enumerate(available):
        print(f" - [{idx}] : {q}")

    while True:
        try:
            choice = int(input("Select the index of the quantity to use: "))
            if 0 <= choice < len(available):
                return available[choice]
            print("Invalid index, try again.")
        except ValueError:
            print("Please enter a valid integer.")


def _prompt_for_timestep(quantity: str, dir_label: str, n_timesteps: int) -> int:
    print(f"Available timesteps for {quantity}: {range(n_timesteps)}")
    while True:
        try:
            choice = int(input(f"Select the timestep ({dir_label}): "))
            if choice <= n_timesteps:
                return choice
            print("Invalid timestep.")
        except ValueError:
            print("Please enter a valid integer.")
