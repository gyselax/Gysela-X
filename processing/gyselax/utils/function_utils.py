"""
Utility functions for Gysela-X processing.
"""

import os
import re
import time
from typing import Dict, Any
import threading
import psutil

import h5py
from netCDF4 import Dataset
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import dask
import dask.array as da
from dask.distributed import Client, LocalCluster  # pylint: disable=no-name-in-module


class MemoryMonitor:
    """
    A context manager that monitors the memory usage of the current Python process
    and all its child processes in a background thread.
    """

    def __init__(self, interval=0.1):
        self.interval = interval
        self.keep_measuring = True
        self.mem_usage = []
        self.process = psutil.Process(os.getpid())
        self.thread = None

    def _measure_usage(self):
        while self.keep_measuring:
            try:
                # Measure main process memory (RSS: Resident Set Size)
                total_mem = self.process.memory_info().rss

                # Add memory of any child workers
                for child in self.process.children(recursive=True):
                    total_mem += child.memory_info().rss

                # Store in Megabytes
                self.mem_usage.append(total_mem / (1024**2))
            except psutil.NoSuchProcess:
                # Catch instances where a child process dies during the loop
                pass

            time.sleep(self.interval)

    def __enter__(self):
        self.keep_measuring = True
        self.mem_usage = []
        self.thread = threading.Thread(target=self._measure_usage)
        self.thread.daemon = True
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.keep_measuring = False
        self.thread.join()

    @property
    def max_memory_mb(self):
        """Returns the maximum recorded memory usage in Megabytes (MB)."""
        return max(self.mem_usage) if self.mem_usage else 0

    @property
    def max_memory_gb(self):
        """Returns the maximum recorded memory usage in Gigabytes (GB)."""
        return self.max_memory_mb / 1024


# Construct a parabolic profile
def parabolic_prof(val_0, val_a, radius):
    """
    Construct a parabolic profile
    """
    return val_0 + (val_a - val_0) * radius**2


# Construct a Maxwellian distribution function
def Maxwellian_func(As_loc, N_loc, Upar_loc, T_loc, B_loc, vpar_loc, mu_loc):
    """
    Construct a Maxellian distribution function
    """

    # Compute  Energy = (0.5 * (vpar_loc - Upar_loc)**2 + mu_loc * B_loc) / T_loc in a vectorize way
    Energy = np.add.outer(0.5 * (vpar_loc - Upar_loc) ** 2, mu_loc * B_loc) / T_loc

    return N_loc * (As_loc / (2.0 * np.pi * T_loc)) ** 1.5 * np.exp(-Energy)


# Plot the cross-section of the 3 fluid moments: density, Upar and temperature
def plot_profiles(ds_gysela, figure_name):
    """
    Plot the cross-section of the 3 fluid moments: density, Upar and temperature
    """

    # Figure : Profiles
    fig1 = plt.figure(1, figsize=(10, 10))

    ax11 = fig1.add_subplot(311)
    ax11.plot(ds_gysela.grid_tor1.data, ds_gysela.density_sptor2D.data[:, 0])
    ax11.set_ylabel("$N_e / N_e^{ref}$", fontsize=20)

    ax12 = fig1.add_subplot(312)
    ax12.plot(ds_gysela.grid_tor1.data, ds_gysela.Upar_sptor2D.data[:, 0])
    ax12.set_ylabel("$U_{\\parallel, e} / v_{Te}^{ref}$", fontsize=20)

    ax13 = fig1.add_subplot(313)
    ax13.plot(ds_gysela.grid_tor1.data, ds_gysela.temperature_sptor2D.data[:, 0])
    ax13.set_ylabel("$T_e / T_e^{ref}$", fontsize=20)

    print(f"--> Saving of the figure {figure_name}")
    plt.savefig(figure_name)


# Create an Xarray from the reading of an HDF5 GyselaX restart file
def create_Xarray_from_hdf5_restartfile(hdf5_restart_file):
    """
    Create an Xarray from the reading of an HDF5 GyselaX restart file
    """

    ds_gysela = None
    if hdf5_restart_file.suffix == ".nc":
        ds_gysela = xr.open_dataset(hdf5_restart_file)
    elif hdf5_restart_file.suffix == ".h5":
        with h5py.File(hdf5_restart_file, "r") as h5f:
            if "species_name" in h5f.keys():
                species_name = h5f["species_name"][()]
                for i in range(0, len(species_name)):
                    species_name[i] = species_name[i].decode("utf-8")
            # [TODO] Treat the 5D case with tor3
            ds_gysela = xr.Dataset(
                data_vars=dict(
                    electrostatic_potential_tor2D=(["tor1", "tor2"], h5f["electrostatic_potential_tor2D"][()]),
                    density_sptor2D=(["species", "tor1", "tor2"], h5f["density_sptor2D"][()]),
                    Upar_sptor2D=(["species", "tor1", "tor2"], h5f["Upar_sptor2D"][()]),
                    temperature_sptor2D=(["species", "tor1", "tor2"], h5f["temperature_sptor2D"][()]),
                    fdistribu_sptor2Dv2D=(["species", "tor1", "tor2", "vpar", "mu"], h5f["fdistribu_sptor2Dv2D"][()]),
                ),
                coords=dict(
                    tor1=h5f["tor1"][()],
                    tor2=h5f["tor2"][()],
                    vpar=h5f["vpar"][()],
                    mu=h5f["mu"][()],
                    species=h5f["species"][()],
                ),
                attrs=dict(description="Mesh and initial profiles of GyselaX"),
            )

    return ds_gysela


def copy_to_netcdf(directory_path):
    """
    Converts each HDF5 file in the given directory into a NetCDF4 file.
    Each dataset is copied with inferred dimension and coordinate names.
    """

    def _parse_dims_from_name(var_name, sim_dim):
        special_mappings = {
            "CovariantMetricTensor": ["metric1", "metric2", "tor1", "tor2"],
            "ContravariantMetricTensor": ["metric1", "metric2", "tor1", "tor2"],
            "B_contra": ["metric1", "tor1", "tor2"],
            "breakpoints_tor1": ["breakpoints_tor1"],
            "breakpoints_tor2": ["breakpoints_tor2"],
            "breakpoints_vpar": ["breakpoints_vpar"],
            "breakpoints_mu": ["breakpoints_mu"],
            "tor1": ["tor1"],
            "tor2": ["tor2"],
            "vpar": ["vpar"],
            "mu": ["mu"],
            "species": ["species"],
            "metric1": ["metric1"],
            "metric2": ["metric2"],
        }

        for key, dims in special_mappings.items():
            if key == var_name:
                return dims
            if var_name.startswith(key):
                return dims

        pattern_mappings = {
            "sp": ["species"],
            "tor2D": ["tor1", "tor2"],
            "v2D": ["vpar", "mu"],
        }
        if var_name == "fdistribu_sptor2Dv2D" and sim_dim == 3:
            return ["species", "tor1", "tor2", "vpar", "mu", "tor3"]

        dims = []
        for key, names in pattern_mappings.items():
            if key in var_name:
                dims.extend(names)
        return dims if dims else None

    def _infer_dims_and_coords(h5f, data_shape, var_name, sim_dim):
        candidates = ["species", "tor1", "tor2", "vpar", "mu", "metric1", "metric2"]
        if sim_dim == 3:
            candidates.append("tor3")

        dims = []
        coords = {}
        candidate_coords = {dim: h5f[dim] for dim in candidates if dim in h5f and len(h5f[dim].shape) == 1}

        for dim_index, dim_len in enumerate(data_shape):
            matches = [d for d, arr in candidate_coords.items() if len(arr) == dim_len]
            matched_dim = matches[0] if matches else f"dim_{dim_index}"
            dims.append(matched_dim)
            if matched_dim in candidate_coords:
                coords[matched_dim] = candidate_coords.pop(matched_dim)
        return dims, coords

    def _get_dims_for_variable(h5ds, ncgrp, var_name, h5root, sim_dim):
        shape = h5ds.shape
        parsed = _parse_dims_from_name(var_name, sim_dim)
        if parsed and len(parsed) == len(shape):
            dims = parsed
        else:
            dims, _ = _infer_dims_and_coords(h5root, shape, var_name, sim_dim)
            dims = [d if not d.startswith("dim_") else f"{var_name}_{d}" for d in dims]

        for dim_name, size in zip(dims, shape):
            if dim_name not in ncgrp.dimensions:
                ncgrp.createDimension(dim_name, size)
        return dims

    def _copy_dataset(h5ds, ncgrp, var_name, h5root, sim_dim):
        data = h5ds[...]
        dim_names = _get_dims_for_variable(h5ds, ncgrp, var_name, h5root, sim_dim)
        var = ncgrp.createVariable(var_name, data.dtype, dimensions=tuple(dim_names), zlib=True, complevel=4)
        var[:] = data

    def _copy_group(h5grp, ncgrp, h5root, sim_dim):
        for name, item in h5grp.items():
            if isinstance(item, h5py.Dataset):
                _copy_dataset(item, ncgrp, name, h5root, sim_dim)
            elif isinstance(item, h5py.Group):
                sub_ncgrp = ncgrp.createGroup(name)
                _copy_group(item, sub_ncgrp, h5root, sim_dim)

    for filename in sorted(os.listdir(directory_path)):
        if not filename.endswith(".h5"):
            continue

        h5_path = os.path.join(directory_path, filename)
        nc_path = os.path.splitext(h5_path)[0] + ".nc"

        with h5py.File(h5_path, "r") as h5f:
            sim_dim = 3 if "tor3" in h5f else 2
            with Dataset(nc_path, "w", format="NETCDF4") as ncout:
                _copy_group(h5f, ncout, h5f, sim_dim)

        print(f"Converted {filename} --> {os.path.basename(nc_path)}")


def copy_to_hdf5(simdir, output_dir=None):
    """
    Creates HDF5 restart files by copying the content of the NetCDF4 files.
    """
    if output_dir is None:
        output_dir = simdir

    os.makedirs(output_dir, exist_ok=True)

    for filename in sorted(os.listdir(simdir)):
        if not filename.endswith(".nc"):
            continue

        nc_path = os.path.join(simdir, filename)
        h5_path = os.path.join(output_dir, os.path.splitext(filename)[0] + ".h5")

        ds = xr.open_dataset(nc_path)
        ds.to_netcdf(h5_path, engine="h5netcdf")

        print(f"Converted {filename} → {os.path.basename(h5_path)}")


def save_xarray_dataset(xarray_dataset, save_filename, update=False):
    """
    Standard saver for small datasets (Magnet Config, Diags).
    """
    print(f"--> Saving file {save_filename}")

    # Ensure no encoding issues with chunks
    all_vars = list(xarray_dataset.data_vars) + list(xarray_dataset.coords)
    encoding = {var: {"_FillValue": None} for var in all_vars}

    # Standard write
    mode = "a" if update else "w"
    xarray_dataset.to_netcdf(path=save_filename, mode=mode, engine="netcdf4", encoding=encoding, compute=True)
    _clean_hdf5_attributes(save_filename)
    print("--> Save completed.")


def save_xarray_dataset_localcluster(ds, filename, threads=2, max_mem="16GB"):
    """
    Save the dask backed xarray dataset using a limited number of threads and limited memory
    """
    print(f"--> Saving file {filename}")

    encoding = {}
    for var_name in ds.data_vars:
        if isinstance(ds[var_name].data, da.Array):
            chunks = tuple(c[0] for c in ds[var_name].data.chunks)

            encoding[var_name] = {"chunksizes": chunks, "_FillValue": None, "zlib": False}
        else:
            encoding[var_name] = {"_FillValue": None}

    print(f"--> Computing with {threads} threads and {max_mem} memory threshold")
    dashboard_addr = ":8787"
    with dask.config.set({"distributed.scheduler.worker-saturation": 1.0}):
        with LocalCluster(
            n_workers=1, threads_per_worker=threads, memory_limit=max_mem, dashboard_address=dashboard_addr
        ) as cluster:
            with Client(cluster) as client:
                print("\n" + "=" * 70)
                print(" LIVE DASK DASHBOARD AVAILABLE")
                print("=" * 70)
                print("To watch the memory and CPU usage live, follow these 3 steps:\n")
                print("  STEP 1: Open a NEW terminal on your LOCAL computer (your laptop).")
                print("  STEP 2: Copy and paste this exact command to create a secure tunnel")
                print("          (Replace with your actual username and cluster address):")
                print("          ssh -L 8787:localhost:8787 your_username@cluster_address")
                print("\n  STEP 3: Open your web browser and go to this link:")
                print("          http://localhost:8787")
                print("=" * 70 + "\n")
                start = time.time()
                ds.to_netcdf(filename, compute=True, mode="w", engine="netcdf4", encoding=encoding)
                end = time.time()
                write_time = end - start
                client.close()
            cluster.close()

    # --------------------------------------------------------------------------------------
    # Not usable for the moment (jinja2 Template not Found Error : index.html)
    # --------------------------------------------------------------------------------------
    # report_file = str(filename).replace('.nc', '_dask_report.html').replace('.h5', '_dask_report.html')
    # with LocalCluster(n_workers=1, threads_per_worker=threads, memory_limit=max_mem) as cluster:
    #     with Client(cluster):
    #         print(f"--> Generating Dask performance report : {report_file}")
    #         with performance_report(filename=report_file):
    #             ds.to_netcdf(filename, compute=True, mode="w", engine="netcdf4", encoding=encoding)

    _clean_hdf5_attributes(filename)

    print(f"--> Save completed ({write_time:.3f} s)")


def save_xarray_dataset_threads(ds, filename, threads=2):
    """
    Save the dask backed xarray dataset using the single-machine threaded scheduler
    """
    print(f"--> Saving file {filename}")

    encoding = {}
    for var_name in ds.data_vars:
        if isinstance(ds[var_name].data, da.Array):
            chunks = tuple(c[0] for c in ds[var_name].data.chunks)
            encoding[var_name] = {"chunksizes": chunks, "_FillValue": None, "zlib": False}
        else:
            encoding[var_name] = {"_FillValue": None}

    print(f"--> Computing with {threads} threads using the threaded scheduler")

    start = time.time()

    with dask.config.set(scheduler="threads", num_workers=threads):
        with MemoryMonitor(interval=0.1) as monitor:
            ds.to_netcdf(filename, compute=True, mode="w", engine="netcdf4", encoding=encoding)

    end = time.time()
    write_time = end - start

    _clean_hdf5_attributes(filename)

    file_size_bytes = os.path.getsize(filename)
    file_size_mb = file_size_bytes / (1024**2)
    write_speed_mb_s = file_size_mb / write_time
    peak_mem_gb = monitor.max_memory_gb

    print(f"--> Save completed ({write_time:.3f} s)")
    print(f"--> Write Speed: {write_speed_mb_s:.2f} MB/s")
    print(f"--> Peak Memory: {peak_mem_gb:.2f} GB")


def _clean_hdf5_attributes(filename):
    """Helper to remove annoying DIMENSION_LIST attributes."""
    with h5py.File(filename, "r+") as f:
        for name, dataset in f.items():
            if "DIMENSION_LIST" in dataset.attrs:
                del dataset.attrs["DIMENSION_LIST"]


def _parse_gb(mem_str: str) -> float:
    """Helper to parse memory strings (e.g., '16GB', '10.5 GB') into a float."""
    match = re.match(r"([\d\.]+)\s*(GB|G)?", str(mem_str).upper())
    if match:
        return float(match.group(1))
    return 0.0


def align_chunks(mesh_data: Dict[str, Any], chunks: Dict[str, int]) -> Dict[str, int]:
    """
    Adjusts chunk sizes to divide the mesh dimension sizes.
    If a chunk size is not a perfect divisor, it finds the closest perfect
    divisor to the originally requested size.

    Args:
        mesh_data (Dict[str, Any]): The 'Mesh' section from the parsed YAML data.
        chunks (Dict[str, int]): The dictionary of requested chunk sizes.

    Returns:
        Dict[str, int]: A new dictionary containing aligned chunk sizes.
    """
    aligned_chunks = {}
    changes_made = False

    for dim, chunk_size in chunks.items():
        mesh_key = f"npts_{dim}"

        if mesh_key in mesh_data:
            dim_size = mesh_data[mesh_key]

            if dim_size <= 0:
                aligned_chunks[dim] = chunk_size
                continue

            # Find all perfect divisors of the dimension size
            divisors = [i for i in range(1, dim_size + 1) if dim_size % i == 0]

            # Find the divisor closest to the requested chunk size
            best_chunk = min(divisors, key=lambda x, cs=chunk_size: abs(x - cs))

            if best_chunk != chunk_size:
                changes_made = True

            aligned_chunks[dim] = best_chunk
        else:
            aligned_chunks[dim] = chunk_size

    if changes_made:
        print("\n--- Chunk Alignment Auto-Correction ---")
        print(f" Original chunks : {chunks}")
        print(f" Aligned chunks  : {aligned_chunks}")
        print("-" * 39 + "\n")

    return aligned_chunks
