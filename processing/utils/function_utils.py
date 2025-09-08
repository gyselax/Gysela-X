"""
Utility functions for Gysela-X processing.
"""

import os
import re

import h5py
from netCDF4 import Dataset
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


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
    ax12.set_ylabel("$U_{\parallel, e} / v_{Te}^{ref}$", fontsize=20)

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


def write_exports(ds_gysela, export_names, filename="GyselaX_io.h5", other_ds=None):
    """
    Write the export variables to the corresponding HDF5 or NetCDF file.
    """
    extension = os.path.splitext(filename)[-1]
    assert extension in [".h5", ".nc"], "Extension must be either .h5 or .nc"

    timestep_group = "timestep00000"

    for varname in export_names:
        # Extract data from ds_gysela or fallback to other_ds
        da = None
        if varname not in ds_gysela:
            print(f"Warning: {varname} not found in ds_gysela, checking other_ds.")
            if other_ds is not None and varname in other_ds:
                data = other_ds[varname].data
                da = other_ds[varname]
            else:
                print(f"Warning: {varname} not found in other_ds, skipping.")
                continue
        else:
            data = ds_gysela[varname].data
            da = ds_gysela[varname]

        # Special case: fdistribu_sptor2Dv2D
        if varname == "fdistribu_sptor2Dv2D":
            base_varname = f"{varname}_timestep00000"
            da.name = base_varname
            if extension == "nc":
                base_filename = f"{base_varname}.nc"
                da.to_netcdf(base_filename, mode="w")
            else:
                base_filename = f"{base_varname}.h5"
                with h5py.File(base_filename, "w") as h5f:
                    if varname in h5f:
                        del h5f[varname]
                    h5f.create_dataset(varname, data=data)
        else:
            # Standard export
            if extension == "nc":
                da.to_netcdf(filename, mode="a", group=f"/{timestep_group}")
            else:
                with h5py.File(filename, "a") as h5f:
                    grp = h5f.require_group(timestep_group)
                    if varname in grp:
                        del grp[varname]
                    grp.create_dataset(varname, data=data)


def write_input_files(ds_gysela, export_names, output_filename="GyselaX_io.h5", other_ds=None):
    """
    Writes one input file for GyselaX, excluding the variables listed in `export_names`.
    """
    extension = os.path.splitext(output_filename)[-1]

    # Drop exported variables from ds_gysela
    ds_input = ds_gysela.drop_vars(export_names, errors="ignore")

    # Write the remaining dataset to file
    if extension == ".nc":
        ds_input.to_netcdf(output_filename, mode="a")
        print(f"Wrote input data to {output_filename}")
    else:
        with h5py.File(output_filename, "a") as h5f:
            # Write data variables
            for varname in ds_input.data_vars:
                if varname in h5f:
                    del h5f[varname]
                h5f.create_dataset(varname, data=ds_input[varname].values)

            # Write coordinates
            for coordname in ds_input.coords:
                if coordname in h5f:
                    continue  # Skip if already exists
                coord_data = ds_input.coords[coordname].values
                h5f.create_dataset(coordname, data=coord_data)


def copy_to_netcdf(directory_path, gyselax_io_file=None, output_file=None):
    """
    Copies the content of the HDF5 files recursively to the NetCDF4 file
    """
    if gyselax_io_file is None:
        gyselax_io_file = os.path.join(directory_path, "GyselaX_io.h5")
    if output_file is None:
        output_file = os.path.join(directory_path, "GyselaX_io.nc")

    with h5py.File(gyselax_io_file, "r") as f:
        sim_dim = 3 if "tor3" in f else 2

    pattern = re.compile(r"fdistribu_sptor2Dv2D_timestep(\d{5})\.h5")

    matched_files = []
    for filename in os.listdir(directory_path):
        match = pattern.fullmatch(filename)
        if match:
            timestep = match.group(1)
            matched_files.append((int(timestep), filename))
    matched_files.sort()

    def _copy_attrs_h5_to_nc(h5obj, ncobj):
        for k, v in h5obj.attrs.items():
            try:
                ncobj.setncattr(k, v)
            except (TypeError, ValueError):
                ncobj.setncattr(k, str(v))

    def _parse_dims_from_name(var_name):
        mapping = {
            "sp": ["species"],
            "tor2D": ["tor1", "tor2"],
            "v2D": ["vpar", "mu"],
        }
        if var_name == "fdistribu_sptor2Dv2D" and sim_dim == 3:
            return ["species", "tor1", "tor2", "vpar", "mu", "tor3"]
        dims = []
        for key, names in mapping.items():
            if key in var_name:
                dims.extend(names)
        return dims if dims else None

    def _infer_dims_and_coords(h5f, data_shape):
        candidates = ["species", "tor1", "tor2", "vpar", "mu"]
        if sim_dim == 3:
            candidates.append("tor3")

        dims = []
        coords = {}
        candidate_coords = {}
        for dim in candidates:
            if dim in h5f:
                coord = h5f[dim]
                if coord.shape and len(coord.shape) == 1:
                    candidate_coords[dim] = coord[...]

        for dim_index, dim_len in enumerate(data_shape):
            matched_dim = None

            matches = [d for d, arr in candidate_coords.items() if len(arr) == dim_len]

            if matches:
                # prefer the one that matches var_name
                if var_name in matches:
                    matched_dim = var_name
                else:
                    matched_dim = matches[0]
            else:
                matched_dim = f"dim_{dim_index}"

            dims.append(matched_dim)
            if matched_dim in candidate_coords:
                coords[matched_dim] = candidate_coords[matched_dim]
                candidate_coords.pop(matched_dim)
            else:
                dims.append(f"dim_{dim_index}")

        return dims, coords

    def _get_dims_for_variable(h5ds, ncgrp, var_name, h5root):
        shape = h5ds.shape

        parsed = _parse_dims_from_name(var_name)
        if parsed and len(parsed) == len(shape):
            dims = parsed
        else:
            dims, _ = _infer_dims_and_coords(h5root, shape, var_name)

            dims = [d if not d.startswith("dim_") else f"{var_name}_{d}" for d in dims]

        for dim_name, size in zip(dims, shape):
            if dim_name in ncgrp.dimensions:
                dim_obj = ncgrp.dimensions[dim_name]
                if (not dim_obj.isunlimited()) and (len(dim_obj) != size):
                    raise ValueError(
                        f"Dimension '{dim_name}' exists with size {len(dim_obj)} "
                        f"but incoming dataset requires {size}."
                    )
            else:
                ncgrp.createDimension(dim_name, size)

        return dims

    def _copy_dataset(h5ds, ncgrp, var_name, h5root):
        data = h5ds[...]
        shape = data.shape

        dim_names = _get_dims_for_variable(h5ds, ncgrp, var_name, h5root)

        if var_name in ncgrp.variables:
            var = ncgrp.variables[var_name]
            if var.shape != shape:
                raise ValueError(
                    f"Variable '{var_name}' already exists with shape {var.shape}, "
                    f"cannot overwrite with shape {shape}."
                )
            var[:] = data
        else:
            var = ncgrp.createVariable(var_name, data.dtype, dimensions=tuple(dim_names), zlib=True, complevel=4)
            var[:] = data

        _copy_attrs_h5_to_nc(h5ds, var)

    def _copy_group(h5grp, ncgrp, h5root):
        _copy_attrs_h5_to_nc(h5grp, ncgrp)
        for name, item in h5grp.items():
            if isinstance(item, h5py.Dataset):
                _copy_dataset(item, ncgrp, name, h5root)
            elif isinstance(item, h5py.Group):
                sub_ncgrp = ncgrp.createGroup(name) if name not in ncgrp.groups else ncgrp.groups[name]
                _copy_group(item, sub_ncgrp, h5root)

    if os.path.exists(output_file):
        os.remove(output_file)

    with h5py.File(gyselax_io_file, "r") as h5src, Dataset(output_file, "w", format="NETCDF4") as ncout:
        _copy_group(h5src, ncout, h5src)

    with Dataset(output_file, "a", format="NETCDF4") as ncout:
        for timestep_int, filename in matched_files:
            timestep_str = f"timestep{timestep_int:05}"
            filepath = os.path.join(directory_path, filename)
            if timestep_str not in ncout.groups:
                raise KeyError(f"Group {timestep_str} not found in {output_file}.")
            with h5py.File(filepath, "r") as h5in:
                root_keys = list(h5in.keys())
                if not root_keys:
                    raise ValueError(f"No datasets found in file: {filename}")
                dataset_name = root_keys[0]
                h5ds = h5in[dataset_name]
                ncgrp = ncout.groups[timestep_str]
                _copy_dataset(h5ds, ncgrp, dataset_name, h5in)

    for _, filename in matched_files:
        os.remove(os.path.join(directory_path, filename))
    os.remove(gyselax_io_file)

    print(
        f"Copied '{os.path.basename(gyselax_io_file)}' into '{os.path.basename(output_file)}' "
        f"and inserted fdistribu datasets successfully from : {', '.join(fname for _, fname in matched_files)}."
    )


def copy_to_hdf5(nc_file, output_dir="."):
    """
    Creates HDF5 restart files by copying the content of the NetCDF4 file.
    """
    with Dataset(nc_file, "r") as ncin, h5py.File(os.path.join(output_dir, "GyselaX_io.h5"), "w") as h5out:
        for key, var in ncin.variables.items():
            data = var[...]
            h5out.create_dataset(key, data=data)

        for gname, group in ncin.groups.items():
            h5_group = h5out.create_group(gname)
            for vname, var in group.variables.items():
                if vname.startswith("fdistribu"):
                    f_out = os.path.join(output_dir, f"{vname}_{gname}.h5")
                    with h5py.File(f_out, "w") as fh5:
                        fh5.create_dataset(vname, data=var[...])
                else:
                    h5_group.create_dataset(vname, data=var[...])
