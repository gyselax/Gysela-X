# Python tools

## Diagnostics

The main command is `gyselax-tools diagnostics`, which allows to run the main diagnostics defined for Gysela-X++ results:

```bash
gys-diags --help
```

One can also directly launch the python scripts associated to the diagnostics using the same command options:

```bash
python extract_slice.py -i ./SIMDIR/ -d fdistribu -s 'time=0,species=0,tor1=0.99,tor2=0.5'
python compare_slice.py -i ./SIMDIR/ -j ./simdir --keys
```

### Diagnostics : Extract Slice

One can plot a slice of a chosen quantity by using:

```bash
# List all datasets of the files
gys-diags extract_slice -i <input_dir> --keys

# Plot a specific time-dependent dataset (default slice values depending on the dataset)
gys-diags extract_slice -i <input_dir> -d <dataset>

# Plot a specific slice of a time-dependent dataset
gys-diags extract_slice -i <input_dir> -d <dataset> -s <selection_string> -o <output_name> --no_cart --interp

gys-diags extract_slice -i ./sim_1 -d fdistribu -s "species=0,tor1=0.5,tor2=5" -o fdistribu.mp4 --no_cart --interp
```

### Diagnostics : Compare Slice

One can compare slices of a chosen quantity of one or multiple directories by using:

```bash
# List all datasets available for comparison (available in both input directories)
gys-diags compare_slice -i <input_dir_1> -j <input_dir_2>--keys

# Compare a specific time-dependent dataset from two input directories (default slice values depending on the dataset)
gys-diags compare_slice -i <input_dir_1> -j <input_dir_2> -d <dataset>

# Compare a specific time-dependent dataset from a single input directory (default slice values depending on the dataset)
gys-diags compare_slice -i <input_dir_1> -d <dataset>

# Compare a specific slice of a time-dependent dataset from two input directories
gys-diags compare_slice -i <input_dir_1> -j <input_dir_2> -d <dataset> -s <selection_string> -o <output_name> --no_cart --interp

# Compare a specific slice of a time-dependent dataset from a single input directory
gys-diags compare_slice -i <input_dir_1> -d <dataset> -s <selection_string> -o <output_name> --no_cart

gys-diags compare_slice -i ./sim_1 -j ./sim_2 -d electrostatic_potential -s "time=4.4" -o epot.png --no_cart
```

### Command Options

- `-i, --input_dir`: Input directory (default `./`)
- `-i, --input_dir_1`: First input directory in the case of comparison (default `./`)
- `-j, --input_dir_2`: Second input directory in the case of comparison (not required, default `None`)
- `--keys`: Lists all keys and respective timesteps (in the case of the comparison, only displays the ones common to both input directories)
- `-s, --select`: The string enabling to select a specific slice (available keys : `time`, `species`, `tor1`, `tor2`, `vpar`, `mu` -- example : `time=0.23,species=0,vpar=0,mu=0.0` -- integer values correspond to indexes, floats to values)
- `-o, --output`: Output PNG/MP4 filename (default filename is created from the `-s` arg)
- `-d, --dataset`: The name of the dataset to be plotted (example : `electrostatic_potential` default `None`)
- `--interp`: Name of the interpolation method to be used (available : `spline16`, `quadratic`, `gaussian`, `bicubic` -- default `bicubic`)
- `--no_cart`: If used, the resulting plot will not be displayed in a cartesian coordinate system

## Utils

Two commands are available `gys-utils copy_to_netcdf` and `gys-utils copy_to_hdf5`. These functions will copy the content of the hdf5 (netcdf4) files to the netcdf4 (hdf5) format.

```bash
gys-utils --help
```

### Basic Usage

```bash
# Copy the content of all NetCDF4 files contained in the input_dir folder to HDF5 files with the same names. Resulting files will appear in the current directory.
gys-utils copy_to_hdf5 <input_dir>

# Copy the content of all HDF5 files contained in the input_dir folder to NetCDF4 files with the same names. Resulting files will appear in the current directoiry.
gys-utils copy_to_hdf5 <input_dir>
```
