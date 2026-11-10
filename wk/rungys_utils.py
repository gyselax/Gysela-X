"""Utility functions for running Gysela simulations.

This module provides helper functions for managing Gysela simulation runs,
including file preparation, result directory creation, and restart file handling.
"""

import glob
import shutil
import subprocess
import sys
from pathlib import Path

import arch_config as arch_ut
import xarray as xr
import yaml  # PyYAML


def generate_case_filename(resu_yaml: Path, nb_mpi=1, arch_name=""):
    """
    Generate the CASE filename based on the RESU_YAML filename and the number of GPUs.

    Args:
        resu_yaml: Path to the RESU_YAML file (e.g., "run_default.yaml").
        nb_mpi: Number of MPI processes.
        arch_name: Architecture identifier.

    Returns:
        The generated CASE filename (e.g., "D_RUN_DEFAULT_NBMPI1").
    """
    # Extract the basename and remove the .yaml extension
    data_name = Path(resu_yaml).stem
    case_name = data_name.upper()

    arch_name = arch_name.upper() if arch_name is not None else ""
    case_name = f"D{arch_name}_{case_name}_NBMPI{nb_mpi}"

    return case_name


def create_resu_folder(gyseladir, resu_dir, active_project=None):
    """Create result_folder in gyseladir/resu_dir with a symbolic link to scratch dir if exists.
    Only create if the directory or symbolic link does not already exist.
    """
    resu_dir = Path(resu_dir)  # Ensure resu_dir is a Path object

    scratch_dir = arch_ut.get_scratch_dir(active_project=active_project)

    if scratch_dir:
        scratch_case_dir = Path(scratch_dir) / gyseladir.name / resu_dir.name
        scratch_case_dir.mkdir(parents=True, exist_ok=True)

        symlink_path = resu_dir
        if not symlink_path.exists():
            print(f" -->> Create the symbolic link {symlink_path} to scratch directory {scratch_case_dir}.")
            symlink_path.symlink_to(scratch_case_dir, target_is_directory=True)
    else:
        if not resu_dir.exists():
            resu_dir.mkdir(parents=True, exist_ok=True)


def extract_value_fromfile(input_file, variable_name: str):
    """Extract the value of variable from a HDF5 or NetCDF file using xarray."""
    try:
        # Open the file (works for both HDF5 and NetCDF)
        ds = xr.open_dataset(input_file)
        # Extract the time_glob variable
        variable_value = ds[variable_name].values
    except FileNotFoundError as e:
        raise ValueError(f"Failed to read {variable_name} from {input_file}: {e}") from e

    return variable_value


def check_file_format(IOfile_name):
    """Check if I/O files are in HDF5 or NetCDF format"""

    IOfile_suffix = Path(IOfile_name).suffix
    if IOfile_suffix == ".nc":
        IOfile_format = "NetCDF"
    elif IOfile_suffix == ".h5":
        IOfile_format = "HDF5"
    else:
        print(f"Unsupported file format: {IOfile_suffix}")
        sys.exit(1)
    return [IOfile_suffix, IOfile_format]


def deduce_file_suffix(IOfile_format: str):
    """Deduce suffix of the IO files depending of the IOfile_format format chosen."""

    if IOfile_format == "NetCDF":
        IOfile_suffix = ".nc"
    elif IOfile_format == "HDF5":
        IOfile_suffix = ".h5"
    else:
        print(f"Unsupported file format: {IOfile_format}")
        sys.exit(1)
    return IOfile_suffix


def prepare_inputfiles_fromYAML(init_YAMLfile, resudir: Path, IOfile_format="NetCDF"):
    """
    Prepare the input files that correspond to the initialisation of Gysela, i.e
     run automatically the python script GyselaX_init.py based on the parameters given in the initYAMLfile.
    This generates three files containing:
      - GyselaX_initconfig.nc[or .h5]: the magnetic configuration,
      - GyselaX_d00000.nc[or .h5] the initial fluid moments (density, temperature, mean velocity) and the electrostatic potential
      - GyselaX_fdistribu_d00000.nc[or .h5] the initial distribution function of each kinetic species
    All are saved in resudir folder.
    """

    print(f"Initialisation with YAML file: {init_YAMLfile}")

    IOfile_suffix = deduce_file_suffix(IOfile_format)
    gysinitconfig_file = resudir / f"GyselaX_initconfig{IOfile_suffix}"
    if not gysinitconfig_file.exists():
        run_cmd = f"gys-init -i {init_YAMLfile} -f {IOfile_format} -o {resudir} -p"
        subprocess.run(run_cmd.split(), check=True)
        shutil.copy(init_YAMLfile, resudir)
    else:
        print(f" -->> {gysinitconfig_file} already exists")

    return gysinitconfig_file


def find_maxvalue(file_pattern: str, variable_name: str):
    """
    Find the file that contains the maximum value of a given variable in a list of files
    Args:
        file_pattern: Glob pattern to match files
        variable_name: Variable name
    Returns:
        [max_file, max_value]: where max_file is the file containing maximum value max_value of variable_name
    """
    max_value = -float("inf")
    max_file = None

    list_files = glob.glob(file_pattern)
    for file in list_files:
        file_value = extract_value_fromfile(file, variable_name)
        if file_value > max_value:
            max_value = file_value
            max_file = file
    return [Path(max_file), max_value]


def find_restart_files(rundir: Path, IOfile_suffix=".nc"):
    """
    Find the three input files (NetCDF of HDF5) needed to run Gysela, i.e:
      - GyselaX_initconfig.nc[or .h5]
      - GyselaX_d<last_diags>.nc[or .h5]
      - GyselaX_fdistribu_d<last_fdistribu>.nc[or .h5]
    """
    gysinitconfig_filename = f"GyselaX_initconfig{IOfile_suffix}"
    gysinitconfig_file = rundir / gysinitconfig_filename
    try:
        with open(gysinitconfig_file, "rb"):
            [gysfdistribu_lastfile, gysfdistribu_lasttime] = find_maxvalue(
                f"{rundir}/GyselaX_fdistribu_d*{IOfile_suffix}", "time_fdistribu"
            )
            id_run = extract_value_fromfile(gysfdistribu_lastfile, "id_run")
            print(f"Latest fdistribu file: {gysfdistribu_lastfile} at time {gysfdistribu_lasttime} for run {id_run}")

    except FileNotFoundError:
        print(f" -->> Error: Init config file {gysinitconfig_file} does not exist.", file=sys.stderr)
        sys.exit(1)

    return [gysinitconfig_file, gysfdistribu_lastfile]


def prepare_restart_files(execfile, run_yaml, resudir, init_args):
    """Read restart files"""
    # Extract the real path for Gysela and set Python environment variable
    gyseladir = Path(str(execfile).split("/build", maxsplit=1)[0])

    # Load RUN_YAML file
    with open(run_yaml, "r", encoding="utf-8") as f:
        run_data = yaml.safe_load(f)

    # Check if input files are HDF5 or NetCDF files
    gysinitconfig_filename = run_data["Input"]["initconfig_filename"]
    [IOfile_suffix, IOfile_format] = check_file_format(gysinitconfig_filename)

    # Create the result directory if needed and copy the YAML files
    create_resu_folder(gyseladir, resudir)

    # Run the Python script to generate the files for Gysela initialisation if they don't already exist
    if init_args.is_file():
        init_YAMLfile = init_args
        initdir = resudir
        prepare_inputfiles_fromYAML(init_YAMLfile, initdir, IOfile_format)
    elif init_args.is_dir():
        initdir = init_args.resolve()
        print(f"Initialisation from directory: {initdir}")
    else:
        print(f" -->> Error: {init_args} is neither an INIT_YAML file nor a folder.", file=sys.stderr)
        sys.exit(1)

    # Find the last Gysela files contained in initdir folder and copy them in resudir folder if initdir and resudir are not the same
    [gysinitconfig_file, gysfdistribu_lastfile] = find_restart_files(initdir, IOfile_suffix)
    if initdir.resolve() != resudir.resolve():
        print(f" -->> Copy {gysinitconfig_file} into {resudir}")
        shutil.copy(gysinitconfig_file, resudir)
        print(f" -->> Copy {gysfdistribu_lastfile} into {resudir}")
        shutil.copy(initdir / gysfdistribu_lastfile, resudir)

    return [
        IOfile_suffix,
        resudir / gysinitconfig_filename,
        resudir / gysfdistribu_lastfile.name,
    ]
