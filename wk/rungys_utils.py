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
from gyselax.initialisation.init_distribution_function import fdistribu_rank_filename
from gyselax.utils.output_layout import FDISTRIBU_DIR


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


# Prefix of the distribution function files written by gys-init, relative to the result directory
INIT_FDISTRIBU_PREFIX = f"{FDISTRIBU_DIR}/GyselaX_fdistribu_d00000"


def gys_init_command(init_YAMLfile, resudir: Path, IOfile_format="NetCDF", nmpi=1):
    """Command computing in resudir the initial state described by init_YAMLfile, for nmpi MPI processes."""
    return f"gys-init -i {init_YAMLfile} -f {IOfile_format} -o {resudir} -p -n {nmpi}"


def prepare_inputfiles_fromYAML(init_YAMLfile, resudir: Path, IOfile_format="NetCDF", nmpi=1):
    """
    Prepare the input files that correspond to the initialisation of Gysela, i.e
     run automatically the python script GyselaX_init.py based on the parameters given in the initYAMLfile.
    This generates three files containing:
      - GyselaX_initconfig.nc[or .h5]: the magnetic configuration,
      - GyselaX_d00000.nc[or .h5] the initial fluid moments (density, temperature, mean velocity) and the electrostatic potential
      - fdistribu/GyselaX_fdistribu_d00000_r<rank>.nc[or .h5] the initial distribution function of each kinetic species,
        one file per MPI process of the simulation (nmpi files)
    All are saved in resudir folder.
    """

    print(f"Initialisation with YAML file: {init_YAMLfile}")

    IOfile_suffix = deduce_file_suffix(IOfile_format)
    gysinitconfig_file = resudir / f"GyselaX_initconfig{IOfile_suffix}"
    if not gysinitconfig_file.exists():
        run_cmd = gys_init_command(init_YAMLfile, resudir, IOfile_format, nmpi)
        subprocess.run(run_cmd.split(), check=True)
        shutil.copy(init_YAMLfile, resudir)
    else:
        print(f" -->> {gysinitconfig_file} already exists")

    return gysinitconfig_file


def prepare_batch_init(run_yaml, init_YAMLfile, resudir: Path, nmpi=1):
    """
    Prepare the initialisation of a simulation run by its batch job, where gys-init writes the
    distribution function files in parallel on the MPI processes of the allocation.

    Returns:
        [IOfile_suffix, gysinitconfig_file, init_cmd], or None when resudir already contains an initialisation
    """
    with open(run_yaml, "r", encoding="utf-8") as f:
        run_data = yaml.safe_load(f)
    [IOfile_suffix, IOfile_format] = check_file_format(run_data["Input"]["initconfig_filename"])
    gysinitconfig_file = resudir / f"GyselaX_initconfig{IOfile_suffix}"
    if gysinitconfig_file.exists():
        print(f" -->> {gysinitconfig_file} already exists")
        return None
    shutil.copy(init_YAMLfile, resudir)
    init_cmd = gys_init_command(resudir / Path(init_YAMLfile).name, resudir, IOfile_format, nmpi)
    print(f"Initialisation with YAML file {init_YAMLfile}, run at the start of the batch job: {init_cmd}")
    return [IOfile_suffix, gysinitconfig_file, init_cmd]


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


def fdistribu_prefix(rank0_file: Path, IOfile_suffix=".nc"):
    """
    Prefix of the distribution function files of a snapshot, relative to the result directory,
    from the file of MPI process 0.
    """
    return f"{FDISTRIBU_DIR}/{Path(rank0_file).name.removesuffix(fdistribu_rank_filename('', 0, IOfile_suffix))}"


def fdistribu_rank_files(rank0_file: Path, IOfile_suffix=".nc"):
    """Distribution function files of all the MPI processes for the snapshot of rank0_file."""
    prefix = Path(rank0_file).parent.parent / fdistribu_prefix(rank0_file, IOfile_suffix)
    return sorted(Path(f) for f in glob.glob(f"{prefix}_r[0-9][0-9][0-9][0-9][0-9]{IOfile_suffix}"))


def find_restart_files(rundir: Path, IOfile_suffix=".nc"):
    """
    Find the input files (NetCDF of HDF5) needed to run Gysela, i.e:
      - GyselaX_initconfig.nc[or .h5]
      - fdistribu/GyselaX_fdistribu_d<last_fdistribu>_r00000.nc[or .h5], the file of MPI process 0 of the
        last distribution function snapshot (see fdistribu_rank_files for the files of all processes)
    """
    gysinitconfig_filename = f"GyselaX_initconfig{IOfile_suffix}"
    gysinitconfig_file = rundir / gysinitconfig_filename
    try:
        with open(gysinitconfig_file, "rb"):
            [gysfdistribu_lastfile, gysfdistribu_lasttime] = find_maxvalue(
                f"{rundir}/{FDISTRIBU_DIR}/{fdistribu_rank_filename('GyselaX_fdistribu_d*', 0, IOfile_suffix)}",
                "time_fdistribu",
            )
            id_run = extract_value_fromfile(gysfdistribu_lastfile, "id_run")
            print(f"Latest fdistribu file: {gysfdistribu_lastfile} at time {gysfdistribu_lasttime} for run {id_run}")

    except FileNotFoundError:
        print(f" -->> Error: Init config file {gysinitconfig_file} does not exist.", file=sys.stderr)
        sys.exit(1)

    return [gysinitconfig_file, gysfdistribu_lastfile]


def prepare_restart_files(execfile, run_yaml, resudir, init_args, nmpi=1):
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
        prepare_inputfiles_fromYAML(init_YAMLfile, initdir, IOfile_format, nmpi)
    elif init_args.is_dir():
        initdir = init_args.resolve()
        print(f"Initialisation from directory: {initdir}")
    else:
        print(f" -->> Error: {init_args} is neither an INIT_YAML file nor a folder.", file=sys.stderr)
        sys.exit(1)

    # Find the last Gysela files contained in initdir folder and copy them in resudir folder if initdir and resudir are not the same
    [gysinitconfig_file, gysfdistribu_lastfile] = find_restart_files(initdir, IOfile_suffix)
    gysfdistribu_files = fdistribu_rank_files(gysfdistribu_lastfile, IOfile_suffix)
    if len(gysfdistribu_files) != nmpi:
        # TODO: restart from a snapshot saved for a different number of MPI processes (redistribute the files)
        print(
            f" -->> Error: {fdistribu_prefix(gysfdistribu_lastfile, IOfile_suffix)} is saved for "
            f"{len(gysfdistribu_files)} MPI processes but the run uses {nmpi}.",
            file=sys.stderr,
        )
        sys.exit(1)
    if initdir.resolve() != resudir.resolve():
        print(f" -->> Copy {gysinitconfig_file} into {resudir}")
        shutil.copy(gysinitconfig_file, resudir)
        print(f" -->> Copy the {nmpi} files of {fdistribu_prefix(gysfdistribu_lastfile, IOfile_suffix)} into {resudir}")
        (resudir / FDISTRIBU_DIR).mkdir(exist_ok=True)
        for gysfdistribu_file in gysfdistribu_files:
            shutil.copy(gysfdistribu_file, resudir / FDISTRIBU_DIR)

    return [
        IOfile_suffix,
        resudir / gysinitconfig_filename,
        resudir / FDISTRIBU_DIR / gysfdistribu_lastfile.name,
    ]
