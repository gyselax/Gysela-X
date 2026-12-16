# SPDX-License-Identifier: MIT

"""
Created on 2025-01-03

 This python script create the initial file that is needed
 to run Gysela-X++ for the TokamAxi geometry.

@author: P. Donnel & V. Grandgirard & A. De Vora
"""

import math
import os
import re
import shutil
import subprocess
import sys
from argparse import ArgumentParser
from importlib.util import find_spec
from pathlib import Path

import xarray as xr
import yaml
from yaml.loader import SafeLoader

from gyselax.initialisation import init_distribution_function as init_fdistribu
from gyselax.initialisation import init_electric_potential as init_potential
from gyselax.initialisation import init_krook, init_magnetconfig
from gyselax.initialisation import plotting_initial_state as plotting
from gyselax.utils.function_utils import align_chunks, save_xarray_dataset
from gyselax.utils.output_layout import FDISTRIBU_DIR

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

# Set in the environment of the MPI processes launched by gys-init
LAUNCHED_ENV = "GYS_INIT_LAUNCHED"


def setup_init_parser(parser):
    """Setup the parser for the initialisation command."""
    parser.add_argument(
        "-i",
        "--input_file",
        action="store",
        nargs="?",
        default=Path(__file__).parent / "input_examples" / "init_TokamAxi_RH_small.yaml",
        type=Path,
        help="input YAML file (default: init_TokamAxi_RH_small.yaml)",
    )
    parser.add_argument(
        "-g",
        "--geometry",
        choices=["culham", "gvec"],
        default="culham",
        help="Choose geometry solver: culham (default) or gvec",
    )
    parser.add_argument(
        "--stellarator",
        action="store_true",
        help="Flag to generate files for a stellarator",
    )
    parser.add_argument(
        "-f",
        "--format_files",
        choices=["NetCDF", "HDF5"],
        default="NetCDF",
        help="output NetCDF or HDF5 files (default: NetCDF)",
    )
    parser.add_argument(
        "-o",
        "--output_folder",
        action="store",
        nargs="?",
        default=Path("."),
        type=Path,
        help="Folder to save the initialisation files ",
    )
    parser.add_argument("-p", "--plots", action="store_true", help="Activate plots")
    parser.add_argument(
        "-t",
        "--threads",
        action="store",
        default=None,
        type=int,
        help="Number of threads per process used to compute the distribution function "
        "(default: all the cores available to each process)",
    )
    parser.add_argument(
        "-c",
        "--chunk_size",
        action="store",
        default=128,
        type=int,
        help="Chunk size for tor1",
    )
    parser.add_argument(
        "-n",
        "--nprocs",
        action="store",
        default=None,
        type=int,
        help="Number of MPI processes of the simulation, i.e. number of distribution function files "
        "(default: number of processes when gys-init is launched with srun/mpirun, SLURM_NTASKS inside "
        "a SLURM job, 1 otherwise)",
    )
    parser.add_argument(
        "-N",
        "--nodes",
        action="store",
        default=None,
        type=int,
        help="Number of nodes used to write the files inside a SLURM allocation "
        "(default: all the nodes of the allocation, at most one per process)",
    )
    parser.add_argument(
        "--serial",
        action="store_true",
        help="Write all the files from the current process instead of launching MPI processes",
    )


def _slurm_cpus_per_node():
    """Number of CPUs per node of the current SLURM allocation."""
    for var in ("SLURM_JOB_CPUS_PER_NODE", "SLURM_CPUS_ON_NODE"):
        match = re.match(r"\d+", os.environ.get(var, ""))
        if match:
            return int(match.group())
    return os.cpu_count() or 1


def _without_options(argv, short, long):
    """Command-line arguments without the given option and its value."""
    kept = []
    skip = False
    for arg in argv:
        if skip:
            skip = False
        elif arg in (short, long):
            skip = True
        elif not (arg.startswith(f"{long}=") or (arg.startswith(short) and arg[len(short) :].isdigit())):
            kept.append(arg)
    return kept


def mpi_launch_command(args, nprocs):
    """
    Command launching gys-init on `nprocs` MPI processes, each one using all the cores left to it.

    Returns:
        list[str] or None: srun command inside a SLURM allocation, mpiexec command when mpiexec and
        mpi4py are available, None when gys-init must run in the current process (already launched
        with MPI, a single process, --serial)
    """
    if args.serial or nprocs == 1 or os.environ.get(LAUNCHED_ENV) or init_fdistribu.launcher_size() > 1:
        return None
    argv = _without_options(_without_options(sys.argv[1:], "-n", "--nprocs"), "-t", "--threads")
    gys_init = [sys.executable, "-m", "gyselax.gys_init", *argv, "-n", str(nprocs)]
    if os.environ.get("SLURM_JOB_ID") and shutil.which("srun"):
        allocation_nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", os.environ.get("SLURM_NNODES", "1")))
        nodes = min(args.nodes or allocation_nodes, nprocs)
        threads = args.threads or max(1, _slurm_cpus_per_node() // math.ceil(nprocs / nodes))
        srun = ["srun", f"--nodes={nodes}", f"--ntasks={nprocs}", f"--cpus-per-task={threads}"]
        return [*srun, *gys_init, "-t", str(threads)]
    if shutil.which("mpiexec") and find_spec("mpi4py"):
        threads = args.threads or max(1, (os.cpu_count() or 1) // nprocs)
        return ["mpiexec", "-n", str(nprocs), *gys_init, "-t", str(threads)]
    return None


def default_threads(mpi_size):
    """Number of cores available to the current process."""
    cpus_per_task = os.environ.get("SLURM_CPUS_PER_TASK", "")
    if cpus_per_task.isdigit():
        return int(cpus_per_task)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return max(1, (os.cpu_count() or 1) // mpi_size)


def compute_initial_state(args):
    """
    Compute the magnetic configuration, the fluid moments and the electric potential perturbation.

    Returns:
        dict: Datasets needed to write the initialisation files and the chunk sizes
    """
    chunk_size = args.chunk_size
    input_YAMLfile = args.input_file

    # Reading of the arguments
    print(f"Read {input_YAMLfile.name}")

    with open(input_YAMLfile, encoding="utf-8") as file:
        data = yaml.load(file, Loader=SafeLoader)
    mesh_data = data.get("Mesh", {})
    has_tor3 = "npts_tor3" in mesh_data

    if not has_tor3:
        chunks = {"species": 2, "tor1": chunk_size, "tor2": 64, "vpar": 64, "mu": 32}  # 256MB
    else:
        chunks = {"species": 1, "tor1": chunk_size, "tor2": 16, "tor3": 16, "vpar": 32, "mu": 32}  # 256MB

    # Verify chunks' alignment
    chunks = align_chunks(mesh_data, chunks)

    # Compute the magnetic configuration
    [
        ds_mesh,
        ds_species_info,
        ds_fluidmoments,
        ds_radialprofiles,
        ds_geometry,
        ds_magnetfield,
    ] = init_magnetconfig.init_all(input_YAMLfile, args.geometry, stellarator=args.stellarator, chunks=chunks)
    ds_magnetconfig = xr.merge([ds_mesh, ds_species_info, ds_radialprofiles, ds_geometry, ds_magnetfield])

    ds_magnetconfig = ds_magnetconfig.chunk({k: v for k, v in chunks.items() if k in ds_magnetconfig.dims})

    # Compute the initial electric potential perturbation
    da_potential, da_density_fluct = init_potential.perturbation_initialisation(
        ds_magnetconfig, ds_fluidmoments, input_YAMLfile
    )

    da_potential = da_potential.chunk({k: v for k, v in chunks.items() if k in da_potential.dims})
    da_density_fluct = da_density_fluct.chunk({k: v for k, v in chunks.items() if k in da_density_fluct.dims})

    ds_fluidmoments["density_fluct"] = da_density_fluct

    # Compute the krook profile
    ds_krook_profile = init_krook.compute_krook_profiles(ds_species_info, ds_geometry, input_YAMLfile)

    ds_diags = ds_fluidmoments
    ds_diags["time_init"] = 0.0

    return {
        "magnetconfig": ds_magnetconfig.compute(),
        "fluidmoments": ds_fluidmoments.compute(),
        "potential": da_potential,
        "density_fluct": da_density_fluct,
        "krook_profile": ds_krook_profile,
    }


def save_initconfig_and_plots(state, output_folder, output_suffix, plot_bool):
    """Save GyselaX_initconfig and the plots of the initial state."""
    ds_magnetconfig = state["magnetconfig"]
    ds_fluidmoments = state["fluidmoments"]

    # Plot if plot_bool is True
    if plot_bool:
        plotting.plot_init_profiles(ds_magnetconfig, ds_fluidmoments, output_folder)
        plotting.plot_magnetic_geometry(ds_magnetconfig, output_folder)
        plotting.plot_magnetic_field(ds_magnetconfig, output_folder)
        plotting.plot_electrostatic_potential(ds_magnetconfig, state["potential"], output_folder)
        plotting.plot_density_perturbation(ds_magnetconfig, state["density_fluct"], output_folder)

    output_initconfig_file = output_folder / f"GyselaX_initconfig{output_suffix}"
    save_xarray_dataset(ds_magnetconfig, output_initconfig_file)
    save_xarray_dataset(ds_fluidmoments, output_initconfig_file, update=True)
    save_xarray_dataset(state["krook_profile"], output_initconfig_file, update=True)


def scatter_from_root(comm, items):
    """Send one item to each process from process 0: unlike comm.scatter, the total size is not limited to 2 GiB."""
    if comm.Get_rank() != 0:
        return comm.recv(source=0)
    for dest in range(1, comm.Get_size()):
        comm.send(items[dest], dest=dest)
    return items[0]


def main(args=None):
    """
    Main function for initialisation.

    The distribution function is saved as one file per MPI process of the simulation. When run as a
    plain command for several processes, gys-init launches itself on as many MPI processes (see
    `mpi_launch_command`). Process 0 computes the magnetic configuration and saves GyselaX_initconfig,
    and the distribution function files are shared out between the processes, which write them in parallel.
    """
    if args is None:
        parser = ArgumentParser(description="Initialisation of GyselaX")
        setup_init_parser(parser)
        args = parser.parse_args()

    launch = mpi_launch_command(args, init_fdistribu.resolve_nprocs(args.nprocs))
    if launch is not None:
        print(f"--> Launching: {' '.join(launch)}", flush=True)
        sys.exit(subprocess.call(launch, env={**os.environ, LAUNCHED_ENV: "1"}))

    comm, mpi_rank, mpi_size = init_fdistribu.get_mpi_world()
    threads = args.threads or default_threads(mpi_size)
    output_folder = args.output_folder
    output_suffix = ".nc" if args.format_files == "NetCDF" else ".h5"

    state = None
    work_per_process = None
    if mpi_rank == 0:
        try:
            nprocs = init_fdistribu.resolve_nprocs(args.nprocs, mpi_size)
            (output_folder / FDISTRIBU_DIR).mkdir(parents=True, exist_ok=True)  # Create folders if they don't exist
            state = compute_initial_state(args)

            # Decompose the distribution function as the simulation does
            print(f"--> Distribution function written for {nprocs} MPI process{'es' if nprocs > 1 else ''}")
            if mpi_size == 1 and nprocs > 1 and not args.serial:
                print(
                    "--> No MPI launcher available (srun inside a SLURM allocation, or mpiexec with mpi4py): "
                    "all the files are written by this process"
                )
            inputs = init_fdistribu.fdistribu_inputs(state["magnetconfig"], state["fluidmoments"])
            work_per_process = [
                [init_fdistribu.fdistribu_local_inputs(inputs, r, nprocs) for r in range(w, nprocs, mpi_size)]
                for w in range(mpi_size)
            ]
            del inputs
        except Exception:
            if comm is not None:
                scatter_from_root(comm, [None] * mpi_size)
            raise

    my_files = scatter_from_root(comm, work_per_process) if comm is not None else work_per_process[0]
    if my_files is None:
        raise SystemExit("gys-init failed on process 0")
    del work_per_process

    init_fdistribu.write_fdistribu_per_process(
        my_files,
        output_folder / FDISTRIBU_DIR,
        comm=comm,
        prefix="GyselaX_fdistribu_d00000",
        suffix=output_suffix,
        threads=threads,
    )

    if mpi_rank == 0:
        save_initconfig_and_plots(state, output_folder, output_suffix, args.plots)


if __name__ == "__main__":
    main()
