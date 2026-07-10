#!/usr/bin/env python3
"""
Script to submit and manage Gysela simulations.
Supports both interactive and batch modes for running Gysela jobs.
"""

import argparse
import os
import sys
import shutil
import subprocess
import yaml
from pathlib import Path

import rungys_utils as run_ut
import batch_utils as sub_ut


def run_gysela_and_restart(execfile, run_yaml, pdi_yaml, resudir, arch_config, nmpi, max_runs, id_run):
    """
    Run Gysela and handle restarts if needed.

    Args:
        execfile: Path to Gysela executable.
        run_yaml: Path to the run YAML file.
        pdi_yaml: Path to the PDI YAML file.
        resudir: Result directory.
        arch_config: Architecture configuration.
        nmpi: Number of MPI processes.
        max_runs: Maximum number of runs.
        id_run: Current run ID.

    Returns:
        None
    """
    while int(id_run) < max_runs:
        # Run Gysela
        run_cmd = f"{arch_config['run_cmd']} {nmpi} {execfile} run_gysela_tmp.yaml {pdi_yaml.name}"
        subprocess.run(run_cmd.split(), check=True)

        # Update restart files for next iteration
        [IOfile_suffix, gysinitconfig_file, gysfdistribu_lastfile] = run_ut.prepare_restart_files(
            execfile, run_yaml, resudir, resudir
        )

        # Update run_gysela_tmp.yaml with the new restart files
        with open("run_gysela_tmp.yaml", "r", encoding="utf-8") as f:
            run_data_tmp = yaml.safe_load(f)
        run_data_tmp["Input"]["initconfig_filename"] = gysinitconfig_file.name
        run_data_tmp["Input"]["fdistribu_filename"] = gysfdistribu_lastfile.name
        with open("run_gysela_tmp.yaml", "w", encoding="utf-8") as f:
            yaml.dump(run_data_tmp, f)

        # Update id_run for the next iteration
        [_, gysfdistribu_lastfile] = run_ut.find_restart_files(resudir, IOfile_suffix)
        id_run = run_ut.extract_value_fromfile(gysfdistribu_lastfile, "id_run")
        print(f"Current run: {int(id_run) + 1} / {max_runs}")

        if int(id_run) < max_runs:
            print(f"Restarting run {int(id_run) + 1}/{max_runs}...")


def submit_job(args):
    """
    Submit a Gysela job for execution.

    Args:
        args: Parsed command-line arguments containing:
            - execfile: Path to the Gysela executable.
            - run_yaml: Path to the RUN_YAML file.
            - pdi_yaml: Path to the PDI_YAML file (optional).
            - resudir: Result directory (optional).
            - init: Path to an INIT_YAML file or directory (optional).
            - arch: Architecture of submission.
            - nmpi: Number of MPI processes.
            - time: Wall time (HH:MM:SS).
            - jobname: Job name.

    Returns:
        None
    """

    # Store absolute paths
    execfile = args.execfile.resolve()
    run_yaml = args.run_yaml.resolve()

    # Define architecture config
    arch_config = sub_ut.ArchConfig.get_config(args.arch)

    # Set default values if not provided
    gyseladir = Path(str(execfile).split("/build")[0])
    pdi_yaml = args.pdi_yaml or gyseladir / "simulations/Gysela-TokamAxi/pdi_tokamaxi.yaml"
    case_name = run_ut.generate_case_filename(run_yaml, args.nmpi, arch_config["constraint"])
    wkdir = gyseladir / "wk"
    resudir = args.resudir or wkdir / f"{case_name}"
    resudir = resudir.resolve()
    init_args = args.init or resudir

    # Create result_folder
    run_ut.create_resu_folder(gyseladir, resudir)

    # Prepare the restart files (to start or restart a simulation)
    [IOfile_suffix, gysinitconfig_file, gysfdistribu_lastfile] = run_ut.prepare_restart_files(
        execfile, run_yaml, resudir, init_args
    )

    # Copy the YAML files in resudir
    shutil.copy(run_yaml, resudir)
    shutil.copy(run_yaml, resudir / "run_gysela_tmp.yaml")  # used for restart
    shutil.copy(pdi_yaml, resudir)
    os.chdir(resudir)

    # Run Gysela if the maximum of runs (max_runs) has not been reached
    with open(run_yaml, "r", encoding="utf-8") as f:
        run_data = yaml.safe_load(f)
        max_runs = run_data["Input"]["max_runs"]

    # Validation of the input parameter
    # TODO: Expand this, add colours, etc
    deltat = run_data["Algorithm"]["deltat"]
    for varname, value in run_data["Output"].items():
        if (deltat - 1e-6) > (value % deltat) > 1e-6:
            print(f" The period {varname} must be a multiple of {deltat=}")
            sys.exit(1)

    # Always prepare restart files and update run_gysela_tmp.yaml
    id_run = 1 + run_ut.extract_value_fromfile(gysfdistribu_lastfile, "id_run")
    print(f"Current run: {id_run} / {max_runs}")
    nb_restarts = max_runs - id_run
    if nb_restarts > 0:
        print(f" -->> The job will be automatically resubmitted {nb_restarts} time{'s' if nb_restarts>1 else ''}")
    elif nb_restarts < 0:
        print(f"The maximum number of runs has been reached ({id_run} >= {max_runs}).")
        return

    # Update run_gysela_tmp.yaml with the latest restart files
    with open("run_gysela_tmp.yaml", "r", encoding="utf-8") as f:
        run_data_tmp = yaml.safe_load(f)
    run_data_tmp["Input"]["initconfig_filename"] = gysinitconfig_file.name
    run_data_tmp["Input"]["fdistribu_filename"] = gysfdistribu_lastfile.name
    with open("run_gysela_tmp.yaml", "w", encoding="utf-8") as f:
        yaml.dump(run_data_tmp, f)

    if arch_config["submission_mode"] == "batch":
        # Submit the batch script
        batch_script_file = sub_ut.generate_batch_script(
            arch_config,
            args,
            gyseladir,
            resudir,
            execfile,
            "run_gysela_tmp.yaml",
            pdi_yaml,
            resudir_name=resudir.name,
        )
        shutil.copy(batch_script_file, wkdir)
        os.chdir(wkdir)
        sub_ut.submit_batch_script(args, Path(batch_script_file))
    else:
        # Interactive mode with auto-restart
        print("Running in interactive mode...")
        run_gysela_and_restart(execfile, run_yaml, pdi_yaml, resudir, arch_config, args.nmpi, max_runs, id_run)


def main():

    # Argument parsing
    parser = argparse.ArgumentParser(
        description="Default script to run Gysela",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run starting by the initialisation via a YAML init file
  python subgys.py ../build/simulations/Gysela-TokamAxi/Gysela-TokamAxi run_tokamaxi_RH_small.yaml --resudir D_RH_INIT --init=init_tokamaxi_RH_small.yaml
  
  # Run starting from an initialisation (or a simulation) stored in a folder (D_RH_INIT) 
  and saved in another folder (D_RH_SIMU)
  python subgys.py ../build/simulations/Gysela-TokamAxi/Gysela-TokamAxi run_tokamaxi_RH_small.yaml --resudir=D_RH_SIMU --init=D_RH_INIT

  # Run to continue a simulation in D_RH_SIMU 
  python subgys.py ../build/simulations/Gysela-TokamAxi/Gysela-TokamAxi run_tokamaxi_RH_small.yaml --resudir=D_RH_SIMU
 
  # Previous examples are for interactive runs. If you want to run on a HPC computer you have to specify the machine name and the number of MPI processes
  python subgys.py ../build-mi250/simulations/Gysela-TokamAxi/Gysela-TokamAxi run_tokamaxi_RH_small.yaml --resudir D_RH_INIT --init=init_tokamaxi_RH_small.yaml --arch=adastra_mi250 --nmpi=16
        """,
    )

    # --> Arguments for Gysela execution
    parser.add_argument("execfile", type=Path, help="Path to the Gysela executable.")
    parser.add_argument("run_yaml", type=Path, help="Path to the RUN_YAML file.")
    parser.add_argument("--pdi_yaml", type=Path, default=None, help="Path to the PDI_YAML file (optional).")
    parser.add_argument("--resudir", type=Path, default=None, help="Result directory (optional).")
    parser.add_argument(
        "--init",
        type=Path,
        default=None,
        help="Path to an INIT_YAML file or to a folder containing an initstate (optional).",
    )
    # --> Extracting the architecture from GX_ARCH is available
    if os.getenv("GX_ARCH") is not None:
        default_arch = os.getenv("GX_ARCH").replace("/", "_")
        if default_arch.endswith(".spack"):
            default_arch = default_arch[:-6]
        if "." in default_arch:
            parts = default_arch.split(".")
            default_arch = parts[-1] + "_" + parts[0]
    else:
        default_arch = "persee_v100"
    # --> Arguments for batch submission
    parser.add_argument(
        "--arch",
        type=str,
        default=default_arch,
        choices=list(sub_ut.ArchConfig.CONFIGS.keys()),
        help="Architecture of submission",
    )
    parser.add_argument("--nmpi", type=int, default=1, help="Number of MPI processes")
    parser.add_argument("--time", type=str, default="01:00:00", help="Wall time (HH:MM:SS)")
    parser.add_argument("--jobname", type=str, default="Gysela", help="Job name")
    args = parser.parse_args()

    submit_job(args)


if __name__ == "__main__":
    main()
