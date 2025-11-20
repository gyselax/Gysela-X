#!/usr/bin/env python3

import argparse
import os
import shutil
import yaml
from pathlib import Path
from rungys import run_interactive

import rungys_utils as run_ut
import subgys_utils as sub_ut


def submit_job(args):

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

    # Add paths of Gysela Python scripts in PYTHONPATH
    gyspythondir = gyseladir / "processing"
    os.environ["PYTHONPATH"] = (
        f"{gyspythondir}:{gyspythondir}/utils:{gyspythondir}/diagnostics:{os.environ.get('PYTHONPATH', '')}"
    )

    # Prepare the restart files (to start or restart a simulation)
    [IOfile_suffix, gysinitconfig_file, gysdiag_lastfile, gysfdistribu_lastfile] = run_ut.prepare_restart_files(
        execfile, run_yaml, resudir, init_args
    )

    # Copy the YAML files in resudir
    shutil.copy(run_yaml, resudir)
    shutil.copy(run_yaml, resudir / "run_gysela_tmp.yaml")  # used for restart
    shutil.copy(pdi_yaml, resudir)
    os.chdir(resudir)

    # Compute the number of restart already performed
    nb_restart = run_ut.extract_value_fromfile(gysfdistribu_lastfile, "nb_restart")

    # Run Gysela if the maximum of restart (max_restart) has not been reached
    with open(run_yaml, "r") as f:
        run_data = yaml.safe_load(f)
        max_restart = run_data["Input"]["max_restart"]

    if nb_restart >= max_restart:
        print(f" Number of restarts {nb_restart} has already reached the maximum restarts {max_restart}")
    else:
        nb_restart += 1
        print("nb_restart = ", nb_restart)

        # Find restart files
        [gysinitconfig_file, gysdiag_lastfile, gysfdistribu_lastfile] = run_ut.find_restart_files(
            resudir, IOfile_suffix
        )

        # Update the YAML file
        run_data["Input"]["initconfig_filename"] = gysinitconfig_file.name
        run_data["Input"]["diags_filename"] = gysdiag_lastfile.name
        run_data["Input"]["fdistribu_filename"] = gysfdistribu_lastfile.name
        with open("run_gysela_tmp.yaml", "w") as f:
            yaml.dump(run_data, f)

        # Submit the batch script
        batch_script_file = sub_ut.generate_batch_script(
            arch_config, args, gyseladir, resudir, execfile, "run_gysela_tmp.yaml", pdi_yaml
        )
        shutil.copy(batch_script_file, wkdir)
        os.chdir(wkdir)
        sub_ut.submit_batch_script(args, Path(batch_script_file))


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
    # --> Arguments for batch submission
    parser.add_argument(
        "--arch",
        type=str,
        choices=list(sub_ut.ArchConfig.CONFIGS.keys()),
        help="Architecture for batch submission (if not set, runs interactively)",
    )
    parser.add_argument("--nmpi", type=int, help="Number of MPI processes")
    parser.add_argument("--time", type=str, default="01:00:00", help="Wall time (HH:MM:SS)")
    parser.add_argument("--jobname", type=str, default="Gysela", help="Job name")
    args = parser.parse_args()

    # Determine mode: batch submission or interactive
    if args.arch:
        if not args.nmpi:
            parser.error("--nmpi is required when --arch is specified")
        submit_job(args)
    else:
        # Interactive mode (no architecture specified)
        print("Running in interactive mode...")
        run_interactive(args)


if __name__ == "__main__":
    main()
