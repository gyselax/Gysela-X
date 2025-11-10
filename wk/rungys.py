#!/usr/bin/env python3
import argparse
import os
import shutil
import subprocess
import yaml  # PyYAML

from pathlib import Path
import subgys_utils as subutils


def main():

    # Argument parsing
    parser = argparse.ArgumentParser(description="Default script to run Gysela interactively.")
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
    args = parser.parse_args()

    # Store absolute paths
    execfile = args.execfile.resolve()
    run_yaml = args.run_yaml.resolve()

    # Set default values if not provided
    gyseladir = Path(str(execfile).split("/build")[0])
    pdi_yaml = args.pdi_yaml or Path(gyseladir / "simulations/Gysela-TokamAxi/pdi_tokamaxi.yaml")
    case_name = subutils.generate_case_filename(run_yaml)
    resudir = args.resudir or gyseladir / f"wk/{case_name}"
    resudir = resudir.resolve()
    init_args = args.init or resudir

    # Add paths of Gysela Python scripts in PYTHONPATH
    gyspythondir = gyseladir / "processing"
    os.environ["PYTHONPATH"] = (
        f"{gyspythondir}:{gyspythondir}/utils:{gyspythondir}/diagnostics:{os.environ.get('PYTHONPATH', '')}"
    )

    # Prepare the restart files (to start or restart a simulation)
    [IOfile_suffix, gysinitconfig_file, gysdiag_lastfile, gysfdistribu_lastfile] = subutils.prepare_restart_files(
        execfile, run_yaml, resudir, init_args
    )

    # Copy the YAML files in resudir
    shutil.copy(run_yaml, resudir)
    shutil.copy(run_yaml, resudir / "run_gysela_tmp.yaml")  # used for restart
    shutil.copy(pdi_yaml, resudir)
    os.chdir(resudir)

    # Compute the number of restart already performed
    nb_restart = subutils.extract_value_fromfile(gysfdistribu_lastfile, "nb_restart")

    # Run Gysela if the maximum of restart (max_restart) has not been reached
    with open(run_yaml, "r") as f:
        run_data = yaml.safe_load(f)
        max_restart = run_data["Input"]["max_restart"]

    if nb_restart >= max_restart:
        print(f" Number of restarts {nb_restart} has already reached the maximum restarts {max_restart}")
    else:
        while nb_restart < max_restart:
            nb_restart += 1
            print("nb_restart = ", nb_restart)

            # Find restart files
            [gysinitconfig_file, gysdiag_lastfile, gysfdistribu_lastfile] = subutils.find_restart_files(
                resudir, IOfile_suffix
            )

            # Update the YAML file
            run_data["Input"]["initconfig_filename"] = gysinitconfig_file.name
            run_data["Input"]["diags_filename"] = gysdiag_lastfile.name
            run_data["Input"]["fdistribu_filename"] = gysfdistribu_lastfile.name
            with open("run_gysela_tmp.yaml", "w") as f:
                yaml.dump(run_data, f)

            # Run Gysela
            subprocess.run([execfile, "run_gysela_tmp.yaml", pdi_yaml.name], check=True)


if __name__ == "__main__":
    main()
