#!/usr/bin/env python3
"""
Script to automatically check if a Gysela simulation needs to be restarted and submit a new job if required.

This script is called at the end of a batch job to:
- Find the latest fdistribu file using `rungys_utils.find_restart_files`.
- Extract the current `id_run` value from the latest file.
- Compare `id_run` with `max_runs` from the YAML configuration.
- If `id_run < max_runs`, update `run_gysela_tmp.yaml` with the latest `fdistribu_filename` and submit a new job.
- If `id_run >= max_runs` or an error occurs, stop without restarting.

Usage:
    python check_and_restart.py <resudir> <batch_script_path>
"""

import subprocess
import sys
from pathlib import Path

import rungys_utils as run_ut
import yaml
from gyselax.initialisation.init_distribution_function import fdistribu_rank_filename


def check_and_restart(resudir, batch_script_path):
    """
    Check if a Gysela simulation needs to be restarted and submit a new job if required.

    Args:
        resudir (str): Path to the result directory containing simulation files.
        batch_script_path (str): Path to the batch script to submit (e.g., "go_D_RH_SIMU.cmd").

    Returns:
        bool: True if a new job was submitted, False otherwise (max runs reached or error).

    Raises:
        Exception: If an error occurs during file reading or YAML parsing, it is caught and logged.
    """
    try:
        resudir_path = Path(resudir)

        run_yaml_tmp = resudir_path / "run_gysela_tmp.yaml"
        if not run_yaml_tmp.exists():
            print("No run_gysela_tmp.yaml found. Stopping.")
            return False

        with open(run_yaml_tmp, "r", encoding="utf-8") as f:
            run_data = yaml.safe_load(f)
            max_runs = run_data["Input"]["max_runs"]

        [IOfile_suffix, _] = run_ut.check_file_format(run_data["Input"]["initconfig_filename"])
        gysfdistribu_prevfile = resudir_path / fdistribu_rank_filename(
            run_data["Input"]["fdistribu_filename"], 0, IOfile_suffix
        )
        id_run = 1 + run_ut.extract_value_fromfile(gysfdistribu_prevfile, "id_run")

        print(f"Current run: {id_run} / {max_runs}")

        if int(id_run) < max_runs:
            # Determine the new restart data
            [_, gysfdistribu_lastfile] = run_ut.find_restart_files(resudir_path, IOfile_suffix)

            if not gysfdistribu_lastfile.exists():
                print("No restart data found. Stopping.")
                return False

            id_run_rst = run_ut.extract_value_fromfile(gysfdistribu_lastfile, "id_run")

            if id_run_rst != id_run:
                print(f"This restart data was not written by the current run ({id_run_rst} != {id_run}). Stopping.")
                return False

            # Update run_gysela_tmp.yaml with the latest fdistribu_filename
            run_data["Input"]["fdistribu_filename"] = run_ut.fdistribu_prefix(gysfdistribu_lastfile, IOfile_suffix)

            with open(run_yaml_tmp, "w", encoding="utf-8") as f:
                yaml.dump(run_data, f)

            print(f"Restarting {batch_script_path}...")
            subprocess.run(["sbatch", batch_script_path], check=True)
            return True
        else:
            print("Maximum number of runs reached. Stopping.")
            return False

    except OSError as exc:
        raise OSError(f"Error during verification: {exc}. Stopping without restart.") from exc


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python check_and_restart.py <resudir> <batch_script_path>")
        sys.exit(1)
    check_and_restart(sys.argv[1], sys.argv[2])
