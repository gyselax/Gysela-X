"""
Configurations for different HPC architectures.
"""

import os
import subprocess


class ArchConfig:
    """Configuration for different architectures."""

    CONFIGS = {
        "local": {
            "arch_name": "local",
            "submission_mode": "interactive",
            "environment": "",
            "run_cmd": "mpirun -n",
        },
        "persee_v100": {
            "arch_name": "PV100",
            "submission_mode": "interactive",
            "environment": "gyselalibxx/toolchains/persee/v100/environment.sh",
            "run_cmd": "mpirun -n",
        },
        "persee_xeon": {
            "arch_name": "PXEON",
            "submission_mode": "interactive",
            "environment": "gyselalibxx/toolchains/persee/xeon/environment.sh",
            "run_cmd": "mpirun -n",
        },
        "adastra_genoa": {
            "arch_name": "ADGENOA",
            "submission_mode": "batch",
            "constraint": "GENOA",
            "max_rank_per_node": 8,
            "nthreads": 48,
            "thread_per_node": 384,
            "run_cmd": "srun -l --nodes={nodes} --ntasks-per-node={max_rank_per_node} --cpus-per-task={nthreads} --threads-per-core=2",
            "extra_env": {
                "OMP_DISPLAY_AFFINITY": "TRUE",
                "OMP_PROC_BIND": "CLOSE",
                "OMP_PLACES": "THREADS",
                "OMP_NUM_THREADS": "48",
            },
        },
        "adastra_mi250": {
            "arch_name": "ADMI250",
            "submission_mode": "batch",
            "constraint": "MI250",
            "max_rank_per_node": 8,
            "nthreads": 1,
            "thread_per_node": 128,
            "run_cmd": "rm logger.out\n(for i in {1..99999}; do sleep 10; rocm-smi | head -n 8 | tail -n 1 >> logger.out; done)&\nsrun --label --nodes={nodes} --ntasks={tasks} --ntasks-per-node={max_rank_per_node} --cpu-bind=none --mem-bind=none",
            "extra_sbatch": ["#SBATCH --mem=0"],
            "extra_env": {
                "MPICH_GPU_SUPPORT_ENABLED": "1",
            },
        },
        "lumi_mi250": {
            "arch_name": "LUMI250",
            "submission_mode": "batch",
            "partition": "standard-g",
            "max_rank_per_node": 8,
            "nthreads": 1,
            "thread_per_node": 128,
            "run_cmd": "srun --label --nodes={nodes} --ntasks={tasks} --ntasks-per-node={max_rank_per_node} --gpus-per-node={max_rank_per_node} --cpu-bind=none --mem-bind=none",
            "extra_sbatch": ["#SBATCH --mem=0"],
            "extra_env": {
                "MPICH_GPU_SUPPORT_ENABLED": "1",
            },
        },
    }

    @classmethod
    def get_config(cls, arch):
        """Get configuration for a specific architecture."""
        if arch not in cls.CONFIGS:
            raise ValueError(f"Unknown architecture: {arch}. Available: {list(cls.CONFIGS.keys())}")
        return cls.CONFIGS[arch]


# pylint: disable=inconsistent-return-statements


def get_active_project(interactive=False):
    """Get the active project for SLURM job submission.

    Priority:
    1. ACTIVE_PROJECT environment variable
    2. groups command output (filtered for project groups)
    3. Default fallback project

    Returns:
        str | None: The project identifier to use for SBATCH --account, or None for interactive runs.
    """
    if interactive:
        print("Running interactively.")
        return None  # No project needed for interactive runs

    # First try environment variable
    active_project = os.environ.get("ACTIVE_PROJECT")
    if active_project:
        return active_project

    # If not set, try using groups command
    try:
        result = subprocess.run(["groups"], capture_output=True, text=True, check=True)
        groups_output = result.stdout.strip()

        # Filter for project groups (on Lumi these typically start with "project_")
        project_groups = [g for g in groups_output.split() if g.startswith("project_")]

        if project_groups:
            return project_groups[0]

    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        # If no project found, raise an error
        raise ValueError(
            "Error: Project name has not been found. Please set ACTIVE_PROJECT environment variable or ensure you are in a project group."
        ) from exc


# pylint: disable=inconsistent-return-statements


def get_scratch_dir(active_project=None):
    """Get the scratch directory for job submission.

    Priority:
    1. SCRATCHDIR environment variable
    2. /scratch/project_<id> if it exists

    Returns:
        str | None: The scratch directory path, or None if not found.
    """
    # First try environment variable
    scratch_dir = os.environ.get("SCRATCHDIR")
    if scratch_dir:
        return scratch_dir

    # If not set, try /scratch/project_<id>
    if active_project is not None:
        potential_scratch = f"/scratch/{active_project}"
        if os.path.exists(potential_scratch):
            return potential_scratch
        else:
            return None  # Scratch directory does not exist for the active project
    else:
        return None  # No scratch directory found for the active project
