"""
Unified script to run or submit Gysela jobs.
Supports interactive runs and batch submissions for different architectures.
"""

import os
import subprocess


class ArchConfig:
    """Configuration for different architectures."""

    CONFIGS = {
        "persee_v100": {
            "submission_mode": "interactive",
            "environment": "gyselalibxx/toolchains/persee/v100/environment.sh",
            "constraint": "PV100",
            "run_cmd": "mpirun -n",
        },
        "persee_xeon": {
            "submission_mode": "interactive",
            "environment": "gyselalibxx/toolchains/persee/xeon/environment.sh",
            "constrainst": "PXEON",
            "run_cmd": "mpirun -n",
        },
        "adastra_genoa": {
            "submission_mode": "batch",
            "constraint": "GENOA",
            "max_rank_per_node": 8,
            "nthreads": 48,
            "thread_per_node": 384,
            "environment": "gyselalibxx/toolchains/genoa.gcc.adastra.spack/environment.sh",
            "run_cmd": "srun -l --nodes={nodes} --ntasks-per-node={max_rank_per_node} --cpus-per-task={nthreads} --threads-per-core=2",
            "extra_env": {
                "OMP_DISPLAY_AFFINITY": "TRUE",
                "OMP_PROC_BIND": "CLOSE",
                "OMP_PLACES": "THREADS",
                "OMP_NUM_THREADS": "48",
            },
        },
        "adastra_mi250": {
            "submission_mode": "batch",
            "constraint": "MI250",
            "max_rank_per_node": 8,
            "nthreads": 1,
            "thread_per_node": 128,
            "environment": "gyselalibxx/toolchains/mi250.hipcc.adastra.spack/environment.sh",
            "run_cmd": "srun --label --nodes={nodes} --ntasks={tasks} --ntasks-per-node={max_rank_per_node} --cpu-bind=none --mem-bind=none",
            "extra_sbatch": ["#SBATCH --mem=0"],
            "extra_env": {
                "MPICH_GPU_SUPPORT_ENABLED": "1",
                "BINDING_VARIANT": "Adastra_MI250_8TasksWith16ThreadsAnd1GPU",
            },
        },
    }

    @classmethod
    def get_config(cls, arch):
        """Get configuration for a specific architecture."""
        if arch not in cls.CONFIGS:
            raise ValueError(f"Unknown architecture: {arch}. Available: {list(cls.CONFIGS.keys())}")
        return cls.CONFIGS[arch]


def generate_batch_script(arch_config, args, gyseladir, resudir, execfile, run_yaml_file, pdi_yaml_file):
    """Generate SLURM batch script for job submission."""

    node_count = (args.nmpi + arch_config["max_rank_per_node"] - 1) // arch_config["max_rank_per_node"]
    active_project = os.environ.get("ACTIVE_PROJECT", "default_project")

    # Generate batch script content
    script_lines = [
        "#!/bin/bash",
        f'#SBATCH --account="{active_project}"',
        f'#SBATCH --job-name="{args.jobname}"',
        f'#SBATCH --constraint={arch_config["constraint"]}',
        f"#SBATCH --nodes={node_count}",
        "#SBATCH --exclusive",
        f"#SBATCH --time={args.time}",
        f"#SBATCH -o {args.jobname}.o.%j.out",
        f"#SBATCH -e {args.jobname}.e.%j.out",
    ]

    # Add extra SBATCH directives if present
    if "extra_sbatch" in arch_config:
        script_lines.extend(arch_config["extra_sbatch"])

    script_lines.extend(
        [
            "",
            "ulimit -s unlimited",
            "ulimit -c 0",
            "",
            f"source {gyseladir}/{arch_config['environment']}",
            "export KOKKOS_TOOLS_TIMER_JSON=1",
            "export KOKKOS_TOOLS_LIBS=libkp_memory_events.so",
            "export KOKKOS_TOOLS_LIBS=libkp_kernel_timer.so",
        ]
    )

    # Add extra environment variables
    for key, value in arch_config.get("extra_env", {}).items():
        script_lines.append(f"export {key}={value}")

    # Add the run command
    run_cmd = arch_config["run_cmd"].format(
        max_rank_per_node=arch_config["max_rank_per_node"],
        nodes=node_count,
        nthreads=arch_config["nthreads"],
        tasks=args.nmpi,
    )
    run_cmd += f" -- {execfile} {run_yaml_file} {os.path.basename(pdi_yaml_file)} 1>> {resudir}/Gysela.out 2>> {resudir}/Gysela.err"
    script_lines.extend(
        [
            "set +v",
            "",
            f"cp {args.run_yaml} {resudir}",
            f"cd {resudir}",
            run_cmd,
        ]
    )
    batch_script_lines = "\n".join(script_lines)

    # Write the script lines in a  batch script file
    batch_script_filename = f"go_{resudir.name}.cmd"
    with open(batch_script_filename, "w") as f:
        f.write(batch_script_lines)

    return batch_script_filename


def submit_batch_script(args, batch_script_filepath):
    """Submit a batch job for the specified architecture."""

    batch_script_filepath.chmod(0o755)

    # Submit job
    print(f"Submitting job: sbatch {batch_script_filepath.name}")
    subprocess.run(["sbatch", batch_script_filepath.name], check=True)
    print("\nJob submitted successfully!")
    print("Watch your job with: squeue -u $USER")
    print("Delete your job with: scancel JOB_ID")
