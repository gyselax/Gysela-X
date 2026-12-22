"""
Batch utilities for Gysela job submission.
Supports SLURM batch script generation and submission for different architectures.
"""

import os
import subprocess

import arch_config as arch_ut


def generate_batch_script(
    arch_config,
    args,
    gyseladir,
    resudir,
    execfile,
    run_yaml_file,
    pdi_yaml_file,
    resudir_name=None,
    init_cmd=None,
    initconfig_file=None,
):
    """
    Generate SLURM batch script for job submission.

    When init_cmd is given, the job first runs it to compute the initial state, unless initconfig_file
    already exists (resubmitted jobs of the same simulation).
    """

    node_count = (args.nmpi + arch_config["max_rank_per_node"] - 1) // arch_config["max_rank_per_node"]
    active_project = arch_ut.get_active_project()

    # Generate batch script content
    script_lines = [
        "#!/bin/bash",
        f"#SBATCH --account={active_project}",
        f'#SBATCH --job-name="{args.jobname}"',
    ]

    # Add constraint or partition directive based on architecture
    if "constraint" in arch_config:
        script_lines.append(f'#SBATCH --constraint={arch_config["constraint"]}')
    elif "partition" in arch_config:
        script_lines.append(f'#SBATCH --partition={arch_config["partition"]}')

    script_lines.extend(
        [
            f"#SBATCH --nodes={node_count}",
            "#SBATCH --exclusive",
            f"#SBATCH --time={args.time}",
            f"#SBATCH -o {args.jobname}.o.%j.out",
            f"#SBATCH -e {args.jobname}.e.%j.out",
        ]
    )

    # Add extra SBATCH directives if present
    if "extra_sbatch" in arch_config:
        script_lines.extend(arch_config["extra_sbatch"])

    script_lines.extend(
        [
            "",
            "ulimit -s unlimited",
            "ulimit -c 0",
            "",
            "export KOKKOS_TOOLS_TIMER_JSON=1",
            "#export KOKKOS_TOOLS_LIBS=libkp_memory_events.so",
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
            f"cd {resudir}",
        ]
    )
    if init_cmd is not None:
        script_lines.extend(
            [
                f"if [ ! -f {initconfig_file} ]; then",
                f"    {init_cmd} 1>> {resudir}/gys_init.out 2>> {resudir}/gys_init.err || exit 1",
                "fi",
            ]
        )
    # Optional commands run around the simulation (e.g. in situ analytics)
    script_lines.extend(line.format(nodes=node_count) for line in arch_config.get("pre_run", []))
    script_lines.append(run_cmd)
    script_lines.extend(line.format(nodes=node_count) for line in arch_config.get("post_run", []))
    script_lines.extend(
        [
            "",
            "# Auto-restart check",
            f"cd {gyseladir}/wk",
            f"python3 check_and_restart.py {resudir} go_{resudir_name or resudir.name}.cmd",
            "",
        ]
    )
    batch_script_lines = "\n".join(script_lines)

    # Write the script lines in a  batch script file
    batch_script_filename = f"go_{resudir_name or resudir.name}.cmd"
    with open(batch_script_filename, "w", encoding="utf-8") as f:
        f.write(batch_script_lines)

    return batch_script_filename


def submit_batch_script(args, batch_script_filepath):
    """Submit a batch job for the specified architecture."""

    batch_script_filepath.chmod(0o755)

    # Submit job
    print(f"Submitting job: sbatch {batch_script_filepath.name}")
    subprocess.run(["sbatch", batch_script_filepath.name], check=True)
    print()
    print("Job submitted successfully!")
    print("Do not recompile the executable before the job has started!")
    print("Watch your job with: squeue -u $USER")
    print("Delete your job with: scancel JOB_ID")
