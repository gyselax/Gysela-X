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
            # Paramètres de topologie In Situ
            "insitu": {
                "ray_head_threads": 192,
                "analytics_threads": 192,
                "ray_worker_threads": 48,
                "sim_ranks_per_node": 4,  # Rangs réduits pour laisser de la place à Ray (1 rank pour ray, et puissance de deux pour la simulation) 
                "pdi_install": "pdi-1.9.3/install",
                "python_env": "doreisa-env/bin/activate",
                "analytics_cmd": "python3 {gyseladir}/analytics/avg.py",
            }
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


def generate_insitu_batch_script(arch_config, args, gyseladir, resudir, execfile, run_yaml_file, pdi_yaml_file):
    """Generate SLURM batch script for in situ job submission (Ray + Deisa + Simulation)."""

    insitu_cfg = arch_config.get("insitu", {})
    if not insitu_cfg:
        raise ValueError(f"In situ configuration is missing for architecture '{args.arch}'.")

    # Fetch configuration
    ray_head_threads = insitu_cfg.get("ray_head_threads", 192)
    analytics_threads = insitu_cfg.get("analytics_threads", 192)
    ray_worker_threads = insitu_cfg.get("ray_worker_threads", 48)
    sim_ranks_per_node = insitu_cfg.get("sim_ranks_per_node", 4)
    nthreads = arch_config.get("nthreads", 48)

    pdi_install = gyseladir / insitu_cfg.get("pdi_install", "pdi-1.9.3/install")
    py_env = gyseladir / insitu_cfg.get("python_env", "doreisa-env/bin/activate")

    # Analytics command can be overridden by user argument
    analytics_cmd_template = args.analytics_cmd if args.analytics_cmd else insitu_cfg.get("analytics_cmd", "python3 {gyseladir}/analytics/avg.py")
    analytics_cmd = analytics_cmd_template.format(gyseladir=gyseladir)

    # Topology Math: 1 Head Node + N Simulation Nodes
    sim_nodes = (args.nmpi + sim_ranks_per_node - 1) // sim_ranks_per_node
    total_nodes = sim_nodes + 1
    active_project = os.environ.get("ACTIVE_PROJECT", "default_project")

    # Creating the bash script using an f-string
    script = f"""#!/bin/bash
#SBATCH --account="{active_project}"
#SBATCH --job-name="{args.jobname}_insitu"
#SBATCH --constraint={arch_config['constraint']}
#SBATCH --nodes={total_nodes}
#SBATCH --exclusive
#SBATCH --time={args.time}
#SBATCH -o {args.jobname}_insitu.o.%j.out
#SBATCH -e {args.jobname}_insitu.e.%j.out

set -euo pipefail
ulimit -s unlimited
ulimit -c 0

# ----------------- ENV -----------------
unset SLURM_EXCLUSIVE
export SLURM_OVERLAP=1
export SLURM_EXACT=1
source {gyseladir}/{arch_config['environment']}

export KOKKOS_TOOLS_LIBS=libkp_kernel_timer.so
export OMP_DISPLAY_AFFINITY=TRUE
export OMP_PROC_BIND=CLOSE
export OMP_PLACES=THREADS
export OMP_NUM_THREADS={nthreads}

# Python env
source {py_env}

# PDI runtime
set +u
source {pdi_install}/share/pdi/env.sh || true
set -u
export LD_LIBRARY_PATH={pdi_install}/lib64:${{LD_LIBRARY_PATH:-}}
export PDI_PLUGIN_PATH={pdi_install}/lib64/pdi/plugins_1.9.3

# Ensure libpython is visible at runtime
py_libdir=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR") or sysconfig.get_config_var("LIBPL") or "")')
if [ -n "$py_libdir" ]; then
  export LD_LIBRARY_PATH="$py_libdir:${{LD_LIBRARY_PATH:-}}"
fi

# ----------------- PREP -----------------
cd {resudir}
mkdir -p ./errors

echo "Discovering node layout..."
NODES_STRING=$(scontrol show hostnames $SLURM_JOB_NODELIST)
readarray -t NODES <<< "$NODES_STRING"
TOTAL_NODES=${{#NODES[@]}}
if [[ ${{TOTAL_NODES}} -le 1 ]]; then
  echo "Need at least 2 nodes (1 head + >=1 sim)"; exit 1
fi
HEAD_NODE=${{NODES[0]}}
SIM_NODES=("${{NODES[@]:1}}")
N_SIM_NODES=${{#SIM_NODES[@]}}
SIM_NODELIST=$(IFS=,; echo "${{SIM_NODES[*]}}")

echo "HEAD_NODE     : ${{HEAD_NODE}}"
echo "SIM_NODELIST  : ${{SIM_NODELIST}}"

# ------------- RAY HEAD -----------------
echo "Starting Ray HEAD on ${{HEAD_NODE}} ..."
HEAD_NODE_IP=$(srun --nodes=1 --nodelist="${{HEAD_NODE}}" --ntasks=1 bash -lc '
  ip -o -4 addr show hsn0  2>/dev/null | awk "{{print \\$4}}" | cut -d/ -f1 \\
  || ip -o -4 addr show bond0 2>/dev/null | awk "{{print \\$4}}" | cut -d/ -f1 \\
  || hostname -I | awk "{{print \\$1}}"
')
RAY_PORT=4242
HEAD_ADDRESS=${{HEAD_NODE_IP}}:${{RAY_PORT}}

export HEAD_NODE_IP
export RAY_PORT
export HEAD_ADDRESS

srun --cpu-bind=verbose,core \\
     --nodes=1 \\
     --nodelist="${{HEAD_NODE}}" \\
     --ntasks=1 \\
     --cpus-per-task={ray_head_threads} \\
     --threads-per-core=2 \\
     bash -lc '
  ulimit -n 65535
  export OPENBLAS_NUM_THREADS=1
  source {py_env}
  export LD_LIBRARY_PATH={pdi_install}/lib64:$LD_LIBRARY_PATH
  export PDI_PLUGIN_PATH={pdi_install}/lib64/pdi/plugins_1.9.3
  py_libdir=$(python3 -c "import sysconfig; print(sysconfig.get_config_var(\\"LIBDIR\\") or sysconfig.get_config_var(\\"LIBPL\\") or \\"\\")")
  [ -n "$py_libdir" ] && export LD_LIBRARY_PATH="$py_libdir:$LD_LIBRARY_PATH"

  ray start --head --num-cpus={ray_head_threads} --node-ip-address=$HEAD_NODE_IP --port=$RAY_PORT --disable-usage-stats --block
' 2>./errors/ray-head.e &

sleep 25

# ------------- ANALYTICS ----------------
echo "Starting Analytics on HEAD ({analytics_threads} CPUs) ..."
srun --cpu-bind=verbose,core \\
     --nodes=1 \\
     --nodelist="${{HEAD_NODE}}" \\
     --ntasks=1 \\
     --cpus-per-task={analytics_threads} \\
     --threads-per-core=2 \\
     bash -lc '
  set -euo pipefail
  source {py_env}
  export LD_LIBRARY_PATH={pdi_install}/lib64:$LD_LIBRARY_PATH
  export PDI_PLUGIN_PATH={pdi_install}/lib64/pdi/plugins_1.9.3
  py_libdir=$(python3 -c "import sysconfig; print(sysconfig.get_config_var(\\"LIBDIR\\") or sysconfig.get_config_var(\\"LIBPL\\") or \\"\\")")
  [ -n "$py_libdir" ] && export LD_LIBRARY_PATH="$py_libdir:$LD_LIBRARY_PATH"

  eval "{analytics_cmd}"
' 2>./errors/analytics.e 1>GyselaAxiAnalytics.out &

ANALYTICS_PID=$!
sleep 10

# ------------- RAY WORKERS --------------
echo "Starting Ray WORKERS on simulation nodes ..."
srun --cpu-bind=verbose,core \\
     --nodes="${{N_SIM_NODES}}" \\
     --nodelist="${{SIM_NODELIST}}" \\
     --ntasks-per-node=1 \\
     --cpus-per-task={ray_worker_threads} \\
     --threads-per-core=2 \\
     bash -lc '
  set -euo pipefail
  ulimit -n 65535
  export OPENBLAS_NUM_THREADS=1
  source {py_env}
  export LD_LIBRARY_PATH={pdi_install}/lib64:$LD_LIBRARY_PATH
  source {gyseladir}/{arch_config['environment']}
  py_libdir=$(python3 -c "import sysconfig; print(sysconfig.get_config_var(\\"LIBDIR\\") or sysconfig.get_config_var(\\"LIBPL\\") or \\"\\")")
  [ -n "$py_libdir" ] && export LD_LIBRARY_PATH="$py_libdir:$LD_LIBRARY_PATH"

  node_ip=$( ip -o -4 addr show hsn0  2>/dev/null | awk "{{print \\$4}}" | cut -d/ -f1 \\
             || ip -o -4 addr show bond0 2>/dev/null | awk "{{print \\$4}}" | cut -d/ -f1 \\
             || hostname -I | awk "{{print \\$1}}" )

  ray start --address $HEAD_ADDRESS --num-cpus={ray_worker_threads} --node-ip-address="$node_ip" --block
' 2>./errors/ray-workers.e &

sleep 20

# ------------- SIMULATION ---------------
echo "Launching GYSELA on simulation nodes ..."
SIM_MASTER_NODE="${{SIM_NODES[0]}}"
SIM_MASTER_IP=$(srun --nodes=1 --nodelist="${{SIM_MASTER_NODE}}" --ntasks=1 bash -lc '
  ip -o -4 addr show hsn0  2>/dev/null | awk "{{print \\$4}}" | cut -d/ -f1 \\
  || ip -o -4 addr show bond0 2>/dev/null | awk "{{print \\$4}}" | cut -d/ -f1 \\
  || hostname -I | awk "{{print \\$1}}"
')
DEISA_MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')

export DEISA_MASTER_PORT
export SIM_MASTER_IP

srun --cpu-bind=verbose,core \\
     --nodes="${{N_SIM_NODES}}" \\
     --nodelist="${{SIM_NODELIST}}" \\
     --ntasks-per-node={sim_ranks_per_node} --cpus-per-task={nthreads} \\
     --threads-per-core=2 \\
     bash -lc '
  set -euo pipefail
  cd {resudir}
  source {py_env}
  export LD_LIBRARY_PATH={pdi_install}/lib64:$LD_LIBRARY_PATH
  source {gyseladir}/{arch_config['environment']}

  export OMP_PROC_BIND=CLOSE
  export OMP_PLACES=threads
  export OMP_NUM_THREADS={nthreads}

  export DEISA_MASTER_ADDR="$SIM_MASTER_IP"
  export DEISA_MASTER_PORT="$DEISA_MASTER_PORT"

  exec {execfile} {run_yaml_file} {os.path.basename(pdi_yaml_file)}
' 1>Gysela.out 2>Gysela.err

echo "Simulation finished. Waiting for analytics to complete..."
wait $ANALYTICS_PID || true
echo "Analytics finished."

# ------------- TEARDOWN -----------------
echo "Stopping Ray head..."
srun --nodes=1 --nodelist="${{HEAD_NODE}}" --ntasks=1 bash -lc 'ray stop' || true
"""

    batch_script_filename = f"go_{resudir.name}_insitu.cmd"
    with open(batch_script_filename, "w") as f:
        f.write(script)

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
