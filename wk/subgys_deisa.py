#!/usr/bin/env python3
"""
Submit Gysela-Tokamak on Adastra MI250 with in situ diagnostics computed by deisa-dask.

Usage:
  python subgys_deisa.py <run_yaml> --nmpi=<nmpi> --resudir=<resudir> --init=<init>

  <run_yaml>  run YAML file, e.g. ../simulations/Gysela-Tokamak/RH/run_Tokamak_RH_small.yaml
  <nmpi>      number of MPI processes, 8 per node (one per GPU)
  <resudir>   result directory (default: wk/<case name>)
  <init>      init YAML file or folder with an initial state (omit to continue the run in <resudir>)

  Optional: --time=<HH:MM:SS> (default 01:00:00), --jobname=<name> (default Gysela).

The executable is the Gysela-Tokamak built in build*/ of this repository (there must be only one),
and the PDI file is simulations/Gysela-Tokamak/pdi_tokamak_deisa.yaml.

Layout of each MI250 node (8 GCDs, 8 CCDs of 8 cores):
  - 8 MPI ranks: rank i drives GCD i and is pinned to the first core of the CCD closest to it;
  - 4 Dask workers: worker w is pinned to the 14 remaining cores of CCDs 2w and 2w+1.
The Dask scheduler and the analytics (deisa_diagnostics.py) run on the first node.
"""

import sys
from pathlib import Path

import arch_config as arch_ut
import subgys

GYSELADIR = Path(__file__).resolve().parents[1]
SIMDIR = GYSELADIR / "simulations/Gysela-Tokamak"

if len(sys.argv) < 2 or "-h" in sys.argv or "--help" in sys.argv:
    print(__doc__)
    sys.exit()

executables = sorted(GYSELADIR.glob("build*/simulations/Gysela-Tokamak/Gysela-Tokamak"))
if len(executables) != 1:
    sys.exit(f"Expected one Gysela-Tokamak in {GYSELADIR}/build*/, found {len(executables)}: {' '.join(map(str, executables))}")
sys.argv.insert(1, str(executables[0]))

# All steps share the nodes (--overlap, -c covering the whole node) and are pinned with numactl.
# {nodes}, {tasks} and {max_rank_per_node} are filled in by batch_utils.generate_batch_script.

# MPI rank i is pinned to SIM_CORES[i]. batch_utils appends "-- <executable> <args>" to this command,
# and numactl takes "--" as the end of its options.
SIM_CORES = "48 56 16 24 0 8 32 40"
run_simulation = (
    "srun --label --overlap --nodes={nodes} --ntasks={tasks} --ntasks-per-node={max_rank_per_node} -c 16"
    " --cpu-bind=none --mem-bind=none"
    f" bash -c 'CORES=({SIM_CORES}); exec numactl --localalloc --physcpubind=${{{{CORES[$SLURM_LOCALID]}}}} \"$@\"' gysela"
)

# Worker w (SLURM_LOCALID) owns CCDs 2w and 2w+1, i.e. cores 16w to 16w+15, minus the simulation cores 16w and 16w+8
run_workers = (
    "srun --overlap --nodes={nodes} --ntasks-per-node=4 -c 32 --cpu-bind=none --mpi=none"
    " bash -c 'c=$((16*SLURM_LOCALID));"
    " exec numactl --localalloc --physcpubind=$((c+1))-$((c+7)),$((c+9))-$((c+15))"
    " dask worker --nworkers 1 --nthreads 14 --memory-limit 48GiB"
    " --interface hsn0 --local-directory /tmp --scheduler-file=scheduler.json'"
    " > dask_workers.log 2>&1 &"
)

arch_ut.ArchConfig.CONFIGS["adastra_mi250_deisa"] = {
    **arch_ut.ArchConfig.CONFIGS["adastra_mi250"],
    "run_cmd": run_simulation,
    "pre_run": [
        f"cp {SIMDIR}/deisa_diagnostics.py .",
        # Dask scheduler, on node 0
        "rm -f scheduler.json",
        "taskset -c 1-7 dask scheduler --scheduler-file=scheduler.json --interface hsn0 > dask_scheduler.log 2>&1 &",
        "SCHEDULER_PID=$!",
        "while [ ! -f scheduler.json ]; do sleep 1; done",
        "export DEISA_DASK_SCHEDULER_ADDRESS=$(jq -r .address scheduler.json)",
        # Dask workers, on all nodes
        run_workers,
        "WORKERS_PID=$!",
        # Analytics, on node 0
        "taskset -c 1-7 python3 deisa_diagnostics.py > deisa_diagnostics.out 2>&1 &",
        "ANALYTICS_PID=$!",
    ],
    "post_run": [
        "wait $ANALYTICS_PID",
        "kill $WORKERS_PID $SCHEDULER_PID",
    ],
}

# argparse keeps the last occurrence of an option
sys.argv += ["--arch", "adastra_mi250_deisa", "--pdi_yaml", str(SIMDIR / "pdi_tokamak_deisa.yaml")]
subgys.main()
