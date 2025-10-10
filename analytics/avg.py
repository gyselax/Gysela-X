import asyncio
import numpy as np
import os
import time

import dask.array as da
from doreisa.head_node import init
from doreisa.window_api import ArrayDefinition, run_simulation

init()

result = []
timings_graph = []
timings_compute = []
def simulation_callback(
    data: list[da.Array], 
    timestep: int
    ):

    start_g = time.time()
    avg = data[0].mean()
    end_g = time.time()

    time_info = (start_g, end_g, end_g - start_g)
    timings_graph.append(time_info)

    start_c = time.time()
    avg = avg.compute()
    end_c = time.time()

    time_info = (start_c, end_c, end_c - start_c)
    timings_compute.append(time_info)

    print(f"[DOREISA, {timestep}] START : {start_g} END : {end_c} DIFF : {end_c - start_g} AVG : {avg.item()}", flush = True)

    if timestep == 9:
        print(f"[DOREISA, LAST STEP]\nTIMINGS GRAPH: {timings_graph}\nTIMINGS COMPUTE: {timings_compute}", flush = True)


print("[DOREISA, {timestep}] Analytics initialized, registering to SIM!", flush = True)
run_simulation(
    simulation_callback,
    [
        ArrayDefinition("data", window_size=1),
    ],
    max_iterations=10,
)
