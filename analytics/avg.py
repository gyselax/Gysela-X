import asyncio
import numpy as np
import os
import time

import dask.array as da
import dask
import xarray as xr
import matplotlib.pyplot as plt
from deisa.ray.window_handler import Deisa
from deisa.ray.types import WindowSpec, DeisaArray

d = Deisa()

result = []
timings_graph = []
timings_compute = []
@d.callback(WindowSpec("data"))
def simulation_callback(
    data: list[DeisaArray]
    ):

    start_g = time.time()
    avg = data[0].dask.mean()
    end_g = time.time()

    time_info = (start_g, end_g, end_g - start_g)
    timings_graph.append(time_info)

    start_c = time.time()
    avg = avg.compute()
    end_c = time.time()

    time_info = (start_c, end_c, end_c - start_c)
    timings_compute.append(time_info)

    f = xr.DataArray(data[0].dask.compute(), dims=('species','tor1','tor2','vpar','mu'))
    print(f"[DOREISA, {data[0].t}] FDISTRIBU DASK ARRAY : {data[0].dask}", flush=True)

    da2d = f.isel(species=0, vpar=0, mu=0)
    ax = plt.subplot()
    da2d.plot.pcolormesh(ax=ax, cmap='RdBu')
    figname = f"/lus/work/CT5/gen2224/adevora/insitu-Gysela-X/wk/fdistribu_iter_{data[0].t}.png"
    plt.savefig(figname)
    plt.close(ax.figure)

    print(f"[DOREISA, {data[0].t}] START : {start_g} END : {end_c} DIFF : {end_c - start_g} AVG : {avg.item()}", flush = True)
    print(f"[DOREISA] Saving to {figname}", flush = True)

    if data[0].t == 9:
        print(f"[DOREISA, LAST STEP]\nTIMINGS GRAPH: {timings_graph}\nTIMINGS COMPUTE: {timings_compute}", flush = True)

d.execute_callbacks()
