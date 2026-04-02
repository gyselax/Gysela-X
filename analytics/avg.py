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

from gyselax.insitu.IPCA import Incremental_PCA

d = Deisa()

pca = Incremental_PCA(
    out_dir="/lus/work/CT5/gen2224/adevora/insitu-Gysela-X/wk/",
    var_name="fdistribu",
    n_components=2,
    features=["vpar", "mu"],
    field_dim='5'
)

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

    # ------------------------------------------------------------------

    f = xr.DataArray(data[0].dask.compute(), dims=('species','tor1','tor2','vpar','mu'))
    f_lazy = xr.DataArray(data[0].dask, dims=('species','tor1','tor2','vpar','mu'))
    timestep = int(data[0].t)

    # ------------------------------------------------------------------

    print(f"[DOREISA, {timestep}] : PREPARING VISUAL VERIFICATION", flush=True)

    f_approx_lazy = pca.reconstruct_array(f_lazy)

    slice_coords = dict(species=0, vpar=0, mu=0)

    orig_slice = f.isel(**slice_coords)
    recon_slice = f_approx_lazy.isel(**slice_coords).compute()

    error_slice = abs(orig_slice - recon_slice)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    orig_slice.plot.pcolormesh(ax=axes[0], cmap='RdBu')
    axes[0].set_title(f"Original (Iter {timestep})")

    recon_slice.plot.pcolormesh(ax=axes[1], cmap='RdBu')
    axes[1].set_title(f"Reconstructed (Iter {timestep})")

    error_slice.plot.pcolormesh(ax=axes[2], cmap='inferno')
    axes[2].set_title(f"Absolute Error (Iter {timestep})")

    figname = f"/lus/work/CT5/gen2224/adevora/insitu-Gysela-X/wk/fdistribu_compare_iter_{timestep}.png"
    plt.tight_layout()
    plt.savefig(figname)
    plt.close(fig)

    print(f"[DOREISA, {timestep}] Visual verification saved to {figname}", flush=True)

    # ------------------------------------------------------------------

    print(f"[DOREISA, {timestep}] : PARTIAL FIT ONGOING", flush=True)
    pca.partial_fit(f_lazy)

    # ------------------------------------------------------------------

    print(f"[DOREISA, {timestep}] : EVALUATION METRICS ONGOING", flush=True)
    start_eval = time.time()
    metrics = pca.evaluate_compression(f_lazy)
    end_eval = time.time()
    print(f"[DOREISA, {timestep}] METRICS: MSE = {metrics['MSE']:.4e} | "
          f"Rel_Err = {metrics['Relative_Error']:.2%} | "
          f"Max_Err = {metrics['Max_Abs_Error']:.4e} | "
          f"Time = {end_eval - start_eval:.2f}s", flush=True)

    # ------------------------------------------------------------------

    if timestep % 2 == 0:
        print(f"[DOREISA, {timestep}] SAVING PCA MODEL", flush=True) 
        pca.save_model(timestep)

    print(f"[DOREISA, {timestep}] START : {start_g} END : {end_c} DIFF : {end_c - start_g} AVG : {avg.item()}", flush = True)

    if timestep == 9:
        print(f"[DOREISA, LAST STEP]\nTIMINGS GRAPH: {timings_graph}\nTIMINGS COMPUTE: {timings_compute}", flush = True)

d.execute_callbacks()
