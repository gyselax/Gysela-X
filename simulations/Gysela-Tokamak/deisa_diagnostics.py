"""In situ diagnostics of Gysela-Tokamak with deisa-dask, run next to the simulation.

The simulation side is set in pdi_tokamak_deisa.yaml. Each f received is acknowledged
with deisa.set once its diagnostics are written, which lets the simulation send the next one.
"""

from pathlib import Path

import dask.array as da
import xarray as xr
from deisa.dask import Deisa

OUTPUT_DIR = Path("diagnostics_deisa").resolve()
OUTPUT_DIR.mkdir(exist_ok=True)

deisa = Deisa()


@deisa.register("fdistribu", "vpar", "mu", precompute=False)
def density(fdistribu, vpar, mu):
    """density(species, tor3, tor1, tor2) = int f dvpar dmu, with the trapezoidal rule."""
    f = fdistribu[-1]  # f(species, tor3, tor1, tor2, vpar, mu), a dask array
    it = int(f.t)
    try:
        # Trapezoidal rule along mu: sum over the cells of (f_left + f_right) / 2 * dmu
        f_mu = ((f[..., :-1] + f[..., 1:]) / 2 * da.diff(mu[-1])).sum(axis=-1)
        # Then along vpar
        n = ((f_mu[..., :-1] + f_mu[..., 1:]) / 2 * da.diff(vpar[-1])).sum(axis=-1)

        # to_netcdf computes n on the Dask workers
        xr.Dataset(
            {"density": (("species", "tor3", "tor1", "tor2"), n)},
            attrs={"iter_glob": it},
        ).to_netcdf(OUTPUT_DIR / f"density_it{it:06d}.nc")
    finally:
        # Acknowledged even on failure, so that the simulation keeps sending f
        deisa.set("density_done", 1, it)


deisa.execute_callbacks()
