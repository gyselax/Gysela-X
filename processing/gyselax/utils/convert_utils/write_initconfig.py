"""Write GyselaX_initconfig.nc.

Implements: grids, species masses/charges, R0/kappa/delta/beta,
safety_factor, R_coord/Z_coord, density_init/temperature_init/Upar_init.

Omitted: metric tensors,
B field components, dPsidr_tor1, current_tor1, pressure_tor1, Ns_min,
Ts_min.
"""

import numpy as np
import netCDF4 as nc

from gyselax.utils.convert_utils import grids


def build_initconfig(
    rg,
    thetag,
    vparg,
    mug,
    minor_radius,
    R0,
    kappa,
    delta,
    *,
    beta,
    safety_factor,
    masses,
    charges,
    ns0,
    Ts0,
    R_2d,
    Z_2d,
    time_init,
    out_path,
    progress=print,
):
    """R_2d, Z_2d on-disk shape (theta, r). ns0/Ts0: list per species, shape (Nr+1,)."""
    n_species = len(masses)
    grid = grids.diag_grids(rg, thetag, minor_radius)
    n1, n2 = grid["tor1"].size, grid["tor2"].size

    R_2d = R_2d[:-1, :]
    Z_2d = Z_2d[:-1, :]

    if R_2d.shape != (n2, n1):
        raise ValueError(f"R_2d shape {R_2d.shape} != expected ({n2}, {n1})")

    density_init = np.stack([np.broadcast_to(n[:, None], (n1, n2)) for n in ns0])
    temperature_init = np.stack([np.broadcast_to(t[:, None], (n1, n2)) for t in Ts0])
    upar_init = np.zeros_like(density_init)

    with nc.Dataset(out_path, "w", format="NETCDF4") as ds:
        ds.createDimension("tor1", n1)
        ds.createDimension("tor2", n2)
        ds.createDimension("vpar", vparg.size)
        ds.createDimension("mu", mug.size)
        ds.createDimension("species", n_species)

        ds.createVariable("tor1", "f8", ("tor1",))[:] = grid["tor1"]
        ds.createVariable("tor2", "f8", ("tor2",))[:] = grid["tor2"]
        ds.createVariable("vpar", "f8", ("vpar",))[:] = vparg
        ds.createVariable("mu", "f8", ("mu",))[:] = mug
        ds.createVariable("species", "i8", ("species",))[:] = np.arange(n_species)
        ds.createVariable("masses", "f8", ("species",))[:] = masses
        ds.createVariable("charges", "f8", ("species",))[:] = charges

        ds.createVariable("q0", "f8")[...] = safety_factor[0]
        ds.createVariable("qa", "f8")[...] = safety_factor[-1]
        ds.createVariable("safety_factor_tor1", "f8", ("tor1",))[:] = safety_factor
        ds.createVariable("R0", "f8")[...] = R0
        ds.createVariable("kappa", "f8")[...] = kappa
        ds.createVariable("delta", "f8")[...] = delta
        ds.createVariable("beta", "f8")[...] = beta

        ds.createVariable("R_coord", "f8", ("tor1", "tor2"))[:] = R_2d.T
        ds.createVariable("Z_coord", "f8", ("tor1", "tor2"))[:] = Z_2d.T
        ds.createVariable("density_init", "f8", ("species", "tor1", "tor2"))[:] = density_init
        ds.createVariable("temperature_init", "f8", ("species", "tor1", "tor2"))[:] = temperature_init
        ds.createVariable("Upar_init", "f8", ("species", "tor1", "tor2"))[:] = upar_init
        ds.createVariable("time_init", "f8")[...] = time_init

    progress(f"  wrote {out_path}")
