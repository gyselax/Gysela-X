"""Write GyselaX_initconfig.nc."""

import numpy as np
import netCDF4 as nc

from gyselax.utils.convert_utils import grids


def build_initconfig(
    rg,
    thetag,
    phig,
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
    B_2d,
    B_gradr_2d,
    B_gradtheta_2d,
    B_gradphi_2d,
    g_2d,
    gradx_2d,
    time_init,
    out_path,
    progress=print,
):
    """R_2d, Z_2d on-disk shape (theta, r). ns0/Ts0: list per species, shape (Nr+1,)."""
    n_species = len(masses)
    grid = grids.diag_grids(rg, thetag, minor_radius, phig=phig)
    n1, n2, n3 = grid["tor1"].size, grid["tor2"].size, grid["tor3"].size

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
        ds.createDimension("tor3", n3)
        ds.createDimension("vpar", vparg.size)
        ds.createDimension("mu", mug.size)
        ds.createDimension("species", n_species)

        ds.createVariable("tor1", "f8", ("tor1",))[:] = grid["tor1"]
        ds.createVariable("tor2", "f8", ("tor2",))[:] = grid["tor2"]
        ds.createVariable("tor3", "f8", ("tor3",))[:] = grid["tor3"]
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

        def _write_2d(name, arr2d):
            arr2d = arr2d[:-1, :]
            if arr2d.shape != (n2, n1):
                raise ValueError(f"{name} shape {arr2d.shape} != expected ({n2}, {n1})")
            ds.createVariable(name, "f8", ("tor1", "tor2"))[:] = arr2d.T

        _write_2d("B_norm", B_2d)
        _write_2d("B_tor1_contra", B_gradr_2d)
        _write_2d("B_tor2_contra", B_gradtheta_2d)
        _write_2d("B_tor3_contra", B_gradphi_2d)

        COV = {
            "g11": "CovariantMetricTensor_11",
            "g12": "CovariantMetricTensor_12",
            "g13": "CovariantMetricTensor_13",
            "g21": "CovariantMetricTensor_21",
            "g22": "CovariantMetricTensor_22",
            "g23": "CovariantMetricTensor_23",
            "g31": "CovariantMetricTensor_31",
            "g32": "CovariantMetricTensor_32",
            "g33": "CovariantMetricTensor_33",
        }
        for src, dst in COV.items():
            _write_2d(dst, g_2d[src])

        CONTRA = {
            "gradx1gradx1": "ContravariantMetricTensor_11",
            "gradx1gradx2": "ContravariantMetricTensor_12",
            "gradx1gradx3": "ContravariantMetricTensor_13",
            "gradx2gradx1": "ContravariantMetricTensor_21",
            "gradx2gradx2": "ContravariantMetricTensor_22",
            "gradx2gradx3": "ContravariantMetricTensor_23",
            "gradx3gradx1": "ContravariantMetricTensor_31",
            "gradx3gradx2": "ContravariantMetricTensor_32",
            "gradx3gradx3": "ContravariantMetricTensor_33",
        }
        for src, dst in CONTRA.items():
            _write_2d(dst, gradx_2d[src])

    progress(f"  wrote {out_path}")
