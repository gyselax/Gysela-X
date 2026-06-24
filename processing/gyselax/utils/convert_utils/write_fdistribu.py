"""Write GyselaX_fdistribu_d<NNNNN>.nc.

Default output is 4D: fdistribu(species, tor1, tor2, vpar, mu), phi
collapsed during reassembly (mean/first/random). Pass phi_mode='none'
to keep the full 5D (species, tor1, tor2, tor3, vpar, mu).
"""

from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import netCDF4 as nc

from . import decomposition, grids
from .reduction import reduce_phi

PHI_AXIS_IN_BLOCK = 1  # block axis order: (vpar, phi, theta_loc, r_loc)

# Target ~256 MB per chunk
_CHUNK_TARGET_BYTES = 256 * 1024 * 1024
# Max worker threads for parallel HDF5 reads.
_MAX_READ_WORKERS = 8


# ---------------------------------------------------------------------------
# Chunk sizing
# ---------------------------------------------------------------------------


def _mu_aligned_chunksizes(shape_reduced, itemsize=8, target_bytes=_CHUNK_TARGET_BYTES):
    """Return chunksizes for a (species, tor1, tor2, vpar, mu) or
    (species, tor1, tor2, tor3, vpar, mu) array where the last axis is mu.
    """
    # slab = all dims except species and mu
    slab = list(shape_reduced[1:-1])  # e.g. [tor1, tor2, vpar]

    def nbytes(s):
        return int(np.prod([max(x, 1) for x in s])) * itemsize

    while nbytes(slab) > target_bytes:
        shrinkable = [i for i, c in enumerate(slab) if c > 1]
        if not shrinkable:
            break
        i = max(shrinkable, key=lambda i: slab[i])
        slab[i] = max(1, slab[i] // 2)
    # species=1, ..slab.., mu=1
    return (1,) + tuple(slab) + (1,)


# ---------------------------------------------------------------------------
# Parallel block reader helpers
# ---------------------------------------------------------------------------


def _read_one_f5d_block(args):
    """Thread worker: open one f5D rank file, return (rr, rt, mu, block)."""
    (rr, rt, mu), path, phi_mode, phi_index = args
    with __import__("h5py").File(path, "r") as f:
        block = f["f5D_loc"][0]
    block = reduce_phi(block, PHI_AXIS_IN_BLOCK, phi_mode, phi_index)
    return rr, rt, mu, block


def _read_one_rst_parallel_block(args):
    """Thread worker: open one rst-parallel mu file, return (mu, block)."""
    mu_id, path, phi_mode, phi_index = args
    with __import__("h5py").File(path, "r") as f:
        block = f["values"][0]
    block = reduce_phi(block, PHI_AXIS_IN_BLOCK, phi_mode, phi_index)
    return mu_id, block


def _read_one_rst_block(args):
    """Thread worker: open one rst (1fpp) file, return (rr, rt, mu, block)."""
    mu_id, p_flat, path, Nbproc_r, Nbproc_theta, convention, phi_mode, phi_index = args
    rr, rt = decomposition.rank_to_rtheta(
        p_flat % (Nbproc_r * Nbproc_theta), Nbproc_r, Nbproc_theta, convention=convention
    )
    with __import__("h5py").File(path, "r") as f:
        block = f["values"][()]
    block = reduce_phi(block, PHI_AXIS_IN_BLOCK, phi_mode, phi_index)
    return rr, rt, mu_id, block


# ---------------------------------------------------------------------------
# In-RAM assembly helpers
# ---------------------------------------------------------------------------


def _assemble_f5d(layout, rank_files, phi_mode, phi_index, n_workers=_MAX_READ_WORKERS, progress=print):
    """Read all rank files in parallel; assemble into a full numpy array.

    Returns array of shape:
      - reduced:  (global_vpar, global_phi_or_1, global_theta, global_r)
      Final shape returned: (global_r, global_theta, global_vpar, global_mu)
      when reduced=True.
    """
    reduced = phi_mode != "none"
    if reduced:
        buf = np.empty((layout.global_r, layout.global_theta, layout.global_vpar, layout.global_mu), dtype=np.float64)
    else:
        buf = np.empty(
            (layout.global_r, layout.global_theta, layout.global_phi, layout.global_vpar, layout.global_mu),
            dtype=np.float64,
        )

    items = [((rr, rt, mu), path, phi_mode, phi_index) for (rr, rt, mu), path in sorted(rank_files.items())]
    expected = layout.Nbproc_r * layout.Nbproc_theta * layout.Nbproc_mu

    n_done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_read_one_f5d_block, item): item for item in items}
        for fut in as_completed(futs):
            rr, rt, mu_id, block = fut.result()
            r0 = rr * layout.r_loc
            t0 = rt * layout.theta_loc
            r1 = r0 + layout.r_loc
            t1 = t0 + layout.theta_loc
            if reduced:
                buf[r0:r1, t0:t1, :, mu_id] = np.transpose(block, (2, 1, 0))
            else:
                buf[r0:r1, t0:t1, :, :, mu_id] = np.transpose(block, (3, 2, 1, 0))
            n_done += 1
            if n_done % 10 == 0 or n_done == expected:
                progress(f"  read {n_done}/{expected} blocks")

    if n_done != expected:
        raise ValueError(f"Found {n_done}/{expected} rank files; " "refusing partial reassembly")
    return buf


def _assemble_rst_parallel(layout, mu_files, phi_mode, phi_index, n_workers=_MAX_READ_WORKERS, progress=print):
    """Read all rst-parallel mu files in parallel; assemble into full array."""
    reduced = phi_mode != "none"
    if reduced:
        buf = np.empty((layout.global_r, layout.global_theta, layout.global_vpar, layout.global_mu), dtype=np.float64)
    else:
        buf = np.empty(
            (layout.global_r, layout.global_theta, layout.global_phi, layout.global_vpar, layout.global_mu),
            dtype=np.float64,
        )

    items = [(mu_id, path, phi_mode, phi_index) for mu_id, path in sorted(mu_files.items())]
    expected = layout.Nbproc_mu

    n_done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_read_one_rst_parallel_block, item): item for item in items}
        for fut in as_completed(futs):
            mu_id, block = fut.result()
            if reduced:
                buf[:, :, :, mu_id] = np.transpose(block, (2, 1, 0))
            else:
                buf[:, :, :, :, mu_id] = np.transpose(block, (3, 2, 1, 0))
            n_done += 1
            if n_done % 10 == 0 or n_done == expected:
                progress(f"  read {n_done}/{expected} mu blocks")

    if n_done != expected:
        raise ValueError(f"Found {n_done}/{expected} mu files; " "refusing partial reassembly")
    return buf


def _assemble_rst(layout, rst_files, convention, phi_mode, phi_index, n_workers=_MAX_READ_WORKERS, progress=print):
    """Read all rst (1fpp) files in parallel; assemble into full array."""
    reduced = phi_mode != "none"
    if reduced:
        buf = np.empty((layout.global_r, layout.global_theta, layout.global_vpar, layout.global_mu), dtype=np.float64)
    else:
        buf = np.empty(
            (layout.global_r, layout.global_theta, layout.global_phi, layout.global_vpar, layout.global_mu),
            dtype=np.float64,
        )

    items = [
        (mu_id, p_flat, path, layout.Nbproc_r, layout.Nbproc_theta, convention, phi_mode, phi_index)
        for (mu_id, p_flat), path in sorted(rst_files.items())
    ]
    expected = layout.Nbproc_r * layout.Nbproc_theta * layout.Nbproc_mu

    n_done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_read_one_rst_block, item): item for item in items}
        for fut in as_completed(futs):
            rr, rt, mu_id, block = fut.result()
            r0 = rr * layout.r_loc
            t0 = rt * layout.theta_loc
            r1 = r0 + layout.r_loc
            t1 = t0 + layout.theta_loc
            if reduced:
                buf[r0:r1, t0:t1, :, mu_id] = np.transpose(block, (2, 1, 0))
            else:
                buf[r0:r1, t0:t1, :, :, mu_id] = np.transpose(block, (3, 2, 1, 0))
            n_done += 1
            if n_done % 10 == 0 or n_done == expected:
                progress(f"  read {n_done}/{expected} blocks")

    if n_done != expected:
        raise ValueError(f"Found {n_done}/{expected} rank files; " "refusing partial reassembly")
    return buf


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def write_fdistribu_file(
    out_path,
    species_layouts,
    species_blocks,
    rg,
    thetag,
    vparg,
    mug,
    minor_radius,
    *,
    time_diag,
    phi_mode="mean",
    phi_index=None,
    reassemble_fn=decomposition.reassemble_timestep,
    iter_glob=0,
    id_run=0,
    iter_fdistribu=0,
    restart_number=0,
    id_diag=0,
    id_fdistribu=0,
    _species_files=None,  # list of raw file dicts/maps (one per species)
    _source_kind=None,  # "f5d" | "rst-parallel" | "rst"
    _rank_order="col",  # for rst (1fpp) only
    n_read_workers=_MAX_READ_WORKERS,
    progress=print,
):
    """Write one GyselaX_fdistribu_d<NNNNN>.nc file.
    When `_species_files` and `_source_kind` are provided the function uses
    parallel reads + a single bulk write per species.

    When called without `_species_files` (e.g. from external code using the
    `species_blocks` iterator), the function falls back to the block-by-block
    writer.
    """
    n_species = len(species_layouts)
    layout0 = species_layouts[0]
    fgrid = grids.fdistribu_grids(rg, thetag, vparg, mug, minor_radius)
    reduced = phi_mode != "none"

    with nc.Dataset(out_path, "w", format="NETCDF4") as ds:
        # --- dimensions & coordinate variables ---
        ds.createDimension("species", n_species)
        ds.createDimension("tor1", layout0.global_r)
        ds.createDimension("tor2", layout0.global_theta)
        ds.createDimension("vpar", layout0.global_vpar)
        ds.createDimension("mu", layout0.global_mu)
        if not reduced:
            ds.createDimension("tor3", layout0.global_phi)

        ds.createVariable("species", "i8", ("species",))[:] = np.arange(n_species)
        ds.createVariable("tor1", "f8", ("tor1",))[:] = fgrid["tor1"]
        ds.createVariable("tor2", "f8", ("tor2",))[:] = fgrid["tor2"]
        ds.createVariable("vpar", "f8", ("vpar",))[:] = fgrid["vpar"]
        ds.createVariable("mu", "f8", ("mu",))[:] = fgrid["mu"]

        for name, val in [
            ("time_fdistribu", time_diag),
            ("iter_glob", iter_glob),
            ("id_run", id_run),
            ("iter_fdistribu", iter_fdistribu),
            ("restart_number", restart_number),
            ("id_diag", id_diag),
            ("id_fdistribu", id_fdistribu),
        ]:
            dtype = "f8" if name == "time_fdistribu" else "i8"
            ds.createVariable(name, dtype)[...] = val

        if reduced:
            dims = ("species", "tor1", "tor2", "vpar", "mu")
            full_shape = (n_species, layout0.global_r, layout0.global_theta, layout0.global_vpar, layout0.global_mu)
        else:
            dims = ("species", "tor1", "tor2", "tor3", "vpar", "mu")
            full_shape = (
                n_species,
                layout0.global_r,
                layout0.global_theta,
                layout0.global_phi,
                layout0.global_vpar,
                layout0.global_mu,
            )

        chunks = _mu_aligned_chunksizes(full_shape)
        var = ds.createVariable("fdistribu", "f8", dims, chunksizes=chunks)
        ds.phi_reduction = phi_mode

        # ---- parallel reads + single bulk write ----------------
        if _species_files is not None and _source_kind is not None:
            for s, (layout, raw_files) in enumerate(zip(species_layouts, _species_files)):
                progress(f"  species {s}: reading blocks in parallel...")

                if _source_kind == "f5d":
                    buf = _assemble_f5d(
                        layout, raw_files, phi_mode, phi_index, n_workers=n_read_workers, progress=progress
                    )
                elif _source_kind == "rst-parallel":
                    buf = _assemble_rst_parallel(
                        layout, raw_files, phi_mode, phi_index, n_workers=n_read_workers, progress=progress
                    )
                else:  # "rst"
                    buf = _assemble_rst(
                        layout, raw_files, _rank_order, phi_mode, phi_index, n_workers=n_read_workers, progress=progress
                    )

                progress(f"  species {s}: writing to NetCDF...")
                if reduced:
                    var[s, ...] = np.ascontiguousarray(np.transpose(buf, (2, 1, 0, 3)))
                else:
                    var[s, ...] = np.ascontiguousarray(np.transpose(buf, (3, 2, 1, 0, 4)))
                del buf

        else:
            for s, (layout, blocks) in enumerate(zip(species_layouts, species_blocks)):
                progress(f"  species {s}: reassembling fdistribu...")

                def writer(r_slice, theta_slice, mu_index, block, s=s):
                    block = reduce_phi(block, PHI_AXIS_IN_BLOCK, phi_mode, phi_index)
                    if reduced:
                        t = np.transpose(block, (2, 1, 0))
                        var[s, r_slice, theta_slice, :, mu_index] = t
                    else:
                        t = np.transpose(block, (3, 2, 1, 0))
                        var[s, r_slice, theta_slice, :, :, mu_index] = t

                reassemble_fn(layout, blocks, writer, progress=progress)

    progress(f"  wrote {out_path}")
