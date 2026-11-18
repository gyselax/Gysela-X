# SPDX-License-Identifier: MIT

"""
Created on 2024-01-04

 Contains functions to initialise the distribution function

@author: P. Donnel & V. Grandgirard
"""

import itertools
import math
import os
import time

import netCDF4
import numexpr as ne
import numpy as np
import xarray as xr

from gyselax.utils.function_utils import MemoryMonitor, _clean_hdf5_attributes

# Dimensions of fdistribu distributed over MPI ranks by the simulation (Tor2DSplit / Tor3DSplit)
MPI_DISTRIBUTED_DIMS = ("tor1", "tor2", "tor3")

# Scalar variables read by the simulation from each distribution function file
FDISTRIBU_INIT_SCALARS = {
    "time_fdistribu": np.float64(0.0),
    "iter_glob": np.int64(0),
    "id_run": np.int64(0),
    "iter_fdistribu": np.int64(0),
    "id_diag": np.int64(0),
    "id_fdistribu": np.int64(0),
}

# Maximum size of the piece of distribution function computed and written at once by a process
# Dictates the peak cumulated mem usage: PIECE_BYTES * N_MPI_RANKS * 2 (Adastra counts hyperthreads)
# ~ 512 MiB
PIECE_BYTES = 512 * 1024**2

# Environment variables giving the number of tasks started by srun / mpirun / mpiexec
_LAUNCHER_SIZE_VARS = ("SLURM_STEP_NUM_TASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE")


# Construct a Maxwellian distribution function
def Maxwellian_func(N_loc, Upar_loc, T_loc, B_loc, vpar_loc, mu_loc):
    """
    Construct a Maxellian distribution function
    """

    # Compute  Energy = (0.5 * (vpar_loc - Upar_loc)**2 + mu_loc * B_loc) / T_loc in a vectorize way
    Energy = np.add.outer(0.5 * (vpar_loc - Upar_loc) ** 2, mu_loc * B_loc) / T_loc

    return N_loc * (1.0 / (2.0 * np.pi * T_loc)) ** 1.5 * np.exp(-Energy)


def compute_maxwellian_np(n_np, t_np, upar_np, b_norm_np, vpar_np, mu_np):  # pylint: disable=unused-variable
    """
    Compute the 3D Maxwellian distribution function using NumPy.

    Args:
        n_np : float or ndarray
        t_p : float or ndarray
        upar_np : float or ndarray
        b_norm_np : float or ndarray
        vpar_np : float or ndarray
        mu_np : float or ndarray

    Returns:
        ndarray: The value of the Maxwellian distribution at the given coordinates.
    """
    energy = 0.5 * (vpar_np - upar_np) ** 2 + mu_np * b_norm_np
    norm = n_np / (2.0 * np.pi * t_np) ** 1.5
    return norm * np.exp(-energy / t_np)


def compute_maxwellian_np_numexpr(n_np, t_np, upar_np, b_norm_np, vpar_np, mu_np, out=None):
    """
    Compute the 3D Maxwellian distribution function using NumExpr for acceleration.

    This version performs the same calculation as `compute_maxwellian_np` but
    utilises NumExpr to avoid intermediate array allocations and leverage
    multi-threading, making it faster for large datasets.

    Args:
        n_np, t_np, upar_np, b_norm_np, vpar_np, mu_np : float or ndarray
            See `compute_maxwellian_np` for parameter descriptions.
        out (ndarray, optional): Array of the broadcast shape where the result is stored.

    Returns:
        ndarray: The value of the Maxwellian distribution at the given coordinates.
    """
    pi = np.pi  # noqa: F841 # pylint: disable=unused-variable
    return ne.evaluate(
        "n_np / (2.0 * pi * t_np)**1.5 * exp(-(0.5 * (vpar_np - upar_np)**2 + mu_np * b_norm_np) / t_np)",
        out=out,
    )


def launcher_size():
    """Number of tasks started by the MPI launcher according to the environment (1 if unknown)."""
    for var in _LAUNCHER_SIZE_VARS:
        value = os.environ.get(var, "")
        if value.isdigit():
            return int(value)
    return 1


def get_mpi_world():
    """
    MPI communicator of the current run.

    gys-init can be launched as a plain command or through srun / mpirun / mpiexec.
    mpi4py is only required in the latter case.

    Returns:
        tuple: (communicator or None, rank, size)
    """
    launched = launcher_size()
    try:
        from mpi4py import MPI  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        if launched > 1:
            raise SystemExit(
                f"gys-init was launched on {launched} processes but mpi4py is not installed: "
                "install it (pip install mpi4py) or run gys-init without srun / mpirun."
            ) from exc
        return None, 0, 1

    comm = MPI.COMM_WORLD
    if comm.Get_size() == 1 and launched > 1:
        raise SystemExit(
            f"gys-init was launched on {launched} processes but MPI sees a single process: "
            "mpi4py is probably built against another MPI library than the one of the launcher."
        )
    if comm.Get_size() == 1:
        return None, 0, 1
    return comm, comm.Get_rank(), comm.Get_size()


def resolve_nprocs(nprocs=None, mpi_size=1):
    """
    Number of MPI processes the simulation will run with, i.e. number of distribution function files.

    Args:
        nprocs (int, optional): Explicit number of processes. Takes precedence when given.
        mpi_size (int): Number of MPI processes running gys-init.

    Returns:
        int: `nprocs` if given, otherwise the number of processes running gys-init when launched
        with MPI, otherwise SLURM_NTASKS inside a SLURM job, otherwise 1.
    """
    if nprocs is not None:
        if nprocs < 1:
            raise ValueError(f"The number of MPI processes must be >= 1 (got {nprocs})")
        return nprocs
    if mpi_size > 1:
        return mpi_size
    slurm_ntasks = os.environ.get("SLURM_NTASKS", "")
    if slurm_ntasks.isdigit() and int(slurm_ntasks) > 0:
        return int(slurm_ntasks)
    return 1


def mpi_local_slices(sizes, distributed_dims, nprocs, rank):
    """
    Index ranges of the block of data owned by one MPI rank.

    Reproduces the MPILayout::distribute_idx_range algorithm of gyselalibxx: the dimensions
    are visited in data order and each distributed dimension is split over
    gcd(remaining_procs, dim_size) ranks, the remaining ranks being used for the next
    distributed dimensions.

    Args:
        sizes (dict): Ordered mapping {dimension name: global size}, in the data layout order
        distributed_dims (iterable): Names of the dimensions distributed over MPI ranks
        nprocs (int): Number of MPI processes
        rank (int): MPI rank

    Returns:
        dict: {dimension name: slice} for every distributed dimension present in `sizes`
    """
    remaining_procs = nprocs
    remaining_rank = rank
    slices = {}
    for dim, size in sizes.items():
        if dim not in distributed_dims:
            continue
        nranks_along_dim = math.gcd(remaining_procs, size)
        nprocs_lower_dims = remaining_procs // nranks_along_dim
        rank_along_dim = remaining_rank // nprocs_lower_dims
        local_size = size // nranks_along_dim
        slices[dim] = slice(rank_along_dim * local_size, (rank_along_dim + 1) * local_size)
        remaining_procs = nprocs_lower_dims
        remaining_rank = remaining_rank % nprocs_lower_dims

    if remaining_procs != 1:
        distrib_sizes = {dim: size for dim, size in sizes.items() if dim in distributed_dims}
        raise ValueError(
            f"The distribution function cannot be split equally over {nprocs} MPI processes "
            f"along the dimensions {distrib_sizes}. Choose a number of processes compatible with the mesh."
        )
    return slices


def fdistribu_rank_filename(prefix, rank, suffix=".nc"):
    """
    Name of the file holding the local distribution function of one MPI rank.
    Note :
        It must match the file name used in the PDI configuration of the simulation.
    """
    return f"{prefix}_r{rank:05d}{suffix}"


def _split(n, nparts, i):
    """Start and size of part i when n points are split in nparts near-equal parts."""
    base, extra = divmod(n, nparts)
    return i * base + min(i, extra), base + (1 if i < extra else 0)


def fdistribu_pieces(shape, itemsize, piece_bytes=PIECE_BYTES):
    """
    Split a block of the distribution function in pieces of at most `piece_bytes`.

    The outermost dimensions are split first and mu is never split, so that every piece
    is a single contiguous piece/block of the C-ordered block.

    Returns:
        list[tuple[slice]]: Selection of each piece in the block
    """
    wanted = max(1, math.ceil(math.prod(shape) * itemsize / piece_bytes))
    nparts = [1] * len(shape)
    for d in range(len(shape) - 1):
        if wanted <= 1:
            break
        nparts[d] = min(wanted, shape[d])
        wanted = math.ceil(wanted / nparts[d])
    parts = [[_split(n, p, i) for i in range(p)] for n, p in zip(shape, nparts)]
    return [tuple(slice(s, s + c) for s, c in combo) for combo in itertools.product(*parts)]


def fdistribu_inputs(ds_initconfig, ds_fluidmoments):
    """
    Gather as numpy arrays everything needed to compute the Maxwellian distribution function.

    Args:
        ds_initconfig (xarray.Dataset): Magnetic configuration (B_norm, vpar, mu, coordinates)
        ds_fluidmoments (xarray.Dataset): Fluid moments (density_equil, density_fluct, temperature_equil, parallel_momentum_equil)

    Returns:
        dict: 'dims' of fdistribu, 'distributed_dims' over the MPI processes, 'coords' {dim: values},
        the moments 'density', 'temperature', 'upar' on (species, tor...), 'b_norm' on 'b_dims'
        (the toroidal dimensions of B_norm) and the 'vpar' and 'mu' grids
    """
    density, temperature, upar = xr.broadcast(
        ds_fluidmoments["density_equil"] + ds_fluidmoments["density_fluct"],
        ds_fluidmoments["temperature_equil"],
        ds_fluidmoments["parallel_momentum_equil"],
    )
    b_norm_dims = ds_initconfig["B_norm"].dims
    if "tor3" in density.dims and "tor3" not in b_norm_dims:
        # Tokamak (species, tor3, tor1, tor2, vpar, mu) split along tor1 and tor2
        tor_dims = ["tor3", "tor1", "tor2"]
        distributed_dims = ("tor1", "tor2")
    else:
        tor_dims = [d for d in MPI_DISTRIBUTED_DIMS if d in density.dims]
        distributed_dims = MPI_DISTRIBUTED_DIMS
    b_dims = [d for d in tor_dims if d in b_norm_dims]
    dims = ["species", *tor_dims, "vpar", "mu"]
    sptor_dims = ["species", *tor_dims]
    return {
        "dims": dims,
        "distributed_dims": distributed_dims,
        "b_dims": b_dims,
        "coords": {d: np.asarray(ds_initconfig.coords[d].values) for d in dims if d in ds_initconfig.coords},
        "density": np.ascontiguousarray(density.transpose(*sptor_dims).values),
        "temperature": np.ascontiguousarray(temperature.transpose(*sptor_dims).values),
        "upar": np.ascontiguousarray(upar.transpose(*sptor_dims).values),
        "b_norm": np.ascontiguousarray(ds_initconfig["B_norm"].transpose(*b_dims).values),
        "vpar": np.asarray(ds_initconfig["vpar"].values),
        "mu": np.asarray(ds_initconfig["mu"].values),
    }


def fdistribu_global_shape(inputs):
    """Global shape of fdistribu, in the order of inputs['dims']."""
    return (*inputs["density"].shape, inputs["vpar"].size, inputs["mu"].size)


def fdistribu_local_inputs(inputs, rank, nprocs):
    """
    Restrict the inputs to the block of the distribution function owned by one MPI rank.

    Returns:
        dict: Same content as `inputs` restricted to the local block, plus 'rank', 'nprocs',
        'global_shape' and 'starts' (global index of the first element of the block)
    """
    dims = inputs["dims"]
    tor_dims = dims[1:-2]
    global_shape = fdistribu_global_shape(inputs)
    slices = mpi_local_slices(dict(zip(dims, global_shape)), inputs["distributed_dims"], nprocs, rank)
    tor_sel = tuple(slices.get(d, slice(None)) for d in tor_dims)
    sptor_sel = (slice(None), *tor_sel)
    b_sel = tuple(slices.get(d, slice(None)) for d in inputs["b_dims"])
    return {
        "dims": dims,
        "b_dims": inputs["b_dims"],
        "coords": {d: (c[slices[d]] if d in slices else c) for d, c in inputs["coords"].items()},
        "density": inputs["density"][sptor_sel].copy(),
        "temperature": inputs["temperature"][sptor_sel].copy(),
        "upar": inputs["upar"][sptor_sel].copy(),
        "b_norm": inputs["b_norm"][b_sel].copy(),
        "vpar": inputs["vpar"],
        "mu": inputs["mu"],
        "rank": rank,
        "nprocs": nprocs,
        "global_shape": global_shape,
        "starts": [slices[d].start if d in slices else 0 for d in dims],
    }


def maxwellian_tile(local_inputs, tile, out=None):
    """
    Maxwellian distribution function on one tile of the local block.

    Args:
        local_inputs (dict): See `fdistribu_local_inputs`
        tile (tuple[slice]): Selection in the local block, in the order of local_inputs['dims']
        out (numpy.ndarray, optional): array of the shape of the tile where the result is stored

    Returns:
        numpy.ndarray: array of the shape of the tile
    """
    ndim = len(tile)
    sptor_sel = tile[:-2]
    expand_vmu = (Ellipsis, np.newaxis, np.newaxis)
    density = local_inputs["density"][sptor_sel][expand_vmu]
    temperature = local_inputs["temperature"][sptor_sel][expand_vmu]
    upar = local_inputs["upar"][sptor_sel][expand_vmu]
    tor_dims = local_inputs["dims"][1:-2]
    b_dims = local_inputs["b_dims"]
    b_norm = local_inputs["b_norm"][tuple(tile[1 + tor_dims.index(d)] for d in b_dims)]
    b_norm = np.expand_dims(b_norm, tuple(i for i, d in enumerate(tor_dims) if d not in b_dims))
    b_norm = b_norm[(np.newaxis, *expand_vmu)]
    vpar = local_inputs["vpar"][tile[-2]].reshape((1,) * (ndim - 2) + (-1, 1))
    mu = local_inputs["mu"][tile[-1]].reshape((1,) * (ndim - 1) + (-1,))
    return compute_maxwellian_np_numexpr(density, temperature, upar, b_norm, vpar, mu, out=out)


def write_fdistribu_rank_file(filename, local_inputs):
    """
    Compute the local block of the distribution function of one MPI rank and write it to its own file.

    fdistribu is stored contiguously and computed and written piece by piece (see `fdistribu_pieces`)
    in a single reused buffer.
    The memory footprint is then bounded by PIECE_BYTES.

    Args:
        filename (pathlib.Path): File to create
        local_inputs (dict): See `fdistribu_local_inputs`

    Returns:
        int: Size of the written file in bytes
    """
    dims = local_inputs["dims"]
    local_shape = (*local_inputs["density"].shape, local_inputs["vpar"].size, local_inputs["mu"].size)
    pieces = fdistribu_pieces(local_shape, np.dtype(np.float64).itemsize)
    buffer = np.empty(max(math.prod(s.stop - s.start for s in piece) for piece in pieces), dtype=np.float64)

    with netCDF4.Dataset(filename, "w", format="NETCDF4") as nc:
        nc.set_fill_off()
        nc.setncatts(
            {
                "mpi_rank": local_inputs["rank"],
                "mpi_size": local_inputs["nprocs"],
                "fdistribu_global_extents": np.asarray(local_inputs["global_shape"], dtype=np.int64),
                "fdistribu_local_starts": np.asarray(local_inputs["starts"], dtype=np.int64),
            }
        )
        for dim, size in zip(dims, local_shape):
            nc.createDimension(dim, size)
        for dim, values in local_inputs["coords"].items():
            nc.createVariable(dim, values.dtype, (dim,))[:] = values
        for name, value in FDISTRIBU_INIT_SCALARS.items():
            nc.createVariable(name, value.dtype, ()).assignValue(value)

        fdistribu = nc.createVariable("fdistribu", np.float64, tuple(dims), contiguous=True, fill_value=False)
        fdistribu.set_auto_maskandscale(False)
        for piece in pieces:
            piece_shape = tuple(s.stop - s.start for s in piece)
            values = buffer[: math.prod(piece_shape)].reshape(piece_shape)
            fdistribu[piece] = maxwellian_tile(local_inputs, piece, out=values)

    _clean_hdf5_attributes(filename)
    return os.path.getsize(filename)


def write_fdistribu_per_process(
    my_files, output_folder, comm=None, prefix="GyselaX_fdistribu_d00000", suffix=".nc", threads=2
):
    """
    Write the distribution function files assigned to the current process.

    Every process writes its own files independently: with as many processes as files,
    the N files are written in parallel.

    Args:
        my_files (list[dict]): Local inputs (see `fdistribu_local_inputs`) of the files written by this process
        output_folder (pathlib.Path): Folder where the files are saved
        comm (mpi4py.MPI.Comm, optional): Communicator of the processes writing the files
        prefix (str): Prefix of the file names
        suffix (str): Suffix of the file names (.nc or .h5)
        threads (int): Number of numexpr threads per process
    """
    threads = min(threads, ne.MAX_THREADS)
    ne.set_num_threads(threads)
    rank = comm.Get_rank() if comm is not None else 0
    nwriters = comm.Get_size() if comm is not None else 1
    if rank == 0:
        first = my_files[0]
        local_shape = dict(zip(first["dims"], (*first["density"].shape, first["vpar"].size, first["mu"].size)))
        print(
            f"--> Saving the distribution function in {first['nprocs']} file(s) {fdistribu_rank_filename(prefix, 0, suffix)}, ..."
        )
        print(f"--> Local block per file: {local_shape}")
        print(f"--> Writing with {nwriters} process(es) and {threads} numexpr thread(s) per process")

    if comm is not None:
        comm.Barrier()
    start = time.time()
    nbytes = 0
    with MemoryMonitor(interval=0.1) as monitor:
        for local_inputs in my_files:
            filename = output_folder / fdistribu_rank_filename(prefix, local_inputs["rank"], suffix)
            nbytes += write_fdistribu_rank_file(filename, local_inputs)
    stats = [(time.time() - start, nbytes, monitor.max_memory_gb)]

    if comm is not None:
        stats = comm.gather(stats[0], root=0)
    if rank == 0:
        write_time = max(t for t, _, _ in stats)
        total_mb = sum(b for _, b, _ in stats) / 1024**2
        print(f"--> Save completed ({write_time:.3f} s)")
        print(f"--> Write Speed: {total_mb / write_time:.2f} MB/s")
        print(f"--> Peak Memory per process: {max(m for _, _, m in stats):.2f} GB")
