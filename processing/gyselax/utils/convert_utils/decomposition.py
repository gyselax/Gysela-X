"""
Parallel decomposition, file discovery, and 5D reassembly.
"""

import os
import re
import glob

import h5py

F5D_RANK_RE = re.compile(r"f5D_(\d+)_(\d+)-(\d+)-0-0-(\d+)\.h5$")
RST_RANK_RE = re.compile(r"gys_rst\.sp\d+\.mu(\d+)\.n(\d+)\.fn\.p(\d+)\.h5$")
RST_PARALLEL_RE = re.compile(r"gys_rst\.sp\d+\.mu(\d+)\.n(\d+)\.fn\.parallel\.h5$")


class ParallelLayout:
    """Domain decomposition for one species' run."""

    def __init__(self, Nr, Ntheta, Nphi, Nvpar, Nmu, Nbproc_r, Nbproc_theta, Nbproc_mu):
        self.Nr, self.Ntheta, self.Nphi = Nr, Ntheta, Nphi
        self.Nvpar, self.Nmu = Nvpar, Nmu
        self.Nbproc_r, self.Nbproc_theta, self.Nbproc_mu = (Nbproc_r, Nbproc_theta, Nbproc_mu)

        self.global_r = Nr + 1
        self.global_theta = Ntheta
        self.global_phi = Nphi
        self.global_vpar = Nvpar + 1
        self.global_mu = Nmu + 1

        if self.global_r % Nbproc_r or self.global_theta % Nbproc_theta:
            raise ValueError("Mesh not evenly divisible by Nbproc_r/Nbproc_theta")
        if self.global_mu != Nbproc_mu:
            raise ValueError("Nmu+1 != Nbproc_mu; expected one mu point per rank")

        self.r_loc = self.global_r // Nbproc_r
        self.theta_loc = self.global_theta // Nbproc_theta

    @classmethod
    def from_DATA_dict(cls, d):
        """Parse the DATA file."""
        keys = ["Nr", "Ntheta", "Nphi", "Nvpar", "Nmu", "Nbproc_r", "Nbproc_theta", "Nbproc_mu"]
        return cls(*(int(d[k]) for k in keys))


def parse_DATA_file(path):
    """Parse the scalar ints needed from the Fortran DATA file."""
    wanted = {"Nr", "Ntheta", "Nphi", "Nvpar", "Nmu", "Nbproc_r", "Nbproc_theta", "Nbproc_mu"}
    found = {}
    pat = re.compile(r"^\s*(\w+)\s*=\s*([0-9.eE+\-]+)")
    with open(path, errors="replace", encoding="utf-8") as fh:
        for line in fh:
            m = pat.match(line)
            if m and m.group(1) in wanted:
                found[m.group(1)] = int(float(m.group(2)))
    missing = wanted - found.keys()
    if missing:
        raise ValueError(f"DATA file missing keys {missing}")
    return found


def find_f5d_files(species_dir, diag_index=None):
    """Return {diag_index: (master_path, rank_files)} for every available f5D snapshot in *species_dir*."""
    f5d_dir = os.path.join(species_dir, "f5D")
    if not os.path.isdir(f5d_dir):
        return None, {}
    masters, ranks = {}, {}
    for fname in os.listdir(f5d_dir):
        if fname.endswith(".master.h5"):
            m = re.match(r"f5D_(\d+)\.master\.h5$", fname)
            if m:
                masters[int(m.group(1))] = os.path.join(f5d_dir, fname)
            continue
        m = F5D_RANK_RE.match(fname)
        if m:
            d, rr, rt, mu = (int(g) for g in m.groups())
            ranks.setdefault(d, {})[(rr, rt, mu)] = os.path.join(f5d_dir, fname)

    available = sorted(set(masters) | set(ranks))
    if not available:
        return None, {}
    if diag_index is not None:
        return masters.get(diag_index), ranks.get(diag_index, {})
    return masters, ranks


def find_f5d_all(species_dir):
    """Return {diag_index: (master_path, rank_files)} for all available f5D groups."""
    master_map, rank_map = find_f5d_files(species_dir)
    if master_map is None:
        return {}
    if isinstance(master_map, str):
        return {}
    result = {}
    for d in master_map.keys() | rank_map.keys():
        result[d] = (master_map.get(d), rank_map.get(d, {}))
    return result


def rank_to_rtheta(p_local, Nbproc_r, Nbproc_theta, convention="col"):
    """Map a flat r/theta-local rank index to (rank_r, rank_theta).

    convention='row': rank_r = p_local // Nbproc_theta
    convention='col' (default): rank_theta = p_local // Nbproc_r
    """
    if convention == "row":
        return p_local // Nbproc_theta, p_local % Nbproc_theta
    elif convention == "col":
        return p_local % Nbproc_r, p_local // Nbproc_r
    raise ValueError(f"Unknown convention: {convention!r} (expected 'row' or 'col')")


def find_rst_files(species_dir, restart_n=None, *, RST_RE=RST_RANK_RE):
    """Return {(rank_r, rank_theta, mu_id): path} from sp<S>/rst_files/
    for one restart number, or the latest available if restart_n is None.
    """
    rst_dir = os.path.join(species_dir, "rst_files")
    if not os.path.isdir(rst_dir):
        return {}, None
    matches = {
        path: RST_RANK_RE.search(os.path.basename(path))
        for path in glob.glob(os.path.join(rst_dir, "mu*", "gys_rst.*.fn.p*.h5"))
    }
    matches = {path: m for path, m in matches.items() if m}
    available_n = [int(m.group(2)) for m in matches.values()]
    if available_n and restart_n is None:
        restart_n = max(available_n)
    files = {}
    for n, (path, m) in zip(available_n, matches.items()):
        if n == restart_n:
            mu_id = int(m.group(1))
            p_flat = int(m.group(3))
            files[(mu_id, p_flat)] = path
    return files, restart_n


def find_rst_parallel_files(species_dir, restart_n=None):
    """Return ({mu_id: path}, restart_n) for the 'parallel' rst_files"""
    return find_rst_files(species_dir, restart_n, RST_RE=RST_PARALLEL_RE)


def iter_rst_parallel_blocks(files):
    """Return (mu_id, array) for each mu file in *files*; array axis order is (vpar, phi, theta, r)."""
    for mu_id, path in files.items():
        with h5py.File(path, "r") as f:
            yield mu_id, f["values"][0]


def reassemble_rst_parallel(layout, mu_blocks, writer, progress=print):
    """Place each mu's full-global (vpar, phi, theta, r) block via writer
    (r_slice=full, theta_slice=full, mu_index, block_data)."""
    expected = layout.Nbproc_mu
    full_r, full_theta = slice(0, layout.global_r), slice(0, layout.global_theta)
    n = 0
    for mu_id, block in mu_blocks:
        expected_shape = (layout.global_vpar, layout.global_phi, layout.global_theta, layout.global_r)
        if block.shape != expected_shape:
            raise ValueError(f"Block shape {block.shape} != expected {expected_shape}")
        writer(full_r, full_theta, mu_id, block)
        n += 1
        if n % 10 == 0 or n == expected:
            progress(f"  reassembled {n}/{expected}")
    if n != expected:
        raise ValueError(f"Found {n}/{expected} mu files; refusing partial reassembly")
    return n


def reassemble_timestep(layout, blocks, writer, progress=print):
    """Place each rank's block into the destination via `writer`.

    blocks: iterable of (rank_r, rank_theta, mu_id, array) where array
    has axis order (vpar, phi, theta_loc, r_loc).
    writer(r_slice, theta_slice, mu_index, block_data) places one block.
    Raises if the number of blocks processed doesn't match the expected
    Nbproc_r * Nbproc_theta * Nbproc_mu.
    """
    expected = layout.Nbproc_r * layout.Nbproc_theta * layout.Nbproc_mu
    n = 0
    for rank_r, rank_theta, mu_id, block in blocks:
        expected_shape = (layout.global_vpar, layout.global_phi, layout.theta_loc, layout.r_loc)
        if block.shape != expected_shape:
            raise ValueError(f"Block shape {block.shape} != expected {expected_shape}")
        r0, t0 = rank_r * layout.r_loc, rank_theta * layout.theta_loc
        writer(slice(r0, r0 + layout.r_loc), slice(t0, t0 + layout.theta_loc), mu_id, block)
        n += 1
        if n % 50 == 0 or n == expected:
            progress(f"  reassembled {n}/{expected}")
    if n != expected:
        raise ValueError(f"Found {n}/{expected} rank files; refusing partial reassembly")
    return n


def iter_f5d_blocks(rank_files):
    """Return (rank_r, rank_theta, mu_id, block) for each rank file in *rank_files*."""
    for (rr, rt, mu), path in rank_files.items():
        with h5py.File(path, "r") as f:
            block = f["f5D_loc"][0]
        yield rr, rt, mu, block


def iter_rst_blocks(rst_files, Nbproc_r, Nbproc_theta, convention="row"):
    """Yield (rank_r, rank_theta, mu_id, block) for each rst rank file, mapping flat rank index to (r, theta) via *convention*."""
    for (mu_id, p_flat), path in rst_files.items():
        rr, rt = rank_to_rtheta(p_flat % (Nbproc_r * Nbproc_theta), Nbproc_r, Nbproc_theta, convention=convention)
        with h5py.File(path, "r") as f:
            block = f["values"][()]
        yield rr, rt, mu_id, block
