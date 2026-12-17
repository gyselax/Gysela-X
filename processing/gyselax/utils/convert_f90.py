#!/usr/bin/env python3
"""
convert_f90 — Convert f90 GYSELA results to GyselaX NetCDF.

Writes three file types into OUT_DIR:
  GyselaX_initconfig.nc                  static geometry, grids, equilibrium profiles
  diagnostics/GyselaX_d<N>.nc            time-resolved 2D fields (density, temperature,
                                         parallel_momentum, electrostatic potential)
  fdistribu/GyselaX_fdistribu_d<N>.nc    distribution function f(r, θ, v∥, μ)

Distribution function sources (--source), in auto-detection order:
  f5d            per-rank files from f5D_saving=.true., all diag snapshots
  rst            per-rank restart checkpoints;
  rst-parallel   one file per μ, globally assembled — no rank-ordering needed

Phi reduction (--phi-reduction): mean (default), a specific integer slice
index (e.g. 3), or none to keep the full phi axis.

Diagnostic fields fall back to rprof_GC + Phi2D when moment3D/Phi3D are
absent (parallel_momentum unavailable in that case).
"""

import argparse
import glob
import os

import h5py
import numpy as np

from gyselax.utils.convert_utils import decomposition, sources, write_diag, write_fdistribu, write_initconfig
from gyselax.utils.output_layout import DIAGNOSTICS_DIR, FDISTRIBU_DIR


def setup_convert_f90_parser(parser):
    """Setup the parser for the convert f90 command."""
    parser.add_argument("run_dir")
    parser.add_argument("out_dir")
    parser.add_argument(
        "--source",
        choices=["auto", "f5d", "rst", "rst-parallel"],
        default="auto",
        help="distribution function source (default: auto, prefers f5d > rst > rst-parallel)",
    )
    parser.add_argument(
        "--phi-reduction",
        default="mean",
        help="phi-axis reduction: 'mean', 'none', or an integer slice index (default: mean)",
    )
    parser.add_argument(
        "--restart-n", type=int, default=None, help="rst_files restart number to reconstruct (default: all available)"
    )
    parser.add_argument("--skip-fdistribu", action="store_true")
    parser.add_argument("--skip-diags", action="store_true")
    parser.add_argument(
        "--rank-order",
        choices=["row", "col"],
        default="col",
        help="rank_local -> (rank_r, rank_theta) convention for the " "'rst' (1fpp) source only (default: col).",
    )
    parser.add_argument("--max-diag-timesteps", type=int, default=None)
    parser.add_argument(
        "--read-workers", type=int, default=8, help="parallel HDF5 reader threads for fdistribu (default: 8)"
    )


def _parse_phi_reduction(value):
    """Parse --phi-reduction: 'mean', 'none', or an integer slice index.
    Returns (mode, phi_index) where mode is 'mean'/'none'/'first'/'index'
    and phi_index is None or an int."""
    if value in ("mean", "none"):
        return value, None
    try:
        return "index", int(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"--phi-reduction must be 'mean', 'none', or an integer, got: {value!r}") from exc


def _first(pattern):
    """Return the first path matching *pattern*, or raise FileNotFoundError."""
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(pattern)
    return matches[0]


def discover(run_dir, species_names):
    """Locate species directories, parse the DATA file, and load mesh arrays from the first species' mesh5d file."""
    species_dirs = [os.path.join(run_dir, s) for s in species_names]
    for d in species_dirs:
        if not os.path.isdir(d):
            raise FileNotFoundError(d)
    data = decomposition.parse_DATA_file(os.path.join(run_dir, "DATA"))
    mesh5d = _first(os.path.join(species_dirs[0], "init_state", "mesh5d_r*.h5"))
    with h5py.File(mesh5d) as f:
        mesh = {k: f[k][()] for k in ("rg", "thetag", "phig", "vparg", "mug")}
    return species_dirs, data, mesh


def convert_initconfig(species_dirs, mesh, out_dir, progress=print):
    """Read init_state/magnet_config/data HDF5 files and write GyselaX_initconfig.nc; returns minor_radius."""
    init_path = _first(os.path.join(species_dirs[0], "init_state", "init_state_r*.h5"))
    magnet_path = _first(os.path.join(species_dirs[0], "init_state", "magnet_config_r*.h5"))
    data_path = _first(os.path.join(species_dirs[0], "init_state", "data_r000.h5"))

    with h5py.File(data_path) as f:
        minor_radius = float(np.asarray(f["DATA/MESH/minor_radius"][()]).reshape(-1)[0])
        kappa = float(np.asarray(f["DATA/EQUIL/kappa_elongation"][()]).reshape(-1)[0])
        delta = float(np.asarray(f["DATA/EQUIL/delta_triangularity"][()]).reshape(-1)[0])
        beta = float(np.asarray(f["DATA/EQUIL/beta_toro"][()]).reshape(-1)[0])

    with h5py.File(init_path) as f:
        R0 = float(np.asarray(f["R0"][()]).reshape(-1)[0])
        time_init = float(np.asarray(f["time_init"][()]).reshape(-1)[0]) if "time_init" in f else 0.0

    with h5py.File(magnet_path) as f:
        safety_factor = np.asarray(f["safety_factor"][()]).reshape(-1)
        R_2d, Z_2d = f["R"][()], f["Z"][()]
        B_2d = f["B"][()]
        B_gradr_2d = f["B_gradr"][()]
        B_gradtheta_2d = f["B_gradtheta"][()]
        B_gradphi_2d = f["B_gradphi"][()]
        g_2d = {c: f[c][()] for c in ("g11", "g12", "g13", "g21", "g22", "g23", "g31", "g32", "g33")}
        gradx_2d = {
            c: f[c][()]
            for c in (
                "gradx1gradx1",
                "gradx1gradx2",
                "gradx1gradx3",
                "gradx2gradx1",
                "gradx2gradx2",
                "gradx2gradx3",
                "gradx3gradx1",
                "gradx3gradx2",
                "gradx3gradx3",
            )
        }

    masses, charges, ns0, Ts0 = [], [], [], []
    for s_idx, species_dir in enumerate(species_dirs):
        real_sp_num = int(os.path.basename(species_dir.rstrip("/")).replace("sp", ""))
        sp_init = _first(os.path.join(species_dir, "init_state", "init_state_r*.h5"))
        with h5py.File(sp_init) as f:
            hat_As, hat_Zs = f["hat_As"][()], f["hat_Zs"][()]
            masses.append(float(hat_As[real_sp_num]))
            charges.append(float(hat_Zs[real_sp_num]))
            ns0.append(np.asarray(f["ns0"][()]).reshape(-1))
            Ts0.append(np.asarray(f["Ts0"][()]).reshape(-1))

    out_path = os.path.join(out_dir, "GyselaX_initconfig.nc")
    write_initconfig.build_initconfig(
        rg=mesh["rg"],
        thetag=mesh["thetag"],
        phig=mesh["phig"],
        vparg=mesh["vparg"],
        mug=mesh["mug"],
        minor_radius=minor_radius,
        R0=R0,
        kappa=kappa,
        delta=delta,
        beta=beta,
        safety_factor=safety_factor,
        masses=masses,
        charges=charges,
        ns0=ns0,
        Ts0=Ts0,
        R_2d=R_2d,
        Z_2d=Z_2d,
        B_2d=B_2d,
        B_gradr_2d=B_gradr_2d,
        B_gradtheta_2d=B_gradtheta_2d,
        B_gradphi_2d=B_gradphi_2d,
        g_2d=g_2d,
        gradx_2d=gradx_2d,
        time_init=time_init,
        out_path=out_path,
        progress=progress,
    )
    return minor_radius


def convert_diags(species_dirs, minor_radius, mesh, out_dir, phi_mode, phi_index, max_timesteps=None, progress=print):
    """Write one GyselaX_d<N>.nc per timestep from moment3D+Phi3D, falling back to rprof_GC+Phi2D."""
    per_species, _ = zip(*(sources.index_moment3d(d) for d in species_dirs))
    phi3d_map = sources.index_phi3d(species_dirs[0])

    common = set(per_species[0])
    for idx in per_species[1:]:
        common &= set(idx)
    common &= set(phi3d_map)
    common = sorted(common)

    if common:
        progress(f"  {len(common)} timesteps with complete moment3D + Phi3D data")
        if max_timesteps:
            common = common[:max_timesteps]
        for i, t in enumerate(common):
            write_diag.build_diag_dataset(
                species_dirs=species_dirs,
                minor_radius=minor_radius,
                time_diag=t,
                moment_files=[idx[t] for idx in per_species],
                phi3d_path=phi3d_map[t],
                out_path=os.path.join(out_dir, DIAGNOSTICS_DIR, f"GyselaX_d{i:05d}.nc"),
                phi_mode=phi_mode,
                phi_index=phi_index,
                progress=progress,
            )
        return len(common)

    progress(
        "  no moment3D+Phi3D data; trying rprof_GC+Phi2D fallback (density/temperature only, no parallel_momentum)"
    )

    rprof_per_species = [sources.index_rprof_gc(d) for d in species_dirs]
    phi2d_map = sources.index_phi2d(species_dirs[0])
    common_fb = set(rprof_per_species[0])
    for idx in rprof_per_species[1:]:
        common_fb &= set(idx)
    common_fb &= set(phi2d_map)
    common_fb = sorted(common_fb)

    progress(f"  {len(common_fb)} timesteps with complete rprof_GC + Phi2D data")
    if not common_fb:
        progress(
            f"  per-source file counts: rprof_GC={[len(i) for i in rprof_per_species]}, "
            f"Phi2D={len(phi2d_map)}; cannot write GyselaX_d*.nc for this run"
        )
        return 0

    if max_timesteps:
        common_fb = common_fb[:max_timesteps]
    for i, t in enumerate(common_fb):
        write_diag.build_diag_dataset_fallback(
            species_dirs=species_dirs,
            minor_radius=minor_radius,
            time_diag=t,
            rprof_files=[idx[t] for idx in rprof_per_species],
            phi2d_path=phi2d_map[t],
            thetag=mesh["thetag"],
            out_path=os.path.join(out_dir, DIAGNOSTICS_DIR, f"GyselaX_d{i:05d}.nc"),
            phi_mode=phi_mode,
            progress=progress,
        )
    return len(common_fb)


def _pick_source_all_timesteps(species_dirs, source, restart_n):
    """Returns (kind, list_of_(per_species_raw_files, time_diag)).

    kinds:
      "f5d"          -> per_species_raw_files[s] = {(rr, rt, mu): path}
      "rst"          -> per_species_raw_files[s] = {(mu_id, p_flat): path}
      "rst-parallel" -> per_species_raw_files[s] = {mu_id: path}
    """
    if source in ("auto", "f5d"):
        all_groups = [decomposition.find_f5d_all(d) for d in species_dirs]
        common_indices = sorted(set(all_groups[0]) & set(all_groups[1]) if len(all_groups) > 1 else set(all_groups[0]))
        if common_indices:
            timesteps = []
            for idx in common_indices:
                master = all_groups[0][idx][0]
                if master is None:
                    continue
                with h5py.File(master) as f:
                    t = float(np.asarray(f["time_diag"][()]).reshape(-1)[0])
                # raw rank file maps: {(rr, rt, mu): path}
                per_species = [all_groups[s][idx][1] for s in range(len(species_dirs))]
                timesteps.append((per_species, t))
            if timesteps:
                return "f5d", timesteps
        if source == "f5d":
            raise FileNotFoundError("No f5D data found")

    if source in ("auto", "rst"):
        available_n = set()
        for d in species_dirs:
            rst_dir = os.path.join(d, "rst_files")
            for path in glob.glob(os.path.join(rst_dir, "mu*", "gys_rst.*.fn.p*.h5")):
                m = decomposition.RST_RANK_RE.search(os.path.basename(path))
                if m:
                    available_n.add(int(m.group(2)))
        if restart_n is not None:
            available_n = {restart_n}
        for d in species_dirs:
            files, n = decomposition.find_rst_files(d, None)
            print(f"  {d}: found {len(files)} files, latest n={n}")
        timesteps = []
        for n in sorted(available_n):
            results = [decomposition.find_rst_files(d, n) for d in species_dirs]
            if not all(files for files, _ in results):
                continue
            with h5py.File(os.path.join(species_dirs[0], "rst_files", f"metadata.n{n}.h5")) as f:
                t = float(np.asarray(f["time_diag"][()]).reshape(-1)[0])
            timesteps.append(([files for files, _ in results], t))
        if timesteps:
            return "rst", timesteps
        if source == "rst":
            raise FileNotFoundError("No rst_files data found")

    if source in ("auto", "rst-parallel"):
        results = [decomposition.find_rst_parallel_files(d, restart_n) for d in species_dirs]
        if all(files for files, _ in results):
            timesteps = []
            for n in sorted({n for _, n in results}):
                r2 = [decomposition.find_rst_parallel_files(d, n) for d in species_dirs]
                with h5py.File(os.path.join(species_dirs[0], "rst_files", f"metadata.n{n}.h5")) as f:
                    t = float(np.asarray(f["time_diag"][()]).reshape(-1)[0])
                timesteps.append(([files for files, _ in r2], t))
            if timesteps:
                return "rst-parallel", timesteps
        if source == "rst-parallel":
            raise FileNotFoundError("No rst_files 'parallel' variant found")

    raise FileNotFoundError(f"No data found for source={source}")


def convert_fdistribu(
    species_dirs,
    data,
    mesh,
    minor_radius,
    out_dir,
    source,
    phi_mode,
    phi_index,
    *,
    restart_n,
    rank_order="col",
    n_read_workers=8,
    progress=print,
):
    """Detect the best available fdistribu source and write one GyselaX_fdistribu_d<N>.nc per timestep."""
    kind, timesteps = _pick_source_all_timesteps(species_dirs, source, restart_n)
    progress(f"  using source: {kind} ({len(timesteps)} timestep(s))")

    layouts = [decomposition.ParallelLayout.from_DATA_dict(data) for _ in species_dirs]

    n_written = 0
    for i, (per_species_files, time_diag) in enumerate(timesteps):
        out_path = os.path.join(out_dir, FDISTRIBU_DIR, f"GyselaX_fdistribu_d{i:05d}.nc")

        # Fast path: pass raw file maps; write_fdistribu does parallel reads
        # and a single bulk write per species.
        write_fdistribu.write_fdistribu_file(
            out_path=out_path,
            species_layouts=layouts,
            species_blocks=[],
            rg=mesh["rg"],
            thetag=mesh["thetag"],
            phig=mesh["phig"],
            vparg=mesh["vparg"],
            mug=mesh["mug"],
            minor_radius=minor_radius,
            time_diag=time_diag,
            phi_mode=phi_mode,
            phi_index=phi_index,
            _species_files=per_species_files,
            _source_kind=kind,
            _rank_order=rank_order,
            n_read_workers=n_read_workers,
            progress=progress,
        )
        n_written += 1

    return n_written


def convert_f90(args):
    """Top-level conversion: initconfig, diagnostics, and fdistribu for one f90 GYSELA run."""
    os.makedirs(args.out_dir, exist_ok=True)
    # Species names order is inverted because:
    # cpp wants : sp0 = electrons, sp1 = ions
    # f90 gives : sp0 = ions, sp1 = electrons
    # Will need to be more robust for the multi ionic species case
    species_names = ["sp1", "sp0"]

    print("Discovering run layout...")
    species_dirs, data, mesh = discover(args.run_dir, species_names)

    print("Writing GyselaX_initconfig.nc...")
    minor_radius = convert_initconfig(species_dirs, mesh, args.out_dir)

    phi_mode, phi_index = _parse_phi_reduction(args.phi_reduction)

    n_diag = 0
    if not args.skip_diags:
        os.makedirs(os.path.join(args.out_dir, DIAGNOSTICS_DIR), exist_ok=True)
        print("Converting diagnostics...")
        n_diag = convert_diags(
            species_dirs,
            minor_radius,
            mesh,
            args.out_dir,
            phi_mode,
            phi_index,
            max_timesteps=args.max_diag_timesteps,
        )

    n_fdist = 0
    if not args.skip_fdistribu:
        os.makedirs(os.path.join(args.out_dir, FDISTRIBU_DIR), exist_ok=True)
        print("Converting fdistribu...")
        n_read_workers = getattr(args, "read_workers", 8)
        try:
            n_fdist = convert_fdistribu(
                species_dirs,
                data,
                mesh,
                minor_radius,
                args.out_dir,
                args.source,
                phi_mode,
                phi_index,
                restart_n=args.restart_n,
                rank_order=args.rank_order,
                n_read_workers=n_read_workers,
            )
        except FileNotFoundError as e:
            print(f"  skipping fdistribu: {e}")

    print(f"\nDone: GyselaX_initconfig.nc, {n_diag} diag file(s), " f"{n_fdist} fdistribu file(s) -> {args.out_dir}")


def main(args=None):
    """CLI entry point; parses argv when *args* is None, then calls convert_f90."""
    if args is None:
        parser = argparse.ArgumentParser(description=__doc__)
        setup_convert_f90_parser(parser)
        args = parser.parse_args()

    convert_f90(args)


if __name__ == "__main__":
    main()
