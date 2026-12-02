"""Collision diagnostics of Gysela-X++ runs: relaxation tests, simulation vs theory.

The diagnostics are chosen with --diag (one, several, or all). Without --diag,
the available ones are listed and nothing is run.

    python collisions.py -i SIMDIR                                 # list the diagnostics
    python collisions.py -i SIMDIR --diag relaxation --nu_ref 2.8e-5
    python collisions.py -i SIMDIR --diag all --nu_ref 2.8e-5 --tmin 100 --tmax 400 -o ./figs

Diagnostics
-----------
relaxation  (old post-processing choice 104; -s a b, default: the first two species)
    Two species relax towards each other. From density, Upar, temperature:

        V_par,s(tor1, t) = <n Upar [- kappa_s Pi_par]> / (sqrt(A_s) <n>)   (common unit, N1)
        T_s(tor1, t)     = Tir = <n T>/<n> + <n Upar^2>/(3<n>)          (--temperature Tir)
                         or      <n T>/<n>                               (--temperature iso)

        tau_V = 1 / (nu_ab + nu_ba)
        tau_T = (A_a + A_b) / (2 (A_a nu_ab + A_b nu_ba))

    compared with the fits of ln|V_a - V_b| and ln|T_a - T_b| against t.

anisotropy  (old post-processing choice 103; -s k ..., default: every species)
    T_par and T_perp of one species relax towards each other:

        T_par = <n T_par>/<n>, T_perp = <n T_perp>/<n>, T_tot = (2 T_perp + T_par)/3
        tau = 1 / (iso_factor nu_aa),  iso_factor = 1.6 (--iso_factor)

    T_par = <P_par>/<n>, T_perp = <P_perp>/<n> from parallel/perpendicular_pressure_GC
    (Gysela-X++, December 2026 on). Older outputs save one temperature only: the
    diagnostic then needs T_par, T_perp datasets named by --tpar_name, --tperp_name
    (default temperature_par, temperature_perp) and stops with a message otherwise.

Collision frequencies (no collision output in Gysela-X++)
---------------------------------------------------------
  --nu_ref X     GYSELA's operator frequency, from the C++ input nu_ref (= nu_pp / Omega_c,ref)
                 and the flux-surface-averaged n, T of the species, at every time and radius:

                     nu_ab = A_D Z_a^2 Z_b^2 n_b / (v_Ta^2 + v_Tb^2)^{3/2} (1/A_a)(1/A_a + 1/A_b),
                     v_Ts^2 = T_s / A_s,   A_D = sqrt(2) nu_ref

                 (like species: nu_aa = nu_ref Z^4 n / (sqrt(A) T^{3/2})).
                 --nu_ref_is AD uses A_D = nu_ref instead: whether nu_ref is A_D or
                 A_D/sqrt(2) is still open in the normalisation note (Sec. 5.3).
  --nu_ab, --nu_ba, --nu_aa   constants instead
  neither        tau_theo is not computed; the measured decay times are.

For every diagnostic:
    * -t keeps the times up to that timestep (int) or time (float), as GAM_dynamics;
      --tmin, --tmax set the fit window; nu is averaged over the window;
    * the fit uses the points from the start of the window until the difference
      changes sign or drops below --floor times its maximum (noise level);
    * the time traces are at --radius (default: the grid point nearest the mean of
      tor1, as the old post-processing); tau_theo and tau_fit are also given at
      every radius;
    * A_s, Z_s are 'masses', 'charges' of GyselaX_initconfig.nc (--As/--Zs override them).

Output, in <output>/collisions/:
    collision_relaxation_sp<a>_sp<b>.nc  + _V_, _T_, _tau_profiles_ .png
    collision_anisotropy_sp<k>.nc        + .png

Adding a diagnostic: write run_<name>(args, field, geom, species) and register it
in DIAGS (end of the file).
"""
import argparse
import os

import numpy as np
import xarray as xr

from gyselax.diagnostics.Field import Field

import fields_X as fx
import fsavg_quantities as fq
from geometry_X import GeometryX

SUBDIR = "collisions"


# =============================================================================
# Collision frequency, theory, measurement
# =============================================================================
NU_REF_CONVENTIONS = ("AD_over_sqrt2", "AD")


def gysela_nu(nu_ref, Za, Zb, Aa, Ab, n_b, T_a, T_b, nu_ref_is="AD_over_sqrt2"):
    """GYSELA collision frequency nu_ab of species a on b (normalised to Omega_c,ref).

        nu_ab = A_D Za^2 Zb^2 n_b / (T_a/A_a + T_b/A_b)^{3/2} (1/A_a)(1/A_a + 1/A_b)

    nu_ref    : C++ input nu_ref/Omega_c,ref (Braginskii proton-proton frequency at
                the reference values)
    nu_ref_is : "AD_over_sqrt2" (default): nu_ref = A_D/sqrt(2), i.e. A_D = sqrt(2) nu_ref,
                as concluded in the project note (RH collisional test, App. D);
                "AD": nu_ref = A_D. Still open in the normalisation note (Sec. 5.3);
                the two differ by sqrt(2) in nu and in tau_theo.
    Momentum is conserved: A_a n_a nu_ab = A_b n_b nu_ba.
    """
    if nu_ref_is not in NU_REF_CONVENTIONS:
        raise ValueError(f"nu_ref_is must be one of {NU_REF_CONVENTIONS}")
    A_D = np.sqrt(2.0) * nu_ref if nu_ref_is == "AD_over_sqrt2" else nu_ref
    vT2 = np.asarray(T_a) / Aa + np.asarray(T_b) / Ab
    return A_D * Za ** 2 * Zb ** 2 * np.asarray(n_b) / vT2 ** 1.5 / Aa * (1.0 / Aa + 1.0 / Ab)


def theory_times(nu_ab, nu_ba, As_a, As_b):
    """(tau_V, tau_T) of the two-species relaxation, for arrays or scalars.

        tau_V = 1 / (nu_ab + nu_ba)
        tau_T = (A_a + A_b) / (2 (A_a nu_ab + A_b nu_ba))
    """
    nu_ab, nu_ba = np.asarray(nu_ab, dtype=float), np.asarray(nu_ba, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0 / (nu_ab + nu_ba), (As_a + As_b) / (2.0 * (As_a * nu_ab + As_b * nu_ba))


def isotropisation_time(nu_aa, iso_factor=1.6):
    """Theoretical decay time of T_par - T_perp:  tau = 1 / (iso_factor * nu_aa)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0 / (iso_factor * np.asarray(nu_aa, dtype=float))


def decay_time(t, delta, floor=1e-3, min_points=3):
    """Exponential decay time of |delta(t)| from a fit of ln|delta| = c + s t.

    Points are used from the start until |delta| first drops below
    floor * max|delta| or delta changes sign (noise level reached).
    Returns dict(tau, slope, intercept, used (bool mask)); tau = NaN if fewer than
    min_points are usable or if |delta| is not decreasing (slope >= 0).
    """
    t, delta = np.asarray(t, dtype=float), np.asarray(delta, dtype=float)
    used = np.zeros(t.size, dtype=bool)
    scale = np.nanmax(np.abs(delta)) if delta.size else 0.0
    if not scale > 0:
        return dict(tau=np.nan, slope=np.nan, intercept=np.nan, used=used)
    sign = np.sign(delta[0])
    for i, d in enumerate(delta):
        if np.sign(d) != sign or abs(d) < floor * scale:
            break
        used[i] = True
    if used.sum() < min_points:
        return dict(tau=np.nan, slope=np.nan, intercept=np.nan, used=used)
    slope, intercept = np.polyfit(t[used], np.log(np.abs(delta[used])), 1)
    tau = 1.0 / abs(slope) if slope < 0 else np.nan
    return dict(tau=tau, slope=slope, intercept=intercept, used=used)


def time_window(t, tmin=None, tmax=None, min_points=3):
    """Boolean mask of tmin <= t <= tmax (None: no bound)."""
    t = np.asarray(t)
    win = np.ones(t.size, dtype=bool)
    if tmin is not None:
        win &= t >= tmin
    if tmax is not None:
        win &= t <= tmax
    if win.sum() < min_points:
        raise ValueError(f"only {win.sum()} diagnostic times in the window [{tmin}, {tmax}]")
    return win


# =============================================================================
# Time series of flux-surface averages, from the Gysela-X++ fields
# =============================================================================
def species_series(field, geom, s, info, time=None, temperature="Tir", upar_unit="species",
                   bstar_correction=False):
    """Time series (Nt, Nrho) of one species: V_par (common unit), T, T_thermal, n.

    V_par = <n Upar [- kappa Pi_par]>/<n>, / sqrt(A_s) if Upar is per species (N1)
    T     = Tir or <n T>/<n> (temperature); T_thermal = <n T>/<n> (used for nu)
    bstar_correction: remove the B*_par offset kappa Pi_par, Pi_par = P_par + n Upar^2
                      (the saved moments include B*_par; A2 if P_par is not saved)
    """
    m = fx.moments(field, lambda da: fx.truncate_time(da, time).sel(species=s))
    n = m["n"]
    fs = geom.fs_average
    n_fs = fs(n)
    G = m["Gpar"]
    if bstar_correction:
        if geom.mu0J_par is None:
            raise ValueError("--bstar_correction needs mu0J_contra in GyselaX_initconfig.nc")
        kappa = geom.field(fq.bstar_kappa(geom.mu0J_par, geom.B, info.As, info.Zs))
        G = G - kappa * m["Pipar"]
    V = fx.common_velocity(fs(G) / n_fs, info.As, upar_unit)
    T_th = fs((m["Ppar"] + 2 * m["Pperp"]) / 3) / n_fs
    if temperature == "Tir":
        T_out = T_th + fs(m["Gpar"] ** 2 / n) / (3 * n_fs)
    elif temperature == "iso":
        T_out = T_th
    else:
        raise ValueError("temperature must be 'Tir' or 'iso'")
    ds = xr.Dataset(dict(V=V, T=T_out, T_thermal=T_th, n=n_fs)).compute()
    tn = fx.time_name(ds["V"])
    return {k: ds[k].transpose(tn, "tor1").values for k in ds.data_vars} | dict(
        t=ds[tn].values, rg=ds["tor1"].values)


def relaxation_data(field, geom, a, b, info, time=None, temperature="Tir", upar_unit="species",
                    bstar_correction=False, nu_ref=None, nu_const=None, nu_ref_is="AD_over_sqrt2"):
    """V_par, T of species a and b, and nu_ab, nu_ba (Nt, Nrho), NaN if unknown."""
    sa = species_series(field, geom, a, info[a], time, temperature, upar_unit, bstar_correction)
    sb = species_series(field, geom, b, info[b], time, temperature, upar_unit, bstar_correction)
    out = dict(t=sa["t"], rg=sa["rg"], V={a: sa["V"], b: sb["V"]}, T={a: sa["T"], b: sb["T"]},
               n={a: sa["n"], b: sb["n"]}, nu_note=[])
    if nu_const is not None:
        out["nu_ab"] = np.full_like(sa["n"], nu_const[0])
        out["nu_ba"] = np.full_like(sa["n"], nu_const[1])
        out["nu_note"].append(f"nu_ab = {nu_const[0]:g}, nu_ba = {nu_const[1]:g} (given)")
    elif nu_ref is not None:
        A, Z = (info[a].As, info[b].As), (info[a].Zs, info[b].Zs)
        out["nu_ab"] = gysela_nu(nu_ref, Z[0], Z[1], A[0], A[1], sb["n"], sa["T_thermal"], sb["T_thermal"],
                                 nu_ref_is)
        out["nu_ba"] = gysela_nu(nu_ref, Z[1], Z[0], A[1], A[0], sa["n"], sb["T_thermal"], sa["T_thermal"],
                                 nu_ref_is)
        out["nu_note"].append(f"nu from nu_ref = {nu_ref:g} ({nu_ref_is}) and <n>, <nT>/<n> (GYSELA formula)")
    else:
        out["nu_ab"] = out["nu_ba"] = np.full_like(sa["n"], np.nan)
        out["nu_note"].append("no collision frequency: give --nu_ref or --nu_ab --nu_ba for tau_theo")
    return out


def anisotropy_data(field, geom, a, info, time=None, tpar_name=None,
                    tperp_name=None, nu_ref=None, nu_aa=None, nu_ref_is="AD_over_sqrt2"):
    """T_par, T_perp, T_tot, <n>, nu_aa (Nt, Nrho) of species a.

    T_par = <P_par>/<n>, T_perp = <P_perp>/<n> from the saved pressures, or, if
    tpar_name/tperp_name are given (or the pressures are not saved), <n T_par>/<n>
    and <n T_perp>/<n> from temperature datasets of these names.
    """
    def var(name):
        return fx.truncate_time(fx.get_var(field, name), time).sel(species=a)

    n = var("density")
    fs = geom.fs_average
    n_fs = fs(n)
    pressures = fx.has_saved(field, "Ppar") and fx.has_saved(field, "Pperp")
    if tpar_name is None and tperp_name is None and pressures:
        P_par, P_perp = fs(var("Ppar")), fs(var("Pperp"))
    else:
        tpar_name = tpar_name or "temperature_par"
        tperp_name = tperp_name or "temperature_perp"
        missing = [v for v in (tpar_name, tperp_name) if v not in field]
        if missing:
            raise ValueError(
                f"--diag anisotropy needs parallel_pressure_GC and perpendicular_pressure_GC, "
                f"or temperatures {tpar_name}, {tperp_name}: not saved in this run "
                f"({', '.join(missing)} missing; saved: {field.time_dep_keys}). "
                f"Give their names with --tpar_name/--tperp_name if they are saved under "
                f"other names.")
        P_par, P_perp = fs(n * var(tpar_name)), fs(n * var(tperp_name))
    ds = xr.Dataset(dict(Tpar=P_par / n_fs, Tperp=P_perp / n_fs, n=n_fs)).compute()
    tn = fx.time_name(ds["n"])
    out = {k: ds[k].transpose(tn, "tor1").values for k in ds.data_vars}
    out.update(t=ds[tn].values, rg=ds["tor1"].values, nu_note=[])
    out["Ttot"] = (2 * out["Tperp"] + out["Tpar"]) / 3
    if nu_aa is not None:
        out["nu_aa"] = np.full_like(out["n"], nu_aa)
        out["nu_note"].append(f"nu_aa = {nu_aa:g} (given)")
    elif nu_ref is not None:
        A, Z = info[a].As, info[a].Zs
        out["nu_aa"] = gysela_nu(nu_ref, Z, Z, A, A, out["n"], out["Ttot"], out["Ttot"], nu_ref_is)
        out["nu_note"].append(f"nu_aa from nu_ref = {nu_ref:g} ({nu_ref_is}), <n> and T_tot (GYSELA formula)")
    else:
        out["nu_aa"] = np.full_like(out["n"], np.nan)
        out["nu_note"].append("no collision frequency: give --nu_ref or --nu_aa for tau_theo")
    return out


def window_mean(x, win, axis=0):
    """Mean over the fit window, NaN (without warning) if x is all NaN."""
    x = np.asarray(x, dtype=float)[win]
    if not np.isfinite(x).any():
        return np.full(x.shape[1:] if axis == 0 and x.ndim > 1 else (), np.nan)
    return np.nanmean(x, axis=axis)


def mid_radius(rg):
    return int(np.argmin(np.abs(rg - rg.mean())))          # as the old script


def analyse(data, a, b, info, ir=None, tmin=None, tmax=None, floor=1e-3):
    """Two-species decay times at one radius (ir) and at every radius, in [tmin, tmax]."""
    t = data["t"]
    win = time_window(t, tmin, tmax)
    dV = data["V"][a] - data["V"][b]
    dT = data["T"][a] - data["T"][b]
    tauV_th, tauT_th = theory_times(window_mean(data["nu_ab"], win), window_mean(data["nu_ba"], win),
                                    info[a].As, info[b].As)
    prof = dict(tauV_theo=tauV_th, tauT_theo=tauT_th,
                tauV_simu=np.array([decay_time(t[win], dV[win, i], floor)["tau"] for i in range(dV.shape[1])]),
                tauT_simu=np.array([decay_time(t[win], dT[win, i], floor)["tau"] for i in range(dT.shape[1])]))
    ir = mid_radius(data["rg"]) if ir is None else ir
    fitV, fitT = decay_time(t[win], dV[win, ir], floor), decay_time(t[win], dT[win, ir], floor)
    return dict(ir=ir, window=win, dV=dV, dT=dT, fitV=fitV, fitT=fitT, profiles=prof,
                tauV_theo=tauV_th[ir], tauT_theo=tauT_th[ir],
                tauV_simu=fitV["tau"], tauT_simu=fitT["tau"])


def analyse_anisotropy(data, ir=None, tmin=None, tmax=None, floor=1e-3, iso_factor=1.6):
    """Decay time of T_par - T_perp at one radius (ir) and at every radius."""
    t = data["t"]
    win = time_window(t, tmin, tmax)
    dT = data["Tpar"] - data["Tperp"]
    tau_th = isotropisation_time(window_mean(data["nu_aa"], win), iso_factor)
    tau_sim = np.array([decay_time(t[win], dT[win, i], floor)["tau"] for i in range(dT.shape[1])])
    ir = mid_radius(data["rg"]) if ir is None else ir
    fit = decay_time(t[win], dT[win, ir], floor)
    return dict(ir=ir, window=win, dT=dT, fit=fit, iso_factor=iso_factor,
                profiles=dict(tau_theo=tau_th, tau_simu=tau_sim),
                tau_theo=tau_th[ir], tau_simu=fit["tau"])


# =============================================================================
# Output: netCDF and figures
# =============================================================================
def _save(name, series, profiles, rg, t, attrs):
    os.makedirs(os.path.dirname(name) or ".", exist_ok=True)
    ds = xr.Dataset({k: (("time_diag", "tor1"), v) for k, v in series.items()}
                    | {k: (("tor1",), v) for k, v in profiles.items()},
                    coords=dict(time_diag=t, tor1=rg))
    ds.attrs.update({k: (np.nan if v is None else v) for k, v in attrs.items()})
    ds.to_netcdf(name)
    print(f"saved: {name}")


def _plot_trace(ax1, ax2, t, win, ya, yb, la, lb, d, fit, th, sim, rlab, dlab):
    navy, crimson = "#2A5CAA", "#C0233A"
    ax1.plot(t, ya, color=navy, ls="-", lw=2, label=la)
    ax1.plot(t, yb, color=crimson, ls="--", lw=2, label=lb)
    ax1.set_title(rlab, loc="left", fontsize=10)
    with np.errstate(divide="ignore"):
        ax2.plot(t, np.log(np.abs(d)), color=navy, ls="-", lw=2, marker="o", ms=3, label=dlab)
    tw = t[win][fit["used"]]
    if tw.size and np.isfinite(fit["slope"]):
        ax2.plot(tw, fit["intercept"] + fit["slope"] * tw, color=crimson, ls="--", lw=2, label="fit")
    ax2.text(0.5, 0.72, f"$\\omega_{{c0}}\\tau_{{theo}}$ = {th:.4g}\n$\\omega_{{c0}}\\tau_{{simu}}$ = {sim:.4g}",
             transform=ax2.transAxes, fontsize=12, bbox=dict(facecolor="white", alpha=0.7))
    for ax in (ax1, ax2):
        ax.set_xlabel(r"$\omega_{c0}\,t$"); ax.legend(); ax.grid(alpha=0.3)


def _plot_tau_profiles(axes, x, xlabel, items):
    navy, crimson = "#2A5CAA", "#C0233A"
    for ax, (title, theo, simu, theo_label) in zip(axes, items):
        ax.plot(x, theo, color=navy, ls="-", lw=2, label=theo_label)
        ax.plot(x, simu, color=crimson, ls="--", lw=2, marker="o", mfc="none", markevery=6,
                label="Diag-post-process fit")
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel); ax.legend(); ax.grid(alpha=0.3)


def plot_relaxation(data, res, a, b, out_dir, minor_radius=None):
    import matplotlib.pyplot as plt
    t, ir, win, rg = data["t"], res["ir"], res["window"], data["rg"]
    rlab = f"tor1/a = {rg[ir] / minor_radius:.3g}" if minor_radius else f"tor1 = {rg[ir]:.3g}"
    names = []
    for key, lab, fit, th, sim in (("V", r"V_{\parallel,", res["fitV"], res["tauV_theo"], res["tauV_simu"]),
                                   ("T", "T_{", res["fitT"], res["tauT_theo"], res["tauT_simu"])):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
        _plot_trace(ax1, ax2, t, win, data[key][a][:, ir], data[key][b][:, ir],
                    f"${lab}{a}}}$  (sp{a})", f"${lab}{b}}}$  (sp{b})", res["d" + key][:, ir], fit, th, sim,
                    rlab, rf"$\ln|{lab}{a}}} - {lab}{b}}}|$")
        fig.suptitle(f"Diag-post-process: collisional relaxation of {'V_par' if key == 'V' else 'T'}, "
                     f"sp{a} - sp{b}")
        fig.tight_layout()
        os.makedirs(out_dir, exist_ok=True)
        names.append(os.path.join(out_dir, f"collision_relaxation_{key}_sp{a}_sp{b}.png"))
        fig.savefig(names[-1], dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x = rg / minor_radius if minor_radius else rg
    p = res["profiles"]
    _plot_tau_profiles(axes, x, "tor1 / a" if minor_radius else "tor1",
                       [(rf"$\omega_{{c0}}\tau_{k}$", p[f"tau{k}_theo"], p[f"tau{k}_simu"], "theory")
                        for k in ("V", "T")])
    fig.tight_layout()
    names.append(os.path.join(out_dir, f"collision_relaxation_tau_profiles_sp{a}_sp{b}.png"))
    fig.savefig(names[-1], dpi=150)
    plt.close(fig)
    for n_ in names:
        print(f"figure: {n_}")
    return names


def plot_anisotropy(data, res, a, out_dir, minor_radius=None):
    import matplotlib.pyplot as plt
    t, ir, win, rg = data["t"], res["ir"], res["window"], data["rg"]
    rlab = f"sp{a}, " + (f"tor1/a = {rg[ir] / minor_radius:.3g}" if minor_radius else f"tor1 = {rg[ir]:.3g}")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 4.5))
    _plot_trace(ax1, ax2, t, win, data["Tperp"][:, ir], data["Tpar"][:, ir], r"$T_\perp$", r"$T_\parallel$",
                res["dT"][:, ir], res["fit"], res["tau_theo"], res["tau_simu"], rlab,
                r"$\ln|T_\parallel - T_\perp|$")
    ax1.plot(t, data["Ttot"][:, ir], color="0.35", ls=":", lw=2, label=r"$T_{tot}=(2T_\perp+T_\parallel)/3$")
    ax1.legend()
    x = rg / minor_radius if minor_radius else rg
    _plot_tau_profiles([ax3], x, "tor1 / a" if minor_radius else "tor1",
                       [(r"$\omega_{c0}\tau$ of $T_\parallel - T_\perp$", res["profiles"]["tau_theo"],
                         res["profiles"]["tau_simu"], f"theory 1/({res['iso_factor']:g} $\\nu_{{aa}}$)")])
    fig.suptitle(f"Diag-post-process: relaxation of the temperature anisotropy, sp{a}")
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.join(out_dir, f"collision_anisotropy_sp{a}.png")
    fig.savefig(name, dpi=150)
    plt.close(fig)
    print(f"figure: {name}")
    return name


# =============================================================================
# Diagnostics  (one run_<diag>(args, field, geom, species) per diagnostic)
# =============================================================================
def _radius_index(args, rg):
    return None if args.radius is None else int(np.argmin(np.abs(rg - args.radius)))


def run_relaxation(args, field, geom, species):
    """Two-species relaxation of V_par and T (old choice 104); species = (a, b)."""
    a, b = species
    info = fx.species_table(field, args.As, args.Zs)
    for s in (a, b):
        print(f"sp{s} {info[s].name}: As = {info[s].As:g}, Zs = {info[s].Zs:g}")
    nu_const = (args.nu_ab, args.nu_ba) if args.nu_ab is not None and args.nu_ba is not None else None
    data = relaxation_data(field, geom, a, b, info, args.time, args.temperature, args.upar_unit,
                           args.bstar_correction, args.nu_ref, nu_const, args.nu_ref_is)
    res = analyse(data, a, b, info, _radius_index(args, data["rg"]), args.tmin, args.tmax, args.floor)

    win, ir = res["window"], res["ir"]
    print(f"\n{win.sum()} diagnostic times, t = {data['t'][win].min():g} .. {data['t'][win].max():g};"
          f"  radius tor1 = {data['rg'][ir]:.4g} (index {ir})")
    for note in data["nu_note"]:
        print("  " + note)
    print(f"  <nu_ab> = {window_mean(data['nu_ab'][:, ir], win):.4e},  "
          f"<nu_ba> = {window_mean(data['nu_ba'][:, ir], win):.4e}")
    print(f"\n{'':10}{'tau theory':>14}{'tau fit':>14}{'rel. diff':>12}{'points':>8}")
    for k, fit in (("V_par", res["fitV"]), ("T", res["fitT"])):
        th, sim = res[f"tau{k[0]}_theo"], res[f"tau{k[0]}_simu"]
        print(f"{k:10}{th:14.4g}{sim:14.4g}{abs(sim - th) / th:12.2e}{int(fit['used'].sum()):8d}")

    out_dir = os.path.join(args.output or args.path, SUBDIR)
    series = {f"{q}_sp{s}": data[q][s] for q in ("V", "T", "n") for s in (a, b)}
    series.update(nu_ab=data["nu_ab"], nu_ba=data["nu_ba"])
    _save(os.path.join(out_dir, f"collision_relaxation_sp{a}_sp{b}.nc"), series, res["profiles"],
          data["rg"], data["t"],
          dict(species_a=a, species_b=b, As_a=info[a].As, As_b=info[b].As, Zs_a=info[a].Zs, Zs_b=info[b].Zs,
               ir=ir, tor1=data["rg"][ir], tauV_theo=res["tauV_theo"], tauT_theo=res["tauT_theo"],
               tauV_simu=res["tauV_simu"], tauT_simu=res["tauT_simu"], temperature=args.temperature,
               upar_unit=args.upar_unit, bstar_correction=int(args.bstar_correction),
               nu=" ".join(data["nu_note"])))
    plot_relaxation(data, res, a, b, out_dir, args.minor_radius)
    return data, res


def run_anisotropy(args, field, geom, a):
    """Anisotropy relaxation of one species (old choice 103)."""
    info = fx.species_table(field, args.As, args.Zs)
    data = anisotropy_data(field, geom, a, info, args.time, args.tpar_name, args.tperp_name,
                           args.nu_ref, args.nu_aa, args.nu_ref_is)
    res = analyse_anisotropy(data, _radius_index(args, data["rg"]), args.tmin, args.tmax,
                             args.floor, args.iso_factor)
    win, ir = res["window"], res["ir"]
    print(f"\nsp{a} {info[a].name}: {win.sum()} diagnostic times, t = {data['t'][win].min():g} .. "
          f"{data['t'][win].max():g};  radius tor1 = {data['rg'][ir]:.4g} (index {ir})")
    for note in data["nu_note"]:
        print("  " + note)
    print(f"  <nu_aa> = {window_mean(data['nu_aa'][:, ir], win):.4e}")
    th, sim = res["tau_theo"], res["tau_simu"]
    print(f"\n{'':16}{'tau theory':>14}{'tau fit':>14}{'rel. diff':>12}{'points':>8}")
    print(f"{'T_par - T_perp':16}{th:14.4g}{sim:14.4g}{abs(sim - th) / th:12.2e}"
          f"{int(res['fit']['used'].sum()):8d}")
    out_dir = os.path.join(args.output or args.path, SUBDIR)
    _save(os.path.join(out_dir, f"collision_anisotropy_sp{a}.nc"),
          {k: data[k] for k in ("Tpar", "Tperp", "Ttot", "n", "nu_aa")}, res["profiles"], data["rg"], data["t"],
          dict(species=a, ir=ir, tor1=data["rg"][ir], iso_factor=res["iso_factor"], tau_theo=res["tau_theo"],
               tau_simu=res["tau_simu"], floor=args.floor, nu=" ".join(data["nu_note"])))
    plot_anisotropy(data, res, a, out_dir, args.minor_radius)
    return data, res


#: The collision diagnostics. To add one: write run_<name>(args, field, geom, species)
#: and add an entry here. "species" says how -s is used:
#:   "pair": one run for two species (a, b);  "each": one run per species.
DIAGS = {
    "relaxation": dict(run=run_relaxation, species="pair", old_choice=104,
                       help="two species: relaxation of V_par and T towards each other"),
    "anisotropy": dict(run=run_anisotropy, species="each", old_choice=103,
                       help="each species: relaxation of T_par - T_perp"),
}


def describe_diags():
    return "\n".join(f"  {name:<12} {d['help']}  (old choice {d['old_choice']}; "
                     f"-s: {'two species' if d['species'] == 'pair' else 'one or more species'})"
                     for name, d in DIAGS.items())


# =============================================================================
# Driver  (gyselax convention: setup_*_parser + main)
# =============================================================================
def setup_collisions_parser(parser):
    """Setup the parser for the collision diagnostics."""
    parser.add_argument("-i", "--path", required=True, type=str,
                        help="Path to the directory containing the simulation's results.")
    parser.add_argument("--diag", nargs="+", default=None, choices=list(DIAGS) + ["all"],
                        metavar="DIAG",
                        help="diagnostic(s) to run, or 'all':\n" + describe_diags()
                             + "\n(without --diag: list them and stop)")
    parser.add_argument("-t", "--time", required=False, type=fx.int_or_float, default=None,
                        help="Last time kept (e.g. '1' -> int -> timestep, '1.' or '1.0' -> float -> time).")
    parser.add_argument("-o", "--output", action="store", nargs="?", default=None, type=str,
                        required=False, help="output directory (default: simulation folder)")
    parser.add_argument("-s", "--species", type=int, nargs="+", default=None,
                        help="species indices. Pair diagnostics: two species (default: the\n"
                             "first two); per-species diagnostics: any number (default: all)")
    parser.add_argument("--tmin", type=float, default=None, help="start of the fit window")
    parser.add_argument("--tmax", type=float, default=None, help="end of the fit window")
    parser.add_argument("--radius", type=float, default=None,
                        help="tor1 value of the time traces (default: grid point nearest\n"
                             "the mean of tor1, as the old post-processing)")
    parser.add_argument("--floor", type=float, default=1e-3,
                        help="fit until |difference| < floor * its maximum (default 1e-3)")
    parser.add_argument("--nu_ref", type=float, default=None,
                        help="C++ input nu_ref (nu_pp / Omega_c,ref): nu_ab from GYSELA's formula")
    parser.add_argument("--nu_ref_is", choices=NU_REF_CONVENTIONS, default="AD_over_sqrt2",
                        help="meaning of nu_ref in GYSELA's formula: A_D = sqrt(2) nu_ref\n"
                             "(AD_over_sqrt2, default) or A_D = nu_ref (AD); they differ by sqrt(2)")
    parser.add_argument("--nu_ab", type=float, default=None, help="relaxation: constant nu_ab")
    parser.add_argument("--nu_ba", type=float, default=None, help="relaxation: constant nu_ba")
    parser.add_argument("--nu_aa", type=float, default=None, help="anisotropy: constant nu_aa")
    parser.add_argument("--temperature", choices=("Tir", "iso"), default="Tir",
                        help="relaxation: Tir = <nT>/<n> + <nU^2>/(3<n>) as the old\n"
                             "post-processing (with flow energy); iso = <nT>/<n> (without)")
    parser.add_argument("--upar_unit", choices=("species", "common"), default="species",
                        help="relaxation: Upar normalised per species (divided by sqrt(A_s),\n"
                             "default, convention N1) or already in a common unit")
    parser.add_argument("--bstar_correction", action="store_true",
                        help="relaxation: remove the B*_par offset kappa Pi_par from <n Upar>\n"
                             "(only if the saved moments include B*_par)")
    parser.add_argument("--iso_factor", type=float, default=1.6,
                        help="anisotropy: tau_theo = 1/(iso_factor * nu_aa) (default 1.6)")
    parser.add_argument("--tpar_name", default=None,
                        help="anisotropy: dataset of T_par (default: parallel_pressure_GC / n,\n"
                             "or temperature_par for older outputs)")
    parser.add_argument("--tperp_name", default=None,
                        help="anisotropy: dataset of T_perp (default: perpendicular_pressure_GC / n,\n"
                             "or temperature_perp for older outputs)")
    parser.add_argument("--As", type=float, nargs="+", default=None,
                        help="masses of the species (default: 'masses' of the initconfig)")
    parser.add_argument("--Zs", type=float, nargs="+", default=None,
                        help="charges of the species (default: 'charges' of the initconfig)")
    parser.add_argument("--minor_radius", type=float, default=None, help="plot against tor1 / minor_radius")


def main(args=None):
    """Collision diagnostics of Gysela-X++ runs: simulation vs theory.

    Choose them with --diag (several allowed, or 'all'); run without --diag to list them.
    Returns {diag: result}: (data, res) for a pair diagnostic, {species: (data, res)}
    for a per-species one.
    """
    if args is None or isinstance(args, list):
        parser = argparse.ArgumentParser(description=main.__doc__,
                                         formatter_class=argparse.RawTextHelpFormatter)
        setup_collisions_parser(parser)
        args = parser.parse_args(args)
    if not args.diag:
        print("Available collision diagnostics (choose with --diag NAME [NAME ...] or --diag all):\n"
              + describe_diags())
        return {}
    names = list(DIAGS) if "all" in args.diag else list(dict.fromkeys(args.diag))

    field_diag = Field(args.path)
    geom = GeometryX(field_diag)
    found = [int(k) for k in np.atleast_1d(field_diag["species"].values)]
    results = {}
    for name in names:
        d = DIAGS[name]
        print(f"\n=== {name}: {d['help']} (old choice {d['old_choice']}) ===")
        if d["species"] == "pair":
            pair = args.species if args.species is not None else found[:2]
            if len(pair) != 2:
                raise ValueError(f"--diag {name} needs two species, got {pair}")
            results[name] = d["run"](args, field_diag, geom, tuple(pair))
        else:
            results[name] = {s: d["run"](args, field_diag, geom, s) for s in (args.species or found)}
    return results


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError) as e:
        raise SystemExit(f"error: {e}")
