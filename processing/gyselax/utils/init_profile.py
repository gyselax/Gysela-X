"""
Initialization of the density and temperature profiles.

Python port of the Fortran module ``init_profile_class`` (GYSELA,
V. Grandgirard, 2000-06-21), restricted to the density (ns0) and
temperature (Ts0) profiles.

@author H. Betar
"""

import numpy as np

from types import SimpleNamespace

from gyselax.utils.init_prof_func import (
    density_normalization,
    temperature_normalization,
    init_prof_choice1,
    init_prof_choice2,
    init_prof_func_tanh_1,
    init_prof_func_tanh_2,
    init_prof_func_tanh_3,
    init_prof_func_tanh_4,
)

def _uniform_geom(r):
    """Geometry object expected by init_profile / init_prof_func."""
    dr = r[1] - r[0]
    return SimpleNamespace(Nr=len(r) - 1, dr=dr, Lr=r[-1] - r[0], rg=r)


# ***************************************************************************
#  CHOICE 1: 1/T dT/dr = -(1/LT) * cosh^-2((r-rpeak)/deltar)
# ***************************************************************************
def initial_prof_ns0_1(geom, rpeak, inv_Lns0, deltar_ns0):
    ns0_rmin = 10.0e19
    ns0 = init_prof_choice1(geom, rpeak, inv_Lns0, deltar_ns0, ns0_rmin)
    return density_normalization(geom, ns0)


def initial_prof_Ts0_1(geom, rpeak, inv_LTs0, deltar_Ts0):
    Ts0_rmin = 1.3  # keV
    Ts0 = init_prof_choice1(geom, rpeak, inv_LTs0, deltar_Ts0, Ts0_rmin)
    return temperature_normalization(geom, rpeak, Ts0)


# ***************************************************************************
#  CHOICE 2/4 (ORB5 benchmark):
#   1/T dT/dr = -(1/LT)*func_sech(r)*func_tanh(r)
# ***************************************************************************
def initial_prof_ns0_2(geom, rpeak, inv_Lns0, deltar_ns0, func_tanh):
    ns0_rmin = 10.0e19
    ns0 = init_prof_choice2(geom, rpeak, inv_Lns0, deltar_ns0,
                            func_tanh, ns0_rmin)
    return density_normalization(geom, ns0)


def initial_prof_Ts0_2(geom, rpeak, invLTs0, deltar_Ts0, func_tanh):
    Ts0_rmin = 2.0  # keV
    Ts0 = init_prof_choice2(geom, rpeak, invLTs0, deltar_Ts0,
                            func_tanh, Ts0_rmin)
    return temperature_normalization(geom, rpeak, Ts0)


# ***************************************************************************
#  CHOICE 3: flat logarithmic gradients outside the buffer regions
#   1/T dT/dr = -(1/LT)*func_tanh_3
# ***************************************************************************
def initial_prof_ns0_3(geom, inv_Lns0, func_tanh):
    Nr = geom.Nr
    func_tanh = np.asarray(func_tanh, dtype=np.float64)
    tmp = -0.5 * geom.dr * inv_Lns0 * func_tanh[1:Nr + 1]
    factors = (1.0 + tmp) / (1.0 - tmp)
    ns0 = np.cumprod(np.concatenate(([10.0e19], factors)))
    return density_normalization(geom, ns0)


def initial_prof_Ts0_3(geom, rpeak, invLTs0, func_tanh, R0, flux_driven):
    """
    Minimum R/LT in the buffer regions: 0 if flux-driven, 1 otherwise.

    Note: in the Fortran source ``rflux_driven`` is left uninitialised when
    ``flux_driven`` is false; here it is set to 0 (the documented intent).
    When flux-driven, invLTs0_min = 0 and Fortran relies on IEEE arithmetic
    (x/0 = inf, x/inf = 0) to get shift = 0; that limit is taken explicitly.
    """
    Nr = geom.Nr
    func_tanh = np.asarray(func_tanh, dtype=np.float64)

    rflux_driven = 1.0 if flux_driven else 0.0
    invLTs0_min = (1.0 - rflux_driven) * 1.0 / R0

    if invLTs0_min == 0.0:
        shift = 0.0
    else:
        shift = invLTs0 / (invLTs0 / invLTs0_min - 1.0)

    invLTs0_r = ((invLTs0 * func_tanh[1:Nr + 1] + shift)
                 / (invLTs0 + shift) * invLTs0)
    tmp = -0.5 * geom.dr * invLTs0_r
    factors = (1.0 + tmp) / (1.0 - tmp)
    Ts0 = np.cumprod(np.concatenate(([2.0], factors)))  # Ts0(0) = 2 keV
    return temperature_normalization(geom, rpeak, Ts0)


# ===========================================================================
# Hyperbolic tangent used for profile definition
# ===========================================================================
def initial_prof_func_tanh(geom, Sprofile_choice, deltar_Ts0, minor_radius,
                           coef_diffr, buffer_location):
    if Sprofile_choice == 1:
        return init_prof_func_tanh_1(geom)
    if Sprofile_choice == 2:
        # Required for invariance test comparisons
        return init_prof_func_tanh_2(geom)
    if Sprofile_choice == 3:
        return init_prof_func_tanh_3(geom, deltar_Ts0, minor_radius,
                                     coef_diffr, buffer_location)
    if Sprofile_choice == 4:
        # Same as case 2 but without normalization by the radial mesh step
        return init_prof_func_tanh_4(geom)
    if Sprofile_choice == 5:
        # For comparison with ORB5 and GENE: no hyperbolic tangent
        return np.ones(geom.Nr + 1)
    raise ValueError(f"profile_choice = {Sprofile_choice} "
                     "is not a proper choice")


# ===========================================================================
# Ion density profile of species s
# ===========================================================================
def initial_prof_ns0(geom, ispecies, Sread_ns0, Sprofile_choice, rpeak,
                     inv_Lns0, deltar_ns0, func_tanh):
    if Sread_ns0:
        from read_profile import read_ascii_profile_r
        return read_ascii_profile_r(f"ns0_sp{ispecies}.dat", geom.rg)

    if Sprofile_choice == 1:
        return initial_prof_ns0_1(geom, rpeak, inv_Lns0, deltar_ns0)
    if Sprofile_choice in (2, 4):
        # Case 4: same as case 2 but with the smoother tanh shape
        return initial_prof_ns0_2(geom, rpeak, inv_Lns0, deltar_ns0,
                                  func_tanh)
    if Sprofile_choice == 3:
        return initial_prof_ns0_3(geom, inv_Lns0, func_tanh)
    if Sprofile_choice == 5:
        # Density profile for comparison with CYCLONE base case
        from init_prof_cyclone import initial_prof_ns0_5
        return initial_prof_ns0_5(geom, rpeak, inv_Lns0, deltar_ns0)
    raise ValueError(f"profile_choice = {Sprofile_choice} "
                     "is not a proper choice")


# ===========================================================================
# Ion temperature profile of species s
# ===========================================================================
def initial_prof_Ts0(geom, ispecies, Sread_Ts0, Sprofile_choice, rpeak,
                     invLTs0, deltar_Ts0, func_tanh, R0, flux_driven):
    if Sread_Ts0:
        from read_profile import read_ascii_profile_r
        return read_ascii_profile_r(f"Ts0_sp{ispecies}.dat", geom.rg)

    if Sprofile_choice == 1:
        return initial_prof_Ts0_1(geom, rpeak, invLTs0, deltar_Ts0)
    if Sprofile_choice in (2, 4):
        return initial_prof_Ts0_2(geom, rpeak, invLTs0, deltar_Ts0,
                                  func_tanh)
    if Sprofile_choice == 3:
        return initial_prof_Ts0_3(geom, rpeak, invLTs0, func_tanh,
                                  R0, flux_driven)
    if Sprofile_choice == 5:
        # Temperature profile for comparison with CYCLONE base case
        from init_prof_cyclone import initial_prof_Ts0_5
        return initial_prof_Ts0_5(geom, rpeak, invLTs0, deltar_Ts0)
    raise ValueError(f"profile_choice = {Sprofile_choice} "
                     "is not a proper choice")


def initial_prof_Ts0all(geom, ispecies, electron_species, tau0,
                        Sread_Ts0, Sprofile_choice, rpeak, invLTs0,
                        deltar_Ts0, func_tanh, R0, flux_driven):
    """Ts0 of species s, divided by tau0 for electrons."""
    Ts0 = initial_prof_Ts0(geom, ispecies, Sread_Ts0, Sprofile_choice,
                           rpeak, invLTs0, deltar_Ts0, func_tanh,
                           R0, flux_driven)
    if ispecies == electron_species:
        Ts0 = Ts0 / tau0
    return Ts0


# ===========================================================================
# Initialization of the density and temperature profiles of all species
# ===========================================================================
def initial_prof_all(geom, params):
    """
    Returns
    -------
    ns0, Ts0 : ndarray, shape (Nspecies, Nr+1)
        Density and temperature profiles. Rows of the electron species
        (if any) are left at zero, as in the Fortran code.
    """
    Nspecies = params["Nspecies"]
    electron_species = params["electron_species"]
    R0 = params["R0"]
    minor_radius = params["minor_radius"]
    read_ns0 = params.get("read_ns0", [False] * Nspecies)
    read_Ts0 = params.get("read_Ts0", [False] * Nspecies)

    ns0 = np.zeros((Nspecies, geom.Nr + 1))
    Ts0 = np.zeros((Nspecies, geom.Nr + 1))

    rp = params["rpeak"] * minor_radius
    for ispec in range(Nspecies):
        if ispec == electron_species:
            continue

        choice = params["profile_choice"][ispec]
        deltar_Ts0_spec = params["deltar_Ts0"][ispec] * minor_radius
        inv_LTs0_spec = params["kappa_Ts0"][ispec] / R0
        deltar_ns0_spec = params["deltar_ns0"][ispec] * minor_radius
        inv_Lns0_spec = params["kappa_ns0"][ispec] / R0

        # --> hyperbolic tangent used for profile definition
        func_tanh_spec = initial_prof_func_tanh(
            geom, choice, deltar_Ts0_spec, minor_radius,
            params["coef_diffr"][ispec], params["buffer_location"])

        # --> ns0(r) = cs * ns0(r), cs = concentration of species s
        ns0[ispec, :] = params["species_frac"][ispec] * initial_prof_ns0(
            geom, ispec, read_ns0[ispec], choice, rp,
            inv_Lns0_spec, deltar_ns0_spec, func_tanh_spec)

        # --> ion temperature profile
        Ts0[ispec, :] = initial_prof_Ts0all(
            geom, ispec, electron_species, params["tau0"],
            read_Ts0[ispec], choice, rp, inv_LTs0_spec, deltar_Ts0_spec,
            func_tanh_spec, R0, params["flux_driven"])

    return ns0, Ts0


# ---------------------------------------------------------------------------
# Quick example
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from types import SimpleNamespace

    minor_radius = 100.0
    Nr = 255
    rmin, rmax = 0.1 * minor_radius, 0.9 * minor_radius
    dr = (rmax - rmin) / Nr
    geom = SimpleNamespace(Nr=Nr, dr=dr, Lr=rmax - rmin,
                           rg=rmin + dr * np.arange(Nr + 1))

    for choice in (1, 2, 3, 4):
        params = {
            "Nspecies": 1, "electron_species": -1,
            "R0": 500.0, "minor_radius": minor_radius, "rpeak": 0.5,
            "tau0": 1.0, "flux_driven": False, "buffer_location": 0.1,
            "profile_choice": [choice],
            "kappa_ns0": [2.23], "deltar_ns0": [0.2],
            "kappa_Ts0": [6.96], "deltar_Ts0": [0.1],
            "species_frac": [1.0], "coef_diffr": [0.0],
        }
        ns0, Ts0 = initial_prof_all(geom, params)
        print(f"choice {choice}: ns0[0]={ns0[0, 0]:.4f} "
              f"Ts0[0]={Ts0[0, 0]:.4f} Ts0[-1]={Ts0[0, -1]:.4f}")

def radial_profiles_choice1(tor1, kappa_ns0, deltar_ns0, kappa_Ts0,
                            deltar_Ts0, rhostar, aspect_ratio,
                            rpeak=0.5, nr_fine=1024):
    """
    Density and temperature radial profiles of one species on the tor1 grid.
 
    The normalisations assume a uniform grid. If tor1 is not uniform, the
    profiles are computed on a uniform grid of nr_fine intervals spanning
    [tor1[0], tor1[-1]] and linearly interpolated onto tor1.
    """
    tor1 = np.asarray(tor1, dtype=np.float64)
    minor_radius = 1.0 / rhostar
    R0 = aspect_ratio * minor_radius
    r = tor1 * minor_radius
 
    diffs = np.diff(r)
    is_uniform = np.allclose(diffs, diffs[0], rtol=1e-8, atol=0.0)
    if is_uniform:
        geom = _uniform_geom(r)
    else:
        geom = _uniform_geom(np.linspace(r[0], r[-1], nr_fine + 1))
 
    rp = rpeak * minor_radius
    ns0 = initial_prof_ns0_1(geom, rp, kappa_ns0 / R0,
                             deltar_ns0 * minor_radius)
    Ts0 = initial_prof_Ts0_1(geom, rp, kappa_Ts0 / R0,
                             deltar_Ts0 * minor_radius)
 
    if not is_uniform:
        ns0 = np.interp(r, geom.rg, ns0)
        Ts0 = np.interp(r, geom.rg, Ts0)
 
    return ns0, Ts0