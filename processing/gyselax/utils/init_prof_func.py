"""
Functions used for the initialization of the different radial profiles.

Python port of the Fortran module ``init_prof_func_mod`` (GYSELA,
V. Grandgirard, 2016-03-18).

@author H. Betar
"""

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# Minimal geometry container (replaces geometry_types / geometry_t)
# ---------------------------------------------------------------------------
@dataclass
class Geometry:
    """Radial / poloidal mesh description (subset of ``geometry_t``)."""
    Nr: int
    Ntheta: int
    dr: float
    Lr: float
    rg: np.ndarray  # radial grid, shape (Nr+1,)

    @classmethod
    def uniform(cls, rmin, rmax, Nr, Ntheta):
        """Build a uniform radial grid rg = rmin + ir*dr, ir = 0..Nr."""
        Lr = rmax - rmin
        dr = Lr / Nr
        rg = rmin + dr * np.arange(Nr + 1, dtype=np.float64)
        return cls(Nr=Nr, Ntheta=Ntheta, dr=dr, Lr=Lr, rg=rg)


# ---------------------------------------------------------------------------
# Small helpers (replacements for utils_mod routines)
# ---------------------------------------------------------------------------
def sech(x):
    """Hyperbolic secant, 1/cosh(x)."""
    return 1.0 / np.cosh(x)


def utl_non_zero(x, eps=np.finfo(np.float64).tiny):
    """Equivalent of UTL_non_zero: True if |x| is not (numerically) zero."""
    return abs(x) > eps


def _integrate_log_gradient(prof_rmin, tmp):
    """
    Solve  2/(g(r)+g(r-1)) * (g(r)-g(r-1))/dr = RHS  i.e.
        g(ir) = (1+tmp(ir))/(1-tmp(ir)) * g(ir-1),  g(0) = prof_rmin
    ``tmp`` has shape (Nr,) and holds tmp(ir) for ir = 1..Nr.
    """
    factors = (1.0 + tmp) / (1.0 - tmp)
    return np.cumprod(np.concatenate(([prof_rmin], factors)))


# ===========================================================================
# Density normalization
# ===========================================================================
def density_normalization(geom, ns0):
    """
    Normalise the density so that int(ns0(r) r dr) / int(r dr) = 1
    (trapezoidal rule on the radial grid). Returns the normalised array.
    """
    Nr = geom.Nr
    rg = geom.rg[:Nr + 1]
    ns0 = np.asarray(ns0, dtype=np.float64)[:Nr + 1]

    # -> computation of int(ns0(r) r dr)
    norm = np.sum(ns0[1:Nr] * rg[1:Nr])
    norm += 0.5 * (ns0[0] * rg[0] + ns0[Nr] * rg[Nr])
    # -> division by int(r dr)
    norm = norm * 2.0 * geom.dr / (rg[Nr] ** 2 - rg[0] ** 2)

    return ns0 / norm


# ===========================================================================
# Temperature normalization
# ===========================================================================
def temperature_normalization(geom, rpeak, Ts0):
    """
    Normalise the temperature to 1 at r = rpeak (linear interpolation
    between the two surrounding grid points). Returns the normalised array.
    """
    Nr = geom.Nr
    dr = geom.dr
    Ts0 = np.asarray(Ts0, dtype=np.float64)[:Nr + 1]

    ir = int((rpeak - geom.rg[0]) / dr)          # Fortran int() truncation
    w1 = (rpeak - geom.rg[ir]) / dr
    w0 = 1.0 - w1
    Ts0_norm = w0 * Ts0[ir] + w1 * Ts0[ir + 1]

    return Ts0 / Ts0_norm


# ***************************************************************************
#  CHOICE OF INITIAL PROFILES AS FUNCTION OF HYPERBOLIC COSINUS:
#   -> EX: 1/T(r) dT(r)/dr = -(1/LT)*func(cosh^-2)
# ***************************************************************************
def init_prof_func_tanh_1(geom):
    """
    func(tanh) = [tanh(0.5*(rg-rmin-rbuff)) - tanh(0.5*(rg-rmax+rbuff))]
                 / max(func)
    with rbuff = 0.25*Nr*dr.
    """
    Nr = geom.Nr
    r = geom.rg[:Nr + 1]
    rbuff = 0.25 * Nr * geom.dr
    rmin = geom.rg[0]
    rmax = geom.rg[Nr]

    func_tanh = (np.tanh(0.5 * (r - rmin - rbuff))
                 - np.tanh(0.5 * (r - rmax + rbuff)))
    max_func = max(func_tanh.max(), 0.0)   # Fortran starts max_func at 0
    return func_tanh / max_func


def init_prof_choice1(geom, rpeak, invL, deltar, prof_rmin):
    """
    Profile shape of the form
        1/g(r) dg(r)/dr = -(1/Lg) * cosh^-2((r-rpeak)/deltar)
    with (1/Lg) = kappa_g/R, integrated from g(rmin) = prof_rmin.
    """
    Nr = geom.Nr
    rth = geom.rg[0:Nr] + 0.5 * geom.dr          # mid-points, ir = 1..Nr
    tmp = -0.5 * geom.dr * invL * sech((rth - rpeak) / deltar) ** 2
    return _integrate_log_gradient(prof_rmin, tmp)


# ***************************************************************************
#  CHOICE OF INITIAL PROFILES AS FUNCTION OF HYPERBOLIC COSINUS
#   FOR BENCHMARK WITH ORB5
#   -> EX: 1/T(r) dT(r)/dr = -(1/LT)*
#          (-1+cosh^-2((r-rmin)/deltar)+cosh^-2((r-rmax)/deltar))
# ***************************************************************************
def init_prof_func_tanh_2(geom):
    """
    func(tanh) = [tanh(0.5*(rg-rmin-rbuff1)/dr)
                  - tanh(0.5*(rg-rmax+rbuff2)/dr)] / max(func)

    Remark: the tanh argument is divided by the radial mesh step, to be
    consistent for invariance test comparisons.
    """
    Nr = geom.Nr
    r = geom.rg[:Nr + 1]
    rbuff1 = 0.2 * geom.Lr
    rbuff2 = 0.2 * geom.Lr
    rmin = geom.rg[0]
    rmax = geom.rg[Nr]

    func_tanh = (np.tanh(0.5 * (r - rmin - rbuff1) / geom.dr)
                 - np.tanh(0.5 * (r - rmax + rbuff2) / geom.dr))
    max_func = max(func_tanh.max(), 0.0)
    return func_tanh / max_func


def init_prof_choice2(geom, rpeak, invL_prof, deltar_prof, func_tanh,
                      prof_rmin):
    """
    Radial shape defined by
        1/g(r) dg(r)/dr = -(1/Lg) * func_sech(r) * func_tanh(r)
    with
        func_sech(r) = -1 + cosh^-2((r-rmin)/deltar) + cosh^-2((r-rmax)/deltar)
    (rpeak is unused, kept for interface compatibility with Fortran.)
    """
    Nr = geom.Nr
    dr = geom.dr
    rmin = geom.rg[0]
    rmax = geom.rg[Nr]
    func_tanh = np.asarray(func_tanh, dtype=np.float64)

    rth = geom.rg[0:Nr] + 0.5 * dr               # mid-points, ir = 1..Nr
    func_sech = (-1.0
                 + sech((rth - rmin) / deltar_prof) ** 2
                 + sech((rth - rmax) / deltar_prof) ** 2)
    tmp = 0.5 * dr * invL_prof * func_sech * func_tanh[1:Nr + 1]
    return _integrate_log_gradient(prof_rmin, tmp)


# ***************************************************************************
#  CHOICE OF INITIAL PROFILES WITH FLAT LOGARITHMIC GRADIENTS
#   OUTSIDE THE BUFFER REGIONS
#   -> EX: 1/T(r) dT(r)/dr = -(1/LT)*func_tanh_3
# ***************************************************************************
def init_prof_func_tanh_3(geom, deltar_Ts0, minor_radius, coef_diffr,
                          buffer_location):
    """
    func(tanh) = 0.5*[tanh((rg-rmin-rbuff)/lambda)
                      - tanh((rg-rmax+rbuff)/lambda)]
                 * (1 + 0.7*(0.5 - rg/minor_radius))
    normalised to 1 at the middle of the radial domain.
    """
    Nr = geom.Nr
    Lr = geom.Lr
    r = geom.rg[:Nr + 1]

    if utl_non_zero(coef_diffr):
        rbuff = 1.5 * buffer_location * Lr
    else:
        rbuff = 0.15 * Lr
    rmin = geom.rg[0]
    rmax = geom.rg[Nr]
    lam = deltar_Ts0 * Lr

    func_tanh = 0.5 * (np.tanh((r - rmin - rbuff) / lam)
                       - np.tanh((r - rmax + rbuff) / lam))
    func_tanh = func_tanh * (1.0 + 0.7 * (0.5 - r / minor_radius))

    mid = func_tanh[(Nr - 1) // 2] + func_tanh[(Nr + 1) // 2]
    return 2.0 * func_tanh / mid


def init_prof_func_tanh_4(geom):
    """
    Same as ``init_prof_func_tanh_2`` except that the tanh argument is NOT
    divided by the radial mesh step. Smoother, so preferred for simulations,
    but cannot be used for invariance test comparisons.
    """
    Nr = geom.Nr
    r = geom.rg[:Nr + 1]
    rbuff1 = 0.2 * geom.Lr
    rbuff2 = 0.2 * geom.Lr
    rmin = geom.rg[0]
    rmax = geom.rg[Nr]

    func_tanh = (np.tanh(0.5 * (r - rmin - rbuff1))
                 - np.tanh(0.5 * (r - rmax + rbuff2)))
    max_func = max(func_tanh.max(), 0.0)
    return func_tanh / max_func
