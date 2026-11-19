"""Flux-surface-averaged guiding-centre quantities from 3D fields.

One function per quantity of gc_fluid_moments (LaTeX project gc_moments_tex),
numbered as in the document. Every quantity is

    Q(rho) = < Q3D(rho, theta, phi) >_FS
           = sum_{theta,phi} Q3D Js dtheta dphi / Js_int ,

where Q3D is built from 3D velocity moments of f and 3D fields.

Contents (in file order)
------------------------
A. Core averaging          fs_average, phi_average
B. GYSELA output files     drop_periodic_endpoints, moments_from_gysela,
                           ppar_from_moments
C. Geometry and drifts     poloidal: b_etheta_from_B, j_etheta_from_J, bstar_kappa,
                                     vE_etheta_from_phi, vB_etheta_from_B
                           radial:   vE_rho_from_phi, vB_rho_from_B
                           weight:   drift_weight
D. Section 1  Density and poloidal momentum
     1 fsavg_density   2 fsavg_nvpol_vE   3 fsavg_nvpol_vEn0
     4 fsavg_nvpol_vD  5 fsavg_nvpol_vpar
E. Section 2  Pressure and stress
     6 fsavg_pressure_perp   7 fsavg_pressure_par   8 fsavg_stress_par
     particle post-processing: pressure_coeff, fsavg_stress_part (stress_FSavg),
                               fsavg_temperature_ir (Tir)
F. Section 4  Radial particle fluxes
     11 fsavg_Gamma_vE_r   12 fsavg_Gamma_vEn0_r   13 fsavg_Gamma_vD_r
  F.2 radial velocities:    fsavg_vE_r, fsavg_vD_r (+ vD_rho_fluid),
                            effective_velocity = <Gamma>/<n>

The functions work on plain numpy arrays and know nothing about files. With
Gysela-X++ results, use them through geometry_X.GeometryX (same attribute names
as the Fortran MagneticConfig) and fields_X.pointwise (named xarray dims); the
diagnostics are fsavg_profiles.py, radial_velocities.py, temperature_ir.py and
collisions.py.

Typical use
-----------
    import fsavg_quantities as fq
    grid  = geom.fs_grid(Nphi)                        # Js, Js_int, dtheta, dphi
    n_FS  = fq.fsavg_density(n=n3d, **grid)
    vE    = fq.vE_rho_from_phi(geom.Js, geom.B, geom.b_theta, geom.b_phi, dPhi_dtheta, dPhi_dphi)
    Gamma = fq.fsavg_Gamma_vE_r(n=n3d, vE_rho=vE, **grid)

with n3d, dPhi_* of shape (Nrho, Ntheta, Nphi) (Nphi = 1 for a 2D run).

Shapes and grids
----------------
Coordinates (rho, theta, phi). Fields, fluxes AND geometry (Js, B, g22, b_i,
...) are 3D in general: (Nrho, Ntheta, Nphi). Axisymmetric geometry may be
given as (Nrho, Ntheta); it is broadcast along phi without a copy.
Js_int is (Nrho,): int Js dtheta dphi on each flux surface. dtheta, dphi
default to uniform periodic grids over 2*pi without repeated endpoint
(2*pi/Ntheta, 2*pi/Nphi); pass them explicitly otherwise (e.g. one field
period of a stellarator).

Which velocity moments to pass
------------------------------
GYSELA: d3v = 2 pi B*_par dvpar dmu,  B*_par = B + (sqrt(As)/Zs) vpar mu0 J.b / B.

  * terms without a drift (items 1, 6, 7, 8): standard moments
        M = int f (...) 2 pi B*_par dvpar dmu
  * drift and parallel-streaming terms (items 2-5, 11-13): every drift
    carries 1/B*_par, which cancels the B*_par of the Jacobian. Passing
        B * Mtilde,   Mtilde = int f (...) 2 pi dvpar dmu   (no B*)
    makes these functions EXACT. Standard moments M instead give the
    approximation B*_par -> B, accurate to O(rho*).

GYSELA's saved 3D moments (Fortran n_GC, V_GC, Ppar_GC, Pperp_GC) are standard
moments: convert them with moments_from_gysela. For Gysela-X++ (density, Upar,
temperature) see fields_X.isotropic_moments.
"""
import numpy as np


# =============================================================================
# A. Core averaging
# =============================================================================

def _as3d(a):
    """(Nrho, Ntheta) -> (Nrho, Ntheta, 1) view; 3D arrays and scalars unchanged."""
    a = np.asarray(a, dtype=float)
    return a[:, :, np.newaxis] if a.ndim == 2 else a



def _fsavg(Js, Js_int, A, dtheta=None, dphi=None):
    """<A>_FS(rho) = sum_{theta,phi} A Js dtheta dphi / int Js dtheta dphi.

    A  : (Nrho, Ntheta, Nphi)
    Js : (Nrho, Ntheta, Nphi) or (Nrho, Ntheta)
    """
    A, Js, Js_int = np.asarray(A, dtype=float), _as3d(Js), np.asarray(Js_int, dtype=float)
    Nrho, Ntheta, Nphi = A.shape
    if Js.shape[:2] != (Nrho, Ntheta) or Js.shape[2] not in (1, Nphi) or Js_int.shape != (Nrho,):
        raise ValueError(f"shapes: field {A.shape}, Js {Js.shape}, Js_int {Js_int.shape}; "
                         f"expected Js {(Nrho, Ntheta, Nphi)} or {(Nrho, Ntheta)}, "
                         f"Js_int {(Nrho,)}")
    if dtheta is None:
        dtheta = 2 * np.pi / Ntheta
    if dphi is None:
        dphi = 2 * np.pi / Nphi
    integral = (A * Js).sum(axis=(1, 2)) * dtheta * dphi
    return integral / Js_int



def phi_average(A):
    """Toroidal (n=0) average  <A>_phi(rho,theta) = (1/L_phi) sum_k A dphi.

    Uniform phi grid, so this is the mean over phi. The phi axis is kept
    with length 1, (Nrho, Ntheta, 1), so the result broadcasts against 3D.
    """
    return np.asarray(A, dtype=float).mean(axis=2, keepdims=True)


# =============================================================================
# B. Inputs from GYSELA output files (moments3d_GC_class)
# =============================================================================

def drop_periodic_endpoints(a):
    """Remove the repeated periodic point of GYSELA arrays.

    GYSELA saves (Nr+1, Ntheta+1[, Nphi+1]) arrays with a(:,Ntheta,:) = a(:,0,:)
    and a(:,:,Nphi) = a(:,:,0). The functions here expect each periodic
    point once, so drop the last theta (and phi) index:
        (Nr+1, Ntheta+1)         -> (Nr+1, Ntheta)
        (Nr+1, Ntheta+1, Nphi+1) -> (Nr+1, Ntheta, Nphi)
    """
    a = np.asarray(a)
    return a[:, :-1] if a.ndim == 2 else a[:, :-1, :-1]



def moments_from_gysela(n_GC, V_GC, Ppar_GC, Pperp_GC):
    """3D moments used here, from GYSELA's saved n_GC, V_GC, Ppar_GC, Pperp_GC.

    GYSELA (d3v = 2 pi B*_par dvpar dmu):
        n_GC    = int f d3v                 V_GC     = int f vpar d3v / n_GC
        Ppar_GC = int f (vpar - V_GC)^2 d3v Pperp_GC = int f mu B d3v
    so
        Gpar  = n_GC V_GC                 (int f vpar d3v)
        Pipar = Ppar_GC + n_GC V_GC^2     (int f vpar^2 d3v)

    Returns dict(n, Gpar, Pipar, Pperp, Ppar). Arrays are passed through
    unchanged otherwise (apply drop_periodic_endpoints before or after).
    """
    n, V = np.asarray(n_GC), np.asarray(V_GC)
    Gpar = n * V
    return dict(n=n, Gpar=Gpar, Pipar=np.asarray(Ppar_GC) + Gpar * V,
                Pperp=np.asarray(Pperp_GC), Ppar=np.asarray(Ppar_GC))



def ppar_from_moments(n, Gpar, Pipar):
    """Local parallel pressure  P_par = Pipar - Gpar^2 / n  (3D, no factor 1/2)."""
    return np.asarray(Pipar) - np.asarray(Gpar) ** 2 / np.asarray(n)


# =============================================================================
# C. Geometry and drift-velocity helpers
#   Inputs: covariant b_i = B_i/B, contravariant B^i, Js, g22, and the field
#   derivatives. All accept (Nrho, Ntheta) or (Nrho, Ntheta, Nphi) geometry.
# =============================================================================


# -----------------------------------------------------------------------------
# C.1 Poloidal projections  (X_theta = sqrt(g22) X^theta)
# -----------------------------------------------------------------------------

def b_etheta_from_B(g22, B_theta_contra, B):
    """Poloidal projection of the unit vector b:

        b_theta = sqrt(g22) * B^theta / B

    g22, B_theta_contra (contravariant B^theta), B :
        (Nrho, Ntheta) if axisymmetric, or (Nrho, Ntheta, Nphi)
    Returns the same shape as the inputs.
    """
    return np.sqrt(g22) * B_theta_contra / B



def j_etheta_from_J(g22, mu0J_theta_contra, B, As=1.0, Zs=1.0):
    """Current part of b*, poloidal projection, per unit vpar:

        j_theta = sqrt(g22) * (sqrt(As)/Zs) * mu0 J^theta / B^2

    mu0J_theta_contra : contravariant mu0 J^theta, same shape as g22 and B.
    """
    return np.sqrt(g22) * (np.sqrt(As) / Zs) * mu0J_theta_contra / B**2


def bstar_kappa(mu0J_par, B, As=1.0, Zs=1.0):
    """Small parameter of B*_par = B (1 + kappa vpar):

        kappa = (sqrt(As)/Zs) mu0 J.b / B^2

    mu0J_par : mu0 J.b (MagneticConfig.mu0J_par), same shape as B.
    Used to remove the B* contained in GYSELA's saved moments, see fsavg_nvpol_vpar.
    """
    return (np.sqrt(As) / Zs) * mu0J_par / B**2



def vE_etheta_from_phi(Js, B, g22, b_phi, dPhi_drho, dPhi_dphi, b_rho=0.0):
    """Poloidal ExB velocity from the potential:

        V_E,theta = sqrt(g22) * (b_phi dPhi/drho - b_rho dPhi/dphi) / (Js B)

    Js, B, g22    : (Nrho, Ntheta, Nphi) or (Nrho, Ntheta)
    b_phi, b_rho  : covariant components of b = B/|B|, i.e. B_phi/B and
                    B_rho/B, same shapes; b_rho = 0 (scalar) for most equilibria
    dPhi_drho, dPhi_dphi : (Nrho, Ntheta, Nphi) derivatives of the potential
    Returns (Nrho, Ntheta, Nphi).
    """
    # geometry factor sqrt(g22) / (Js B), on the geometry's own grid:
    # (Nrho, Ntheta, 1) if axisymmetric, (Nrho, Ntheta, Nphi) otherwise
    geom_factor = np.sqrt(_as3d(g22)) / (_as3d(Js) * _as3d(B))

    # V_E,theta = coef_drho * dPhi/drho  -  coef_dphi * dPhi/dphi
    coef_drho = geom_factor * _as3d(b_phi)
    vE_etheta = coef_drho * dPhi_drho
    if np.any(b_rho != 0):                   # usually b_rho = 0: skip this term
        coef_dphi = geom_factor * _as3d(b_rho)
        vE_etheta -= coef_dphi * dPhi_dphi

    return vE_etheta



def vB_etheta_from_B(Js, B, g22, b_phi, dB_drho, dB_dphi=0.0, b_rho=0.0, Zs=1.0):
    """Poloidal component of the magnetic-drift field V_B = b x grad(B) / (Zs B^2):

        V_B,theta = sqrt(g22) * (b_phi dB/drho - b_rho dB/dphi) / (Zs B^2 Js)

    Same as GYSELA's [B,theta] = Bphi dB/dr / (Js B), divided by Zs B B*
    with B* -> B. For the TF-ripple drift pass dB_drho = ddBpar_drho.

    Js, B, g22, b_phi, b_rho, dB_drho, dB_dphi :
        (Nrho, Ntheta) if axisymmetric (dB_dphi = 0), or (Nrho, Ntheta, Nphi)
    b_phi, b_rho : covariant B_phi/B and B_rho/B
    Zs : species charge (normalised)
    Returns (Nrho, Ntheta, 1) for axisymmetric geometry, else (Nrho, Ntheta, Nphi).
    """
    # geometry factor sqrt(g22) / (Zs B^2 Js), on the geometry's own grid
    geom_factor = np.sqrt(_as3d(g22)) / (Zs * _as3d(B) ** 2 * _as3d(Js))

    # V_B,theta = coef_drho * dB/drho  -  coef_dphi * dB/dphi
    vB_etheta = geom_factor * _as3d(b_phi) * _as3d(dB_drho)
    if np.any(b_rho != 0) and np.any(dB_dphi != 0):   # zero when axisymmetric
        vB_etheta = vB_etheta - geom_factor * _as3d(b_rho) * _as3d(dB_dphi)

    return vB_etheta


# -----------------------------------------------------------------------------
# C.2 Radial components  (X^rho)
# -----------------------------------------------------------------------------

def vE_rho_from_phi(Js, B, b_theta, b_phi, dPhi_dtheta, dPhi_dphi):
    """Radial ExB velocity from the potential (code: [Phi, rho] / B* with B* -> B):

        V_E^rho = (b_theta dPhi/dphi - b_phi dPhi/dtheta) / (Js B)

    Js, B           : (Nrho, Ntheta) or (Nrho, Ntheta, Nphi)
    b_theta, b_phi  : covariant B_theta/B and B_phi/B, same shapes
    dPhi_dtheta, dPhi_dphi : (Nrho, Ntheta, Nphi)
    Returns (Nrho, Ntheta, Nphi).
    """
    geom_factor = 1.0 / (_as3d(Js) * _as3d(B))
    coef_dphi = geom_factor * _as3d(b_theta)
    coef_dtheta = geom_factor * _as3d(b_phi)
    return coef_dphi * dPhi_dphi - coef_dtheta * dPhi_dtheta



def vB_rho_from_B(Js, B, b_theta, b_phi, dB_dtheta, dB_dphi=0.0, Zs=1.0):
    """Radial component of the magnetic-drift field V_B = b x grad(B) / (Zs B^2):

        V_B^rho = (b_theta dB/dphi - b_phi dB/dtheta) / (Zs B^2 Js)

    Axisymmetric (dB_dphi = 0): the code's [B,r] = -Bphi dB/dtheta / (Js B),
    divided by Zs B B* with B* -> B. For the TF-ripple drift pass
    dB_dtheta = ddBpar_dtheta, dB_dphi = ddBpar_dphi.

    Returns (Nrho, Ntheta, 1) for axisymmetric inputs, else (Nrho, Ntheta, Nphi).
    """
    geom_factor = 1.0 / (Zs * _as3d(B) ** 2 * _as3d(Js))
    vB_rho = -geom_factor * _as3d(b_phi) * _as3d(dB_dtheta)
    if np.any(dB_dphi != 0):                      # zero when axisymmetric
        vB_rho = vB_rho + geom_factor * _as3d(b_theta) * _as3d(dB_dphi)
    return vB_rho


# -----------------------------------------------------------------------------
# C.3 Magnetic-drift weight  (shared by items 4 and 13)
# -----------------------------------------------------------------------------

def drift_weight(Pperp, Pipar, Apar=None, AparH=None, Gpar=None, n=None, As=1.0, Zs=1.0):
    """Velocity integral of the magnetic-drift weight (vpar^2 + mu B):

        D = Pipar_EM + Pperp ,   so that   int f v_D d3v = K_B D V_B

    Electrostatic: Pipar_EM = Pipar. Electromagnetic (advec_Ampere), where the
    code uses (vpar - c AparH)(vpar + c Apar), c = Zs/sqrt(As):

        Pipar_EM = Pipar + c (Apar - AparH) Gpar - c^2 Apar AparH n

    Pass Apar (and AparH, Gpar, n) for the EM form; AparH defaults to 0.
    """
    Pipar, Pperp = np.asarray(Pipar), np.asarray(Pperp)
    if Apar is None:
        return Pipar + Pperp
    if Gpar is None or n is None:
        raise ValueError("the electromagnetic drift weight needs Gpar and n with Apar")
    c = Zs / np.sqrt(As)
    AparH = 0.0 if AparH is None else AparH
    return Pipar + c * (Apar - AparH) * Gpar - c**2 * Apar * AparH * n + Pperp


# =============================================================================
# D. Section 1: density and poloidal momentum  (items 1-5)
# =============================================================================

def fsavg_density(Js, Js_int, n, dtheta=None, dphi=None):
    """Flux-surface-averaged density.

        n(rho) = < n(rho,theta,phi) >_FS

    n : (Nrho, Ntheta, Nphi) 3D density.  Returns (Nrho,).
    """
    return _fsavg(Js, Js_int, n, dtheta, dphi)



def fsavg_nvpol_vE(Js, Js_int, n, vE_etheta, dtheta=None, dphi=None):
    """Poloidal particle flow carried by the ExB drift.

        nV_E^theta(rho) = < n(rho,theta,phi) * V_E,theta(rho,theta,phi) >_FS

    n         : (Nrho, Ntheta, Nphi) 3D density
    vE_etheta : (Nrho, Ntheta, Nphi) poloidal ExB velocity V_E,theta
                = sqrt(g22) * V_E^theta  (see vE_etheta_from_phi)
    Returns (Nrho,).
    """
    return _fsavg(Js, Js_int, np.asarray(n) * np.asarray(vE_etheta), dtheta, dphi)



def fsavg_nvpol_vEn0(Js, Js_int, n, vE_etheta, dtheta=None, dphi=None):
    """Poloidal particle flow carried by the axisymmetric (n=0) ExB drift.

        nV_E,n=0^theta(rho) = < n(rho,theta,phi) * <V_E,theta>_phi(rho,theta) >_FS

    n         : (Nrho, Ntheta, Nphi) 3D density
    vE_etheta : (Nrho, Ntheta, Nphi) poloidal ExB velocity V_E,theta
                (see vE_etheta_from_phi); its toroidal average is taken here
    Returns (Nrho,).
    """
    vE_etheta_n0 = phi_average(vE_etheta)            # (Nrho, Ntheta, 1)
    return _fsavg(Js, Js_int, np.asarray(n) * vE_etheta_n0, dtheta, dphi)



def fsavg_nvpol_vD(Js, Js_int, Pperp, Pipar, vB_etheta,
                   K_B=1.0, vBrip_etheta=None,
                   Apar=None, AparH=None, Gpar=None, n=None, As=1.0, Zs=1.0,
                   dtheta=None, dphi=None):
    """Poloidal particle flow carried by the magnetic (curvature + grad-B) drift.

    GYSELA:  B* v_D = K_B (vpar^2 + mu B)/(Zs B) (b x grad B)       (+ ripple)
    (vpar is normalised so that the energy is vpar^2/2 + mu B: no mass factor)

    Integrated over velocity, with V_B = b x grad(B)/(Zs B^2):

        nV_D^theta = < K_B [ (Pipar + Pperp) V_B,theta + Pperp V_Brip,theta ] >_FS

    Pperp     : (Nrho, Ntheta, Nphi)  int f mu B d3v
    Pipar     : (Nrho, Ntheta, Nphi)  int f vpar^2 d3v
    vB_etheta : V_B,theta from vB_etheta_from_B(..., dB_drho)
    K_B       : 1 if magnetic drifts are on, 0 otherwise (K_Bdrift)

    Optional
    --------
    vBrip_etheta : TF-ripple drift, vB_etheta_from_B(..., dB_drho=ddBpar_drho);
                   it acts on mu only, hence the weight Pperp
    Apar, AparH, Gpar, n, As, Zs : electromagnetic case (advec_Ampere). The
                   code replaces vpar^2 by (vpar - c AparH)(vpar + c Apar),
                   c = Zs/sqrt(As), whose velocity integral is
                   Pipar + c (Apar - AparH) Gpar - c^2 Apar AparH n
    Returns (Nrho,).
    """
    weight = drift_weight(Pperp, Pipar, Apar, AparH, Gpar, n, As, Zs)
    flow = weight * vB_etheta
    if vBrip_etheta is not None:
        flow = flow + np.asarray(Pperp) * vBrip_etheta
    return _fsavg(Js, Js_int, K_B * flow, dtheta, dphi)



def fsavg_nvpol_vpar(Js, Js_int, Gpar, b_etheta, Pipar=None, j_etheta=None,
                     kappa=None, dtheta=None, dphi=None):
    """Poloidal particle flow carried by parallel streaming along b*.

    GYSELA:  B* b*^theta = B^theta + (sqrt(As)/Zs) vpar mu0 J^theta / B
    so  vpar b*_theta  integrated over velocity (B* -> B) gives

        nV_par^theta = < Gpar b_theta + Pipar j_theta >_FS

        b_theta = sqrt(g22) B^theta / B                    (b_etheta_from_B)
        j_theta = sqrt(g22) (sqrt(As)/Zs) mu0 J^theta / B^2 (j_etheta_from_J)

    Gpar     : (Nrho, Ntheta, Nphi)  int f vpar d3v
    b_etheta : (Nrho, Ntheta) if axisymmetric, else (Nrho, Ntheta, Nphi)
    Pipar, j_etheta : optional current (curvature) term of b*; both needed

    kappa    : optional, bstar_kappa(mu0J_par, B, As, Zs). Corrects for the B*_par
               contained in standard moments (GYSELA's saved n_GC, V_GC, ...):
               Gpar = B (Gpar~ + kappa Pipar~), with ~ the moments without B*,
               so to first order in kappa

        nV_par^theta = < Gpar b_theta + Pipar (j_theta - kappa b_theta) >_FS

               Needed when the flow is small: Gpar is then dominated by its
               kappa Pipar part. Requires Pipar. Error O(kappa^2).
    Returns (Nrho,).
    """
    flow = np.asarray(Gpar) * _as3d(b_etheta)
    if (Pipar is None) != (j_etheta is None):
        raise ValueError("the b* current term needs both Pipar and j_etheta")
    if j_etheta is not None:
        flow = flow + np.asarray(Pipar) * _as3d(j_etheta)
    if kappa is not None:
        if Pipar is None:
            raise ValueError("the B* correction (kappa) needs Pipar")
        flow = flow - np.asarray(Pipar) * _as3d(kappa) * _as3d(b_etheta)
    return _fsavg(Js, Js_int, flow, dtheta, dphi)


# =============================================================================
# E. Section 2: pressure and stress  (items 6-8, exact: no drift)
# =============================================================================

def fsavg_pressure_perp(Js, Js_int, Pperp, dtheta=None, dphi=None):
    """Flux-surface-averaged perpendicular pressure.

        P_perp(rho) = < P_perp(rho,theta,phi) >_FS ,  P_perp = int f mu B d3v

    Pperp : (Nrho, Ntheta, Nphi), e.g. GYSELA's Pperp_GC.  Returns (Nrho,).
    """
    return _fsavg(Js, Js_int, Pperp, dtheta, dphi)



def fsavg_pressure_par(Js, Js_int, Ppar, dtheta=None, dphi=None):
    """Flux-surface-averaged parallel pressure (in the frame moving with V_GC).

        P_par(rho) = < P_par(rho,theta,phi) >_FS ,
        P_par = int f (vpar - V_GC)^2 d3v = Pipar - Gpar^2 / n   (no factor 1/2)

    Ppar : (Nrho, Ntheta, Nphi), e.g. GYSELA's Ppar_GC, or
           ppar_from_moments(n, Gpar, Pipar).  Returns (Nrho,).

    Note: < Pipar - Gpar^2/n >_FS is not < Pipar >_FS - <Gpar>^2/<n>: the local
    V_GC(rho,theta,phi) is subtracted before averaging, as in GYSELA.
    """
    return _fsavg(Js, Js_int, Ppar, dtheta, dphi)



def fsavg_stress_par(Js, Js_int, Pipar, dtheta=None, dphi=None):
    """Flux-surface-averaged parallel stress.

        Pi_par(rho) = < Pi_par(rho,theta,phi) >_FS ,  Pi_par = int f vpar^2 d3v

    Pipar : (Nrho, Ntheta, Nphi). From GYSELA output: Ppar_GC + n_GC V_GC^2
            (moments_from_gysela(...)["Pipar"]).  Returns (Nrho,).
    """
    return _fsavg(Js, Js_int, Pipar, dtheta, dphi)

# --- GYSELA particle post-processing: stress_FSavg and Tir (rprof_part) -------
def pressure_coeff(ipow=1):
    """GYSELA's coeff_pressr  c_P = 1 / (1/2 + ipow).

    For a Maxwellian, int f E d3v = (1/2 + ipow) n T with E = vpar^2/2 + mu B,
    so c_P int f E d3v = n T.  ipow = 1: 5D run (mu grid); ipow = 0: 4D run (mu = 0).
    """
    return 1.0 / (0.5 + ipow)



def fsavg_stress_part(Js, Js_int, Pipar, Pperp, ipow=1, dtheta=None, dphi=None):
    """GYSELA's stress_FSavg (rprof_part) from the 3D moments, with J0 -> 1:

        stress(rho) = c_P < int f (vpar^2/2 + mu B) d3v >_FS = c_P < Pipar/2 + Pperp >_FS
                    = < (Pipar + 2 Pperp)/3 >_FS        for ipow = 1

    Isotropic pressure plus 1/3 of the parallel flow energy (Pipar = Ppar + n V^2).
    Pipar, Pperp : (Nrho, Ntheta, Nphi).  Returns (Nrho,).
    """
    energy = 0.5 * np.asarray(Pipar, dtype=float) + np.asarray(Pperp, dtype=float)
    return pressure_coeff(ipow) * _fsavg(Js, Js_int, energy, dtheta, dphi)



def fsavg_temperature_ir(Js, Js_int, n, Pipar, Pperp, ipow=1, dtheta=None, dphi=None):
    """Temperature of GYSELA's post-processing, Tir = stress_FSavg / dens_FSavg:

        Tir(rho) = c_P < Pipar/2 + Pperp >_FS / < n >_FS
                 = < Ppar + 2 Pperp >_FS / (3 <n>_FS) + < n V^2 >_FS / (3 <n>_FS)   (ipow = 1)

    A ratio of averages (2/3 of the mean energy per particle), not <T>_FS. For a
    species at rest it is (T_par + 2 T_perp)/3. Returns (Nrho,).
    """
    return (fsavg_stress_part(Js, Js_int, Pipar, Pperp, ipow, dtheta, dphi)
            / _fsavg(Js, Js_int, n, dtheta, dphi))

# =============================================================================
# F. Section 4: radial particle fluxes  (items 11-13)
# =============================================================================

def fsavg_Gamma_vE_r(Js, Js_int, n, vE_rho, dtheta=None, dphi=None):
    """Radial particle flux carried by the ExB drift (item 11).

        Gamma_E(rho) = < n V_E^rho >_FS

    n      : (Nrho, Ntheta, Nphi) 3D density
    vE_rho : (Nrho, Ntheta, Nphi) radial ExB velocity V_E^rho (vE_rho_from_phi)
    Returns (Nrho,).
    """
    return _fsavg(Js, Js_int, np.asarray(n) * np.asarray(vE_rho), dtheta, dphi)



def fsavg_Gamma_vEn0_r(Js, Js_int, n, vE_rho, dtheta=None, dphi=None):
    """Radial particle flux carried by the n=0 part of the ExB drift (item 12).

        Gamma_E,n=0(rho) = < n <V_E^rho>_phi >_FS

    vE_rho : full 3D V_E^rho; its toroidal average is taken here.
    Returns (Nrho,).
    """
    return _fsavg(Js, Js_int, np.asarray(n) * phi_average(vE_rho), dtheta, dphi)



def fsavg_Gamma_vD_r(Js, Js_int, Pperp, Pipar, vB_rho,
                     K_B=1.0, vBrip_rho=None,
                     Apar=None, AparH=None, Gpar=None, n=None, As=1.0, Zs=1.0,
                     dtheta=None, dphi=None):
    """Radial particle flux carried by the magnetic drift (item 13, neoclassical).

        Gamma_D(rho) = < K_B [ D V_B^rho + Pperp V_Brip^rho ] >_FS ,
        D = Pipar_EM + Pperp   (drift_weight)

    Pperp, Pipar : (Nrho, Ntheta, Nphi) 3D moments
    vB_rho       : V_B^rho from vB_rho_from_B(..., dB_dtheta)
    vBrip_rho    : TF ripple, vB_rho_from_B(..., dB_dtheta=ddBpar_dtheta,
                   dB_dphi=ddBpar_dphi); weight Pperp only
    Apar, AparH, Gpar, n, As, Zs : electromagnetic weight, as in drift_weight
    Returns (Nrho,).
    """
    weight = drift_weight(Pperp, Pipar, Apar, AparH, Gpar, n, As, Zs)
    flux = weight * vB_rho
    if vBrip_rho is not None:
        flux = flux + np.asarray(Pperp) * vBrip_rho
    return _fsavg(Js, Js_int, K_B * flux, dtheta, dphi)


# -----------------------------------------------------------------------------
# F.2 Radial velocities: field averages and effective velocities
# -----------------------------------------------------------------------------
#   <V^rho>_FS          average of the local velocity field (each point weighted by volume)
#   <Gamma>_FS/<n>_FS   effective velocity: the velocity that carries the flux
#   They differ by the correlation of density and velocity on the surface:
#       <n V>/<n> = <V> + <dn dV>/<n>,   dX = X - <X>_FS
#   V^rho = d rho/dt is the contravariant component, in units of rg per unit time.

def vD_rho_fluid(vB_rho, Pperp, Pipar, n, K_B=1.0, vBrip_rho=None,
                 Apar=None, AparH=None, Gpar=None, As=1.0, Zs=1.0):
    """Local mean radial magnetic-drift velocity of the species (3D field):

        V_D^rho = int f v_D^rho d3v / n = K_B [ D V_B^rho + Pperp V_Brip^rho ] / n ,
        D = Pipar_EM + Pperp   (drift_weight)

    Same inputs as fsavg_Gamma_vD_r, plus n (Nrho, Ntheta, Nphi). Unlike V_E,
    the magnetic drift depends on vpar and mu, so its fluid velocity needs the
    moments. Returns (Nrho, Ntheta, Nphi).
    """
    n = np.asarray(n, dtype=float)
    weight = drift_weight(Pperp, Pipar, Apar, AparH, Gpar, n, As, Zs)
    flux = weight * np.asarray(vB_rho)
    if vBrip_rho is not None:
        flux = flux + np.asarray(Pperp) * vBrip_rho
    return K_B * flux / n



def fsavg_vE_r(Js, Js_int, vE_rho, dtheta=None, dphi=None):
    """Flux-surface average of the radial ExB velocity field:

        <V_E^rho>_FS(rho)

    vE_rho : (Nrho, Ntheta, Nphi), from vE_rho_from_phi with Phi3D.gradient()
    Not weighted by n; for the velocity carrying the flux use
    effective_velocity(fsavg_Gamma_vE_r(...), fsavg_density(...)).
    Returns (Nrho,).
    """
    return _fsavg(Js, Js_int, vE_rho, dtheta, dphi)



def fsavg_vD_r(Js, Js_int, vB_rho, Pperp, Pipar, n,
               K_B=1.0, vBrip_rho=None,
               Apar=None, AparH=None, Gpar=None, As=1.0, Zs=1.0,
               dtheta=None, dphi=None):
    """Flux-surface average of the local radial magnetic-drift velocity:

        <V_D^rho>_FS(rho),   V_D^rho from vD_rho_fluid

    Inputs as fsavg_Gamma_vD_r, plus n. Returns (Nrho,).
    """
    vD = vD_rho_fluid(vB_rho, Pperp, Pipar, n, K_B, vBrip_rho, Apar, AparH, Gpar, As, Zs)
    return _fsavg(Js, Js_int, vD, dtheta, dphi)



def effective_velocity(Gamma_fs, n_fs):
    """Effective radial velocity  V_eff(rho) = <Gamma>_FS / <n>_FS.

    Gamma_fs : (Nrho,) any averaged flux: fsavg_Gamma_vE_r, fsavg_Gamma_vEn0_r,
               fsavg_Gamma_vD_r, or the exact fs_average(A=flx.Gamma_vE_r, ...)
    n_fs     : (Nrho,) fsavg_density
    Returns (Nrho,); NaN where <n>_FS = 0.
    """
    Gamma_fs, n_fs = np.asarray(Gamma_fs, dtype=float), np.asarray(n_fs, dtype=float)
    if Gamma_fs.shape != n_fs.shape:
        raise ValueError(f"shapes: Gamma {Gamma_fs.shape}, n {n_fs.shape}")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n_fs != 0, Gamma_fs / n_fs, np.nan)
        
# Public name for the core average (same as _fsavg).
fs_average = _fsavg
