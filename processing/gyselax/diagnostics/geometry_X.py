"""Magnetic geometry of a Gysela-X++ run, from GyselaX_initconfig.nc.

The file is read by gyselax.diagnostics.Field; GeometryX takes the resulting
Field (or its xarray Dataset) and provides every geometric quantity needed by
fsavg_quantities.py, under the same attribute names as the Fortran
MagneticConfig (Js, Js_int, B, g22, B_theta, b_phi, dB_dtheta, mu0J_par, ...),
so the formula library is used unchanged.

    from gyselax.diagnostics.Field import Field
    from geometry_X import GeometryX

    field = Field(path)
    geom = GeometryX(field)
    geom.summary(); geom.print_check()

    geom.Js, geom.B, geom.b_phi          # numpy, (Nrho, Ntheta) axisymmetric or (Nrho, Ntheta, Nphi)
    geom.da["Js"]                        # the same as xarray DataArrays, dims (tor1, tor2[, tor3])
    geom.fs_average(field["density"])    # <A>_FS for any extra dims (time, species, ...)

Coordinates: tor1 = rho (radial), tor2 = theta (poloidal), tor3 = phi
(toroidal). Geometry is (tor1, tor2) for an axisymmetric equilibrium and
(tor1, tor2, tor3) otherwise; both work.

What is read and what is derived (Gysela-X++ saves less than the Fortran
magnet_config file):

    read     B_norm -> B ; B_tor{1,2,3}_contra -> B^i ; CovariantMetricTensor_ij -> g_ij ;
             ContravariantMetricTensor_ij -> g^ij ; mu0J_tor{1,2,3}_contra -> mu0 J^i ;
             R_coord, Z_coord ; safety_factor_tor1 -> q ; R0, q0, qa, kappa, delta, beta
             (stacked B_contra, mu0J_contra, *MetricTensor are used if the
             component datasets are missing)
    derived  B_i = g_ij B^j            b_i = B_i / B
             Js = sqrt(det g_ij)       (> 0: (tor1, tor2, tor3) right-handed, confirmed,
                                        as for the Fortran jacob_space)
             Js_int = sum Js dtheta dphi   (= Fortran intdthetadphi_Js)
             dB/dtor1, dB/dtor2 (, dB/dtor3): cubic-spline derivatives
             mu0 J.b = mu0 J^i B_i / B
"""
import numpy as np

from derivatives import derivative, period_of

__all__ = ["GeometryX", "GYSELAX_NAMES", "SPACE"]

SPACE = ("tor1", "tor2", "tor3")

#: Gysela-X++ dataset -> attribute (same names as the Fortran MagneticConfig)
GYSELAX_NAMES = {
    "B_norm": "B",
    "B_tor1_contra": "B_rho_contra", "B_tor2_contra": "B_theta_contra", "B_tor3_contra": "B_phi_contra",
    "mu0J_tor1_contra": "mu0J_rho_contra", "mu0J_tor2_contra": "mu0J_theta_contra",
    "mu0J_tor3_contra": "mu0J_phi_contra",
    **{f"CovariantMetricTensor_{i}{j}": f"g{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3)},
    **{f"ContravariantMetricTensor_{i}{j}": f"g{i}{j}_contra" for i in (1, 2, 3) for j in (1, 2, 3)},
    "R_coord": "R", "Z_coord": "Z",
    "safety_factor_tor1": "q", "pressure_tor1": "pressure", "current_tor1": "current",
    "dPsidr_tor1": "dpsi_drho",
}
#: stacked datasets, used when the components are missing: name -> (component dim, attributes)
STACKED = {
    "B_contra": ("metric1", ("B_rho_contra", "B_theta_contra", "B_phi_contra")),
    "mu0J_contra": ("metric1", ("mu0J_rho_contra", "mu0J_theta_contra", "mu0J_phi_contra")),
}
TENSORS = {"CovariantMetricTensor": "", "ContravariantMetricTensor": "_contra"}
SCALARS = ("R0", "q0", "qa", "kappa", "delta", "beta", "time_init")
REQUIRED = ("B", "B_rho_contra", "B_theta_contra", "B_phi_contra",
            *(f"g{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3)))
#: attributes that are None when their dataset is absent (as in MagneticConfig)
OPTIONAL = set(GYSELAX_NAMES.values()) | {"mu0J_par"}


class GeometryX:
    """Magnetic geometry of a Gysela-X++ run (see the module docstring)."""

    def __init__(self, field, method="spline"):
        """field  : gyselax Field, or an xarray Dataset with the initconfig variables
        method : derivative method for dB ("spline", "spectral", "fd2")"""
        ds = getattr(field, "ds", field)
        self.method = method
        self.da = {}
        self.scalars = {}
        self.read_info = dict(read=[], derived=[], missing=[])

        def keep(name, arr):                    # spatial dims only, canonical order, loaded
            dims = [d for d in SPACE if d in arr.dims]
            if set(arr.dims) - set(dims):
                return False
            self.da[name] = arr.transpose(*dims).load().astype(float)
            return True

        for gname, attr in GYSELAX_NAMES.items():
            if gname in ds and keep(attr, ds[gname]):
                self.read_info["read"].append(gname)
        for gname, (cdim, attrs) in STACKED.items():
            if gname in ds and any(a not in self.da for a in attrs):
                for i, a in enumerate(attrs):
                    if a not in self.da and keep(a, ds[gname].isel({cdim: i})):
                        self.read_info["read"].append(f"{gname}[{i}]")
        for gname, suffix in TENSORS.items():
            if gname in ds:
                for i in range(3):
                    for j in range(3):
                        a = f"g{i + 1}{j + 1}{suffix}"
                        if a not in self.da and keep(a, ds[gname].isel(metric1=i, metric2=j)):
                            self.read_info["read"].append(f"{gname}[{i},{j}]")
        for s in SCALARS:
            if s in ds and ds[s].ndim == 0:
                self.scalars[s] = float(ds[s].values)
        missing = [a for a in REQUIRED if a not in self.da]
        if missing:
            raise KeyError(f"GyselaX_initconfig: missing {missing}; found "
                           f"{sorted(k for k in ds.data_vars if not k.startswith('time'))}")

        # grid of the run (from the dataset: tor3 may exist in the data only)
        self.coords = {d: np.asarray(ds[d].values, dtype=float) for d in SPACE if d in ds.coords}
        self.periods = {d: period_of(self.coords[d], ds[f"breakpoints_{d}"].values
                                     if f"breakpoints_{d}" in ds else None)
                        for d in ("tor2", "tor3") if d in self.coords}
        self._derive()

    @classmethod
    def from_path(cls, path, **kwargs):
        from gyselax.diagnostics.Field import Field
        return cls(Field(path), **kwargs)

    # =========================================================================
    # Derived quantities
    # =========================================================================
    def _derive(self):
        import xarray as xr
        d = self.da
        g = [[d[f"g{i}{j}"] for j in (1, 2, 3)] for i in (1, 2, 3)]
        Bc = [d["B_rho_contra"], d["B_theta_contra"], d["B_phi_contra"]]
        # covariant B_i = g_ij B^j
        for i, name in enumerate(("B_rho", "B_theta", "B_phi")):
            d[name] = sum(g[i][j] * Bc[j] for j in range(3))
        # Jacobian sqrt(det g_ij)
        det = (g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1])
               - g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0])
               + g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]))
        self.read_info["det_g_min"] = float(det.min())
        d["Js"] = np.sqrt(np.abs(det))
        # integral of Js over a flux surface
        d["Js_int"] = self._surface_sum(d["Js"])
        # derivatives of |B|
        for dim, name in (("tor1", "dB_drho"), ("tor2", "dB_dtheta"), ("tor3", "dB_dphi")):
            d[name], used = derivative(d["B"], dim, self.method, self.periods.get(dim))
            d[name] = d[name].load()
            if dim == "tor1":
                self.read_info["radial_derivative"] = used
        # current along b, for B*_par = B + (sqrt(As)/Zs) vpar mu0 J.b / B
        if all(f"mu0J_{c}_contra" in d for c in ("rho", "theta", "phi")):
            d["mu0J_par"] = (d["mu0J_rho_contra"] * d["B_rho"] + d["mu0J_theta_contra"] * d["B_theta"]
                             + d["mu0J_phi_contra"] * d["B_phi"]) / d["B"]
        for c in ("rho", "theta", "phi"):
            d[f"b_{c}"] = d[f"B_{c}"] / d["B"]
        self.read_info["derived"] = ["B_rho", "B_theta", "B_phi", "b_rho", "b_theta", "b_phi", "Js",
                                     "Js_int", "dB_drho", "dB_dtheta", "dB_dphi"] + \
                                    (["mu0J_par"] if "mu0J_par" in d else [])
        self._xr = xr

    def _surface_sum(self, A):
        """sum_{theta,phi} A dtheta dphi, over tor2 and tor3 (Lphi if A has no tor3)."""
        s = A.sum([x for x in ("tor2", "tor3") if x in A.dims]) * self.dtheta
        return s * (self.Lphi / A.sizes["tor3"] if "tor3" in A.dims else self.Lphi)

    # =========================================================================
    # Flux-surface average (xarray, any extra dimensions)
    # =========================================================================
    def fs_average(self, A):
        """<A>_FS(tor1, ...) = sum_{theta,phi} A Js dtheta dphi / Js_int.

        A : DataArray with tor1, tor2 (and tor3 for 3D runs) among its dims, plus
            any others (time_diag, species, ...), which are kept. Lazy if A is.
        """
        if "tor2" not in A.dims:
            raise ValueError(f"fs_average needs tor2 among the dims of A, got {A.dims}")
        return self._surface_sum(A * self.da["Js"]) / self.da["Js_int"]

    @staticmethod
    def phi_average(A):
        """Toroidal (n = 0) average <A>_phi: mean over tor3 (A itself if 2D)."""
        return A.mean("tor3") if "tor3" in A.dims else A

    # =========================================================================
    # numpy access, same names as the Fortran MagneticConfig
    # =========================================================================
    def __getattr__(self, name):
        if name.startswith("_") or name in ("da", "scalars", "coords", "periods", "read_info", "method"):
            raise AttributeError(name)
        if name in self.da:
            return self.da[name].values
        if name in self.scalars:
            return self.scalars[name]
        if name in OPTIONAL:
            return None                          # optional dataset absent (as MagneticConfig)
        raise AttributeError(name)

    def field(self, arr):
        """numpy geometry-only field (Nrho, Ntheta[, 1 or Nphi]) -> DataArray."""
        arr = np.asarray(arr, dtype=float)
        if arr.ndim == 3 and arr.shape[2] == 1 and "tor3" not in self.da["B"].dims:
            arr = arr[:, :, 0]
        dims = SPACE[:arr.ndim]
        return self._xr.DataArray(arr, dims=dims,
                                  coords={k: self.coords[k] for k in dims if k in self.coords})

    @property
    def axisymmetric(self):
        return "tor3" not in self.da["B"].dims

    @property
    def rho(self):
        return self.coords["tor1"]

    @property
    def theta(self):
        return self.coords["tor2"]

    @property
    def Nrho(self):
        return self.da["B"].sizes["tor1"]

    @property
    def Ntheta(self):
        return self.da["B"].sizes["tor2"]

    @property
    def shape(self):
        """(Nrho, Ntheta), as MagneticConfig.shape."""
        return (self.Nrho, self.Ntheta)

    @property
    def Ltheta(self):
        return self.periods.get("tor2", 2 * np.pi)

    @property
    def dtheta(self):
        return self.Ltheta / self.Ntheta

    @property
    def Nphi(self):
        """Number of toroidal points of the run (1 for a 2D run)."""
        return self.coords["tor3"].size if "tor3" in self.coords else 1

    @property
    def Lphi(self):
        """Toroidal extent: from tor3 (and breakpoints_tor3) if present, else 2 pi."""
        return self.periods.get("tor3", 2 * np.pi)

    def dphi(self, Nphi=None):
        return self.Lphi / (Nphi or self.Nphi)

    def fs_grid(self, Nphi=None):
        """Keyword arguments of the numpy fsavg_* functions: Js, Js_int, dtheta, dphi."""
        return dict(Js=self.Js, Js_int=self.Js_int, dtheta=self.dtheta, dphi=self.dphi(Nphi))

    @property
    def g_co(self):
        return np.array([[self.da[f"g{i}{j}"].values for j in (1, 2, 3)] for i in (1, 2, 3)])

    @property
    def g_contra(self):
        if not all(f"g{i}{j}_contra" in self.da for i in (1, 2, 3) for j in (1, 2, 3)):
            return None
        return np.array([[self.da[f"g{i}{j}_contra"].values for j in (1, 2, 3)] for i in (1, 2, 3)])

    # =========================================================================
    # Checks and summary
    # =========================================================================
    def check(self):
        """Consistency of what was read, as relative errors (smaller is better)."""
        res = {}

        def rel(a, b):
            scale = np.abs(b).max()
            return float(np.abs(a - b).max() / scale) if scale > 0 else float(np.abs(a).max())

        d = self.da
        B2 = sum(d[f"B_{c}"] * d[f"B_{c}_contra"] for c in ("rho", "theta", "phi"))
        res["B^2 = B_i B^i"] = rel(B2.values, (d["B"] ** 2).values)
        res["B^rho = 0 (flux coordinates)"] = float(
            np.abs(d["B_rho_contra"]).max() / np.abs(d["B_theta_contra"]).max())
        gc = self.g_contra
        if gc is not None:
            prod = np.einsum("ij...,jk...->ik...", self.g_co, gc)
            eye = np.eye(3).reshape(3, 3, *([1] * (prod.ndim - 2)))
            res["g_ij g^jk = delta"] = float(np.abs(prod - eye).max())
        res["det g_ij > 0 (min det / max det)"] = self.read_info["det_g_min"] / float(
            (self.da["Js"] ** 2).max())
        for dim in ("tor2", "tor3"):
            if dim in self.coords and self.coords[dim].size > 1:
                dc = np.diff(self.coords[dim])
                res[f"{dim} uniform"] = float(np.abs(dc - dc[0]).max() / abs(dc[0]))
        if "q" in d and self.axisymmetric and abs(self.Lphi - 2 * np.pi) < 1e-12:
            # q = (1/2pi) oint B^phi/B^theta dtheta, for any poloidal angle
            q_geo = (d["B_phi_contra"] / d["B_theta_contra"]).sum("tor2") * self.dtheta / (2 * np.pi)
            res["q from B^phi/B^theta vs safety_factor"] = rel(q_geo.values, d["q"].values)
        return res

    # =========================================================================
    # Length unit of the coordinates (convention N2)
    # =========================================================================
    def half_width(self):
        """(R_max - R_min)/2 of the outermost grid surface, in the code length unit:
        the minor radius a if the grid ends at the plasma edge (None without R_coord)."""
        if "R" not in self.da:
            return None
        R = self.da["R"]
        return float(R.max() - R.min()) / 2

    def length_unit(self):
        """Best guess of the length unit of (tor1, R_coord, metric), from R0 and the
        half width (R_max - R_min)/2 of the grid: 'rho_ref', 'a' or 'R_ref'."""
        R0, hw = self.scalars.get("R0"), self.half_width()
        if R0 is None or hw is None:
            return "unknown"
        if R0 > 30 and hw > 10:
            return "rho_ref"
        if abs(R0 - 1) < 0.05 and hw < 0.9:
            return "R_ref"
        if 0.5 < hw < 2:
            return "a"
        return "unknown"

    def drift_scale(self, rhostar, a_code=None):
        """Factor rho_ref / L of the drifts in code units (convention N2), with the
        C++ definition rho* = rho_ref / a, a = (R_max - R_min)/2 (Table 5 of the
        normalisation note): rho_ref / L = rho* a / L = rho* * a_code.

        a_code : minor radius in the code length unit (default: half_width(); give it
                 if the grid extends beyond the plasma edge)
            lengths in rho_ref -> a_code = 1/rho*  -> 1
            lengths in a       -> a_code = 1       -> rho*
            lengths in R_ref   -> a_code = a/R_ref -> rho* a/R_ref
        """
        a_code = self.half_width() if a_code is None else a_code
        if a_code is None:
            raise ValueError("no R_coord in the initconfig: give the minor radius in code units (--a_code)")
        return rhostar * a_code

    def orientation(self):
        """Sign of d(R, Z)/d(tor1, tor2): +1 if theta turns counter-clockwise in (R, Z)."""
        if "R" not in self.da or "Z" not in self.da:
            return None
        R, Z = self.da["R"], self.da["Z"]
        dR1, _ = derivative(R, "tor1"); dZ1, _ = derivative(Z, "tor1")
        dR2, _ = derivative(R, "tor2", period=self.Ltheta); dZ2, _ = derivative(Z, "tor2", period=self.Ltheta)
        jac = (dR1 * dZ2 - dR2 * dZ1).values[1:-1]
        return int(np.sign(np.median(jac)))

    def print_check(self):
        print("Consistency checks of the Gysela-X++ geometry:")
        for k, v in self.check().items():
            if k.startswith("det"):
                flag = "ok" if v > 0 else "CHECK (left-handed coordinates?)"
                print(f"  {k:<42s} {v:9.2e}   {flag}")
                continue
            flag = "ok" if v < 1e-6 else ("small" if v < 1e-2 else "CHECK")
            print(f"  {k:<42s} {v:9.2e}   {flag}")
        o = self.orientation()
        if o is not None:
            print(f"  {'poloidal orientation of (R, Z)':<42s} {o:+9d}   "
                  f"({'counter-clockwise' if o > 0 else 'clockwise'} theta)")

    def summary(self):
        lines = [
            "GeometryX (Gysela-X++ initconfig)",
            f"  grid           Nrho = {self.Nrho}, Ntheta = {self.Ntheta}, Nphi = {self.Nphi}"
            f"   ({'axisymmetric' if self.axisymmetric else '3D'} geometry)",
            f"  tor1           {self.rho.min():.4g} ... {self.rho.max():.4g}",
            f"  dtheta         {self.dtheta:.6g}   (period {self.Ltheta:.6g})",
            f"  Lphi           {self.Lphi:.6g}  ({self.Lphi / (2 * np.pi):.4g} x 2 pi)",
            f"  |B|            {float(self.da['B'].min()):.4g} ... {float(self.da['B'].max()):.4g}",
        ]
        if "q" in self.da:
            lines.append(f"  q              {float(self.da['q'].min()):.4g} ... {float(self.da['q'].max()):.4g}")
        hw = self.half_width()
        if hw is not None:
            unit = self.length_unit()
            hint = {"rho_ref": "drift_scale = 1 (default)",
                    "a": f"--rhostar (drift_scale = rho* x {hw:.4g})",
                    "R_ref": f"--rhostar (drift_scale = rho* x {hw:.4g})"}.get(
                        unit, "check the best ratio of radial_velocities")
            lines.append(f"  lengths        R0 = {self.scalars.get('R0', float('nan')):.4g}, "
                         f"(R_max - R_min)/2 = {hw:.4g}: unit {unit} -> {hint} (N2)")
        if self.scalars:
            lines.append("  scalars        " + ", ".join(f"{k} = {v:g}" for k, v in self.scalars.items()))
        lines.append(f"  derived        {', '.join(self.read_info['derived'])}"
                     f"  (d/dtor1: {self.read_info.get('radial_derivative')})")
        if "mu0J_par" not in self.da:
            lines.append("  no mu0J_contra: B* corrections unavailable")
        return "\n".join(lines)

    def __repr__(self):
        return f"GeometryX(Nrho={self.Nrho}, Ntheta={self.Ntheta}, Nphi={self.Nphi}, Lphi={self.Lphi:.4g})"
