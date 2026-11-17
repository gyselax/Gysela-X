"""Derivatives of fields on the Gysela-X++ grid (tor1, tor2, tor3).

Gysela-X++ saves fields (electrostatic potential, |B|, ...) but not their
derivatives, so they are computed here.

    tor2 (theta), tor3 (phi) : periodic, uniform, no repeated point
        "spline"   (default) derivative of the periodic cubic-spline interpolant,
                   m_{i-1} + 4 m_i + m_{i+1} = 3 (f_{i+1} - f_{i-1}) / h, solved
                   exactly with FFT: m^ = 3 i sin(kh) / (h (2 + cos kh)) f^  (4th order)
        "spectral" i k f^ (Nyquist mode set to 0): exact for resolved modes
        "fd2"      (f_{i+1} - f_{i-1}) / (2 h)
    tor1 (rho) : possibly non-uniform, not periodic
        "spline"   not-a-knot cubic spline (scipy); "fd2" if scipy is missing
        "fd2"      2nd order, one-sided at the edges

Numpy functions (any axis): d_periodic, d_radial.
xarray function (by dimension name, any other dimensions): derivative.
"""
import numpy as np

__all__ = ["DERIVATIVE_METHODS", "d_periodic", "d_radial", "derivative", "period_of"]

DERIVATIVE_METHODS = ("spline", "spectral", "fd2")


# =============================================================================
# numpy
# =============================================================================
def d_periodic(A, axis, period, method="spline"):
    """d/dx along a uniform periodic axis without repeated point.

    A      : array; `axis` is the periodic direction, of n points
    period : length of the period (2 pi for theta, Lphi for phi)
    """
    if method not in DERIVATIVE_METHODS:
        raise ValueError(f"method must be one of {DERIVATIVE_METHODS}")
    A = np.asarray(A, dtype=float)
    n = A.shape[axis]
    if n == 1:
        return np.zeros_like(A)
    h = period / n
    if method == "fd2":
        return (np.roll(A, -1, axis) - np.roll(A, 1, axis)) / (2 * h)
    k = 2 * np.pi / period * np.fft.fftfreq(n, d=1.0 / n)
    if method == "spectral":
        mult = 1j * k
        if n % 2 == 0:
            mult[n // 2] = 0.0
    else:
        kh = k * h
        mult = 3j * np.sin(kh) / (h * (2 + np.cos(kh)))
    shape = [1] * A.ndim
    shape[axis] = n
    return np.real(np.fft.ifft(mult.reshape(shape) * np.fft.fft(A, axis=axis), axis=axis))


def d_radial(A, r, method="spline", axis=0):
    """d/dr along `axis` on the (possibly non-uniform) grid r.

    method : "spline" not-a-knot cubic spline (scipy; "fd2" if scipy is missing)
             "fd2"    2nd order, one-sided at the edges ("spectral" means "fd2" here)
    Returns (derivative, method actually used).
    """
    A = np.asarray(A, dtype=float)
    r = np.asarray(r, dtype=float)
    if A.shape[axis] != r.size:
        raise ValueError(f"radial size {A.shape[axis]} != len(r) {r.size}")
    if method == "spline":
        try:
            from scipy.interpolate import CubicSpline
        except ImportError:
            method = "fd2"
        else:
            return CubicSpline(r, A, axis=axis).derivative()(r), "spline"
    if method in ("fd2", "spectral"):
        return np.gradient(A, r, axis=axis, edge_order=2), "fd2"
    raise ValueError(f"method must be one of {DERIVATIVE_METHODS}")


# =============================================================================
# xarray (named dimensions)
# =============================================================================
PERIODIC_DIMS = ("tor2", "tor3")
RADIAL_DIM = "tor1"


def period_of(coord, breakpoints=None, default=2 * np.pi):
    """Length of the period of a uniform periodic coordinate without repeated point.

    breakpoints : the spline breakpoints of that dimension, if saved (Gysela-X++
                  saves breakpoints_tor2 with N+1 points: period = last - first)
    Otherwise N * (c[1] - c[0]); `default` for a single point.
    """
    if breakpoints is not None:
        bp = np.asarray(breakpoints, dtype=float)
        if bp.size == np.size(coord) + 1:
            return float(bp[-1] - bp[0])
    c = np.asarray(coord, dtype=float)
    if c.size < 2:
        return float(default)
    return float(c.size * (c[1] - c[0]))


def derivative(da, dim, method="spline", period=None):
    """d da / d dim for an xarray DataArray, keeping all its dimensions.

    dim    : "tor1" (radial, uses the tor1 coordinate values),
             "tor2" or "tor3" (periodic; period from `period`, else inferred
             from the coordinate, see period_of)
    If `dim` is not a dimension of da (e.g. tor3 in an axisymmetric field),
    the derivative is zero. Works lazily on dask-backed arrays.
    Returns (derivative DataArray, method actually used).
    """
    import xarray as xr
    if dim not in da.dims:
        return xr.zeros_like(da), method
    if da.chunks is not None:                       # the derivative needs the whole axis
        da = da.chunk({dim: -1})
    if dim == RADIAL_DIM:
        r = np.asarray(da[dim].values, dtype=float)
        used = d_radial(np.zeros((r.size, 1)), r, method)[1]
        func = lambda a: d_radial(a, r, method, axis=-1)[0]
    else:
        L = period if period is not None else period_of(da[dim].values)
        used = method
        func = lambda a: d_periodic(a, -1, L, method)
    out = xr.apply_ufunc(func, da, input_core_dims=[[dim]], output_core_dims=[[dim]],
                         dask="parallelized", output_dtypes=[float])
    return out.transpose(*da.dims), used
