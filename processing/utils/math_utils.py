import numpy as np
import sys

__all__ = (
        'get_greville_points',
        'get_n_break_points'
        )

def get_greville_points(breaks, boundary_conditions, spline_degree = 3):
    """
    Calculate the Greville abcissae of splines defined over the cells described by the
    break points. Break points are the boundaries of the cells on which the splines are
    defined.
    In the periodic case the break points include the periodic point in order to define
    the length of the domain.

    Parameters
    ----------
    breaks : ArrayLike[float]
        An array or list describing the break points.
    boundary_conditions : str
        One of:
        - PERIODIC : If the splines have periodic boundary conditions then the points
                     will be defined such that no two points refer to the same physical
                     point (e.g. pi and 3pi on a domain with periodicity of 2pi).
        - GREVILLE : If the splines have Greville boundary conditions then the knots
                     are assumed to be grouped at the boundary meaning that the number
                     of Greville abcissae is equal to the number of basis splines.
        - HERMITE  : If the splines have Hermite boundary conditions then the Greville
                     abcissae are used for the central points. Ncells+1 points are
                     returned.

    Returns
    -------
    np.array
        An array containing the interpolation points.
    """
    print(f"Building Greville points for splines on the domain [{breaks[0]}, {breaks[-1]})")
    assert boundary_conditions in ('PERIODIC', 'GREVILLE', 'HERMITE')
    if boundary_conditions == 'GREVILLE':
        knots = [breaks[0]]*spline_degree + list(breaks) + [breaks[-1]]*spline_degree
    else:
        length = breaks[-1] - breaks[0]
        knots = list(breaks[-spline_degree-1:-1] - length) + list(breaks) + \
                list(breaks[1:spline_degree+1] + length)

    # Calculate the moving average
    greville_pts = np.convolve(knots[1:-1], np.ones(spline_degree), 'valid') / spline_degree

    n_interpolation_points = len(breaks) - (boundary_conditions != 'PERIODIC') + \
            (boundary_conditions == 'GREVILLE') * ((spline_degree+1)//2)

    if boundary_conditions == 'PERIODIC':
        idx = np.searchsorted(greville_pts, breaks[0])
        if abs(greville_pts[idx]-breaks[0]) > spline_degree * sys.float_info.epsilon:
            idx += 1
        greville_pts = greville_pts[idx:idx+len(breaks)-1]
        greville_pts = ((greville_pts - breaks[0]) % (length)) + breaks[0]
        greville_pts = np.sort(greville_pts)
    elif boundary_conditions == 'HERMITE':
        n_bcs = ((spline_degree-1)//2)
        greville_pts = greville_pts[n_bcs:-n_bcs]

    print("Generated grid with {len(greville_pts)} points")

    return greville_pts

def get_n_break_points(n_grid_points : int, boundary_conditions : str, spline_degree : int = 3):
    """
    Calculate the number of break points required in order to have the requested
    number of grid points given the requested boundary conditions and spline
    degree.
    """
    assert boundary_conditions in ('PERIODIC', 'GREVILLE', 'HERMITE')
    bc_greville = boundary_conditions == 'GREVILLE'
    periodic = boundary_conditions == 'PERIODIC'
    return n_grid_points + int(periodic) - int(bc_greville) * (spline_degree-1)
