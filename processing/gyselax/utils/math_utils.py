import sys

import numpy as np

__all__ = ("get_greville_points", "get_n_break_points")


def get_greville_points(breaks, boundary_conditions, spline_degree=3, *, upper_boundary_condition=None):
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
    spline_degree : int
        The degree of the splines.
    upper_boundary_condition : str
        The boundary condition on the upper bound. If not provided then the same
        boundary conditions are used on the upper and lower bound. If provided then
        the lower boundary condition is provided by boundary_conditions.

    Returns
    -------
    np.array
        An array containing the interpolation points.
    """
    if upper_boundary_condition is None:
        upper_boundary_condition = boundary_conditions

    assert boundary_conditions in ("PERIODIC", "GREVILLE", "HERMITE")
    assert upper_boundary_condition in ("PERIODIC", "GREVILLE", "HERMITE")

    length = breaks[-1] - breaks[0]

    if boundary_conditions == "GREVILLE":
        knots = [breaks[0]] * spline_degree
    else:
        knots = list(breaks[-spline_degree - 1 : -1] - length)

    knots += list(breaks)

    if upper_boundary_condition == "GREVILLE":
        knots += [breaks[-1]] * spline_degree
    else:
        knots += list(breaks[1 : spline_degree + 1] + length)

    # Calculate the moving average
    greville_pts = np.convolve(knots[1:-1], np.ones(spline_degree), "valid") / spline_degree

    if boundary_conditions == "PERIODIC":
        idx = np.searchsorted(greville_pts, breaks[0])
        if abs(greville_pts[idx] - breaks[0]) > spline_degree * sys.float_info.epsilon:
            idx += 1
        greville_pts = greville_pts[idx : idx + len(breaks) - 1]
        greville_pts = ((greville_pts - breaks[0]) % (length)) + breaks[0]
        greville_pts = np.sort(greville_pts)

    if boundary_conditions == "HERMITE":
        n_bcs = (spline_degree - 1) // 2
        greville_pts = greville_pts[n_bcs:]

    if upper_boundary_condition == "HERMITE":
        n_bcs = (spline_degree - 1) // 2
        greville_pts = greville_pts[:-n_bcs]

    return greville_pts


def get_n_break_points(
    n_grid_points: int, boundary_conditions: str, spline_degree: int = 3, *, upper_boundary_condition=None
):
    """
    Calculate the number of break points required in order to have the requested
    number of grid points given the requested boundary conditions and spline
    degree.
    """
    if upper_boundary_condition is None:
        upper_boundary_condition = boundary_conditions

    assert boundary_conditions in ("PERIODIC", "GREVILLE", "HERMITE")
    assert upper_boundary_condition in ("PERIODIC", "GREVILLE", "HERMITE")
    periodic = boundary_conditions == "PERIODIC"
    if periodic:
        return n_grid_points + 1
    else:
        bc_l_hermite = boundary_conditions == "HERMITE"
        bc_u_hermite = upper_boundary_condition == "HERMITE"
        n_hermite_bcs = (spline_degree - 1) // 2
        return n_grid_points + int(bc_l_hermite) * n_hermite_bcs + int(bc_u_hermite) * n_hermite_bcs - spline_degree + 1
