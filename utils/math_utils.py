import numpy as np
import sys

def get_greville_points(breaks, boundary_conditions, spline_degree = 3):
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


    return greville_pts

def get_n_break_points(n_grid_points : int, boundary_conditions : str):
    assert boundary_conditions in ('PERIODIC', 'GREVILLE', 'HERMITE')
    bc_greville = boundary_conditions == 'GREVILLE'
    periodic = boundary_conditions == 'PERIODIC'
    return n_grid_points + int(periodic) - int(bc_greville) * (spline_degree-1)
