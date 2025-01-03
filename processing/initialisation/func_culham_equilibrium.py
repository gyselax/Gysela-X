"""
Created on 2023-11-17

 This python script compute the metric that
 will be read by GYSELA

@author: E. Bourne & P. Donnel 
"""
import numpy as np


# Interpolation
def function_interp(rr, function_vec):
    Nr = len(function_vec)
    dr = 1.0/(Nr-1)
    ri = int(rr/dr)
    if ri == Nr-1:
        return function_vec[ri]
    else:
        m = (function_vec[ri+1] - function_vec[ri]) / dr
        c = function_vec[ri]-m*ri*dr
        return m*rr+c

# Compute dg
def dg(rr, g_loc, zeta_loc, s_loc, dp_loc, beta):
    zeta2 = zeta_loc**2
    return - ((zeta2 / rr) * (2.0 - s_loc ) * g_loc**2 + beta * dp_loc ) / (1.0 + zeta2 * g_loc)


# Used to compute the second derivative of E" (respectively T") knowing E, E' (respectively T, T') as well as the position, the safety factor q and R0
# Notation: c is a constant (3 for E, 8 for T)
#           rr is the radius
#           val (respectively d_val) is the value of the field E or T (respectively its derivative)
#           g_loc (respectively dg_loc) corresponds to g(rr)( respectively dg(rr) )
def double_deriv(rr, c, g_loc, dg_loc, s_loc, val, d_val):

    return c*val/rr**2 - d_val*( (3.0 - 2*s_loc) / rr +  2.0 * dg_loc / g_loc)



def P_loc(rr, R0, E_vec, T_vec, Delta_vec):
    if rr == 0:
        return 0.0
    else:
        return rr**3 / (8.0 * R0**2) - 0.5*rr*function_interp(rr, Delta_vec)/R0 - \
                 0.5*(function_interp(rr, E_vec))**2/rr - (function_interp(rr, T_vec))**2/rr


def dP_loc(rr, R0, E_vec, E_prime_vec, T_vec, T_prime_vec, Delta_vec, Delta_prime_vec):
    if rr == 0:
        return 0.0
    else:
        return 3.0 * rr**2 / (8.0 * R0**2) - 0.5*rr*function_interp(rr, Delta_prime_vec)/R0 - \
                0.5*function_interp(rr, Delta_vec)/R0 - \
                function_interp(rr, E_vec)*function_interp(rr, E_prime_vec)/rr - \
                2.0*function_interp(rr, T_vec)*function_interp(rr, T_prime_vec)/rr + \
                0.5*(function_interp(rr, E_vec)/rr)**2 + (function_interp(rr, T_vec)/rr)**2


# This routine computes the radial functions (E,T, Delta) using a Runge-Kutta of order 4
# from the magnetic axis to the edge of the simulation domain.
# Inputs are the safety factor profile "q_vec", the pressure profile "p_vec",
# the aspect ratio "R0" (all radius functions are normalised to the minor radius a, so that rr = 1, corresponds
# to radius = a in unormalised quantities)
# The other inputs are related to the edge elongation "Ea", and triangularity "Ta". Finally, beta corresponds to
# p0*mu_0/B**2 (warning, we do not put a factor 2 in the definition of beta)
def Compute_radial_profile_metric(q_vec, p_vec, R0, kappa, delta, beta):

    # Numerical parameters
    Nr = len(q_vec)
         
    # Allocation of vecs
    f_vec = np.empty(Nr)
    g_vec = np.empty(Nr)
    Delta_vec = np.empty(Nr)
    Delta_prime_vec = np.empty(Nr)
    E_vec = np.empty(Nr)
    T_vec = np.empty(Nr)
    E_prime_vec = np.empty(Nr)
    T_prime_vec = np.empty(Nr)

    dr = 1.0/Nr
    dr_h = dr * 0.5
    g_vec[0] = 1.0
    E_vec[0] = 0.0
    E_prime_vec[0] = 1.0
    T_vec[0] = 0.0
    T_prime_vec[0] = 0.0
    r_vec = np.empty_like(g_vec)
    r_vec[0] = 0.0
    rr = dr
    r_vec[1] = rr
    g_vec[1] = 1.0
    E_vec[1] = rr
    E_prime_vec[1] = 1.0
    T_vec[1] = rr*rr
    T_prime_vec[1] = 2*rr
    # We use RK4 to compute g(r), E(r), T(r)
    # We make the loop for the radius excpeting the outer point which is treated separately
    for i in range(1,Nr-2):
        # Step 1
        s_1    = rr / q_vec[i] * (q_vec[i+1] - q_vec[i-1]) / (2 * dr)
        dp_1   = (p_vec[i+1] - p_vec[i-1]) / (2 * dr)
        zeta_1 = rr / q_vec[i] / R0
        g_1    = g_vec[i]
        dg_1   = dg(rr, g_1, zeta_1, s_1, dp_1, beta)
        E_1    = E_vec[i]                         
        T_1    = T_vec[i]                                 
        dE_1   = E_prime_vec[i]
        dT_1   = T_prime_vec[i]
        ddE_1  = double_deriv(rr, 3.0, g_1, dg_1, s_1, E_1, dE_1)
        ddT_1  = double_deriv(rr, 8.0, g_1, dg_1, s_1, T_1, dT_1)
        # Step 2
        r2     = rr + dr_h
        s_2    = r2 / function_interp(r2, q_vec) * (q_vec[i+1] - q_vec[i]) / dr
        dp_2   = (p_vec[i+1] - p_vec[i]) / dr
        zeta_2 = r2 / function_interp(r2, q_vec) / R0
        g_2    = g_vec[i] + dr_h * dg_1
        dg_2   = dg(r2, g_2, zeta_2, s_2, dp_2, beta)
        E_2    = E_vec[i] + dE_1 * dr_h
        T_2    = T_vec[i] + dT_1 * dr_h
        dE_2   = E_prime_vec[i] + ddE_1 * dr_h
        dT_2   = T_prime_vec[i] + ddT_1 * dr_h
        ddE_2  = double_deriv(r2, 3.0, g_2, dg_2, s_2, E_2, dE_2)
        ddT_2  = double_deriv(r2, 8.0, g_2, dg_2, s_2, T_2, dT_2)
        # Step 3
        g_3   = g_vec[i] + dr_h * dg_2
        dg_3  = dg(r2, g_3, zeta_2, s_2, dp_2, beta)
        E_3   = E_vec[i] + dE_2 * dr_h
        T_3   = T_vec[i] + dT_2 * dr_h
        dE_3  = E_prime_vec[i] + ddE_2 * dr_h
        dT_3  = T_prime_vec[i] + ddT_2 * dr_h
        ddE_3 = double_deriv(r2, 3.0, g_3, dg_3, s_2, E_3, dE_3)
        ddT_3 = double_deriv(r2, 8.0, g_3, dg_3, s_2, T_3, dT_3)
        # Step 4
        rr     = rr + dr
        s_4    = rr / q_vec[i+1] * (q_vec[i+2] - q_vec[i]) / (2 * dr)
        dp_4   = (p_vec[i+2] - p_vec[i]) / (2 * dr)
        zeta_4 = rr / function_interp(rr, q_vec) / R0
        g_4    = g_vec[i] + dr * dg_3
        dg_4   = dg(rr, g_4, zeta_4, s_4, dp_4, beta)
        E_4    = E_vec[i] + dE_3 * dr
        T_4    = T_vec[i] + dT_3 * dr
        dE_4   = E_prime_vec[i] + ddE_3 * dr
        dT_4   = T_prime_vec[i] + ddT_3 * dr
        ddE_4  = double_deriv(rr, 3.0, g_4, dg_4, s_4, E_4, dE_4)
        ddT_4  = double_deriv(rr, 8.0, g_4, dg_4, s_4, T_4, dT_4)
        # Final step: summing    
        g_vec[i+1] = g_vec[i] + dr * (dg_1 + 2*dg_2 + 2*dg_3 + dg_4) / 6.0
        E_vec[i+1] = E_vec[i] + dr * (dE_1 + 2*dE_2 + 2*dE_3 + dE_4) / 6.0
        T_vec[i+1] = T_vec[i] + dr * (dT_1 + 2*dT_2 + 2*dT_3 + dT_4) / 6.0
        E_prime_vec[i+1] = E_prime_vec[i] + dr * (ddE_1 + 2*ddE_2 + 2*ddE_3 + ddE_4) / 6.0
        T_prime_vec[i+1] = T_prime_vec[i] + dr * (ddT_1 + 2*ddT_2 + 2*ddT_3 + ddT_4) / 6.0
        r_vec[i+1] = rr

    # We treat the last point separately to avoid going out of the range for p_vec & q_vec in step 4 of the RK4
    # Step 1
    i = Nr -2
    s_1    = rr / q_vec[i] * (q_vec[i+1] - q_vec[i-1]) / (2 * dr)
    dp_1   = (p_vec[i+1] - p_vec[i-1]) / (2 * dr)
    zeta_1 = rr / q_vec[i] / R0
    g_1    = g_vec[i]
    dg_1   = dg(rr, g_1, zeta_1, s_1, dp_1, beta)
    E_1    = E_vec[i]                         
    T_1    = T_vec[i]                                 
    dE_1   = E_prime_vec[i]
    dT_1   = T_prime_vec[i]
    ddE_1  = double_deriv(rr, 3.0, g_1, dg_1, s_1, E_1, dE_1)
    ddT_1  = double_deriv(rr, 8.0, g_1, dg_1, s_1, T_1, dT_1)
    # Step 2
    r2     = rr + dr_h
    s_2    = r2 / function_interp(r2, q_vec) * (q_vec[i+1] - q_vec[i]) / dr
    dp_2   = (p_vec[i+1] - p_vec[i]) / dr
    zeta_2 = r2 / function_interp(r2, q_vec) / R0
    g_2    = g_vec[i] + dr_h * dg_1
    dg_2   = dg(r2, g_2, zeta_2, s_2, dp_2, beta)
    E_2    = E_vec[i] + dE_1 * dr_h
    T_2    = T_vec[i] + dT_1 * dr_h
    dE_2   = E_prime_vec[i] + ddE_1 * dr_h
    dT_2   = T_prime_vec[i] + ddT_1 * dr_h
    ddE_2  = double_deriv(r2, 3.0, g_2, dg_2, s_2, E_2, dE_2)
    ddT_2  = double_deriv(r2, 8.0, g_2, dg_2, s_2, T_2, dT_2)
    # Step 3
    g_3   = g_vec[i] + dr_h * dg_2
    dg_3  = dg(r2, g_3, zeta_2, s_2, dp_2, beta)
    E_3   = E_vec[i] + dE_2 * dr_h
    T_3   = T_vec[i] + dT_2 * dr_h
    dE_3  = E_prime_vec[i] + ddE_2 * dr_h
    dT_3  = T_prime_vec[i] + ddT_2 * dr_h
    ddE_3 = double_deriv(r2, 3.0, g_3, dg_3, s_2, E_3, dE_3)
    ddT_3 = double_deriv(r2, 8.0, g_3, dg_3, s_2, T_3, dT_3)
    # Step 4 (warning, we use first order finite differences to compute s_4, dp_4
    rr     = rr + dr
    s_4    = rr / q_vec[i+1] * (q_vec[i+1] - q_vec[i]) / dr
    dp_4   = (p_vec[i+1] - p_vec[i]) / dr
    zeta_4 = rr / function_interp(rr, q_vec) / R0
    g_4    = g_vec[i] + dr * dg_3
    dg_4   = dg(rr, g_4, zeta_4, s_4, dp_4, beta)
    E_4    = E_vec[i] + dE_3 * dr
    T_4    = T_vec[i] + dT_3 * dr
    dE_4   = E_prime_vec[i] + ddE_3 * dr
    dT_4   = T_prime_vec[i] + ddT_3 * dr
    ddE_4  = double_deriv(rr, 3.0, g_4, dg_4, s_4, E_4, dE_4)
    ddT_4  = double_deriv(rr, 8.0, g_4, dg_4, s_4, T_4, dT_4)
    # Final step: summing    
    g_vec[i+1] = g_vec[i] + dr * (dg_1 + 2*dg_2 + 2*dg_3 + dg_4) / 6.0
    E_vec[i+1] = E_vec[i] + dr * (dE_1 + 2*dE_2 + 2*dE_3 + dE_4) / 6.0
    T_vec[i+1] = T_vec[i] + dr * (dT_1 + 2*dT_2 + 2*dT_3 + dT_4) / 6.0
    E_prime_vec[i+1] = E_prime_vec[i] + dr * (ddE_1 + 2*ddE_2 + 2*ddE_3 + ddE_4) / 6.0
    T_prime_vec[i+1] = T_prime_vec[i] + dr * (ddT_1 + 2*ddT_2 + 2*ddT_3 + ddT_4) / 6.0
    r_vec[i+1] = rr

    # We renormalize E(r) and T(r)
    Ea = (kappa - 1.0) / ( kappa + 1.0)
    Ta = delta / 4.0
    current_Ea = function_interp(1.0, E_vec)
    current_Ta = function_interp(1.0, T_vec)
    E_vec = E_vec * Ea / current_Ea
    T_vec = T_vec * Ta / current_Ta
    E_prime_vec = E_prime_vec * Ea / current_Ea
    T_prime_vec = T_prime_vec * Ta / current_Ta


    # Compute the Shafranov shift
    Delta_prime_vec[0] = 0.0
    Delta_vec[0] = 0.0
    f_vec[0] = 0.0
    integral = 0.0
    for ir in range(1,Nr):
        r_loc = r_vec[ir]                         
        f_loc = r_loc * function_interp(r_loc, g_vec) / R0 / function_interp(r_loc, q_vec)
        f_vec[ir] = f_loc

        integral += dr * r_loc * f_loc**2 - 2.0 * r_loc**2 * beta * (p_vec[ir] - p_vec[ir-1])
        Delta_prime_vec[ir] = -integral / (R0 * r_loc * f_loc**2)
        Delta_vec[ir] = Delta_vec[ir-1] + dr*0.5*(Delta_prime_vec[ir-1]+Delta_prime_vec[ir])

                                 
    # We chose \Delta(a) = 0                             
    current_Delta_a = function_interp(1.0, Delta_vec)
    Delta_vec[:] -= current_Delta_a

    return f_vec, g_vec, Delta_vec, Delta_prime_vec, E_vec, T_vec, E_prime_vec, T_prime_vec


# Horizontal coordinate R
def R(rr, theta, R0, E_vec, T_vec, Delta_vec):
    return R0 + function_interp(rr, Delta_vec) + \
        (rr - function_interp(rr, E_vec) - P_loc(rr, R0, E_vec, T_vec, Delta_vec)) * np.cos(theta) + \
        function_interp(rr, T_vec) * np.cos(2.0*theta) 


# Vertical coordinate Z
def Z(rr, theta, R0, E_vec, T_vec, Delta_vec):
    return (rr + function_interp(rr, E_vec) - P_loc(rr, R0, E_vec, T_vec, Delta_vec)) * \
        np.sin(theta) - function_interp(rr, T_vec) * np.sin(2.0*theta) 


# Compute \partial_r R
def partial_r_of_R(rr, theta, R0, E_vec, E_prime_vec, T_vec, T_prime_vec, Delta_vec, Delta_prime_vec):
    return function_interp(rr, Delta_prime_vec) + \
        (1.0 - function_interp(rr, E_prime_vec) - \
        dP_loc(rr, R0, E_vec, E_prime_vec, T_vec, T_prime_vec, Delta_vec, Delta_prime_vec)) * np.cos(theta) + \
        function_interp(rr, T_prime_vec) * np.cos(2*theta)


# Compute \partial_r Z
def partial_r_of_Z(rr, theta, R0, E_vec, E_prime_vec, T_vec, T_prime_vec, Delta_vec, Delta_prime_vec):
    return (1.0 + function_interp(rr, E_prime_vec) - \
        dP_loc(rr, R0, E_vec, E_prime_vec, T_vec, T_prime_vec, Delta_vec, Delta_prime_vec)) * np.sin(theta) - \
        function_interp(rr, T_prime_vec) * np.sin(2*theta)

                                 
# Compute \partial_theta R
def partial_theta_of_R(rr, theta, R0, E_vec, T_vec, Delta_vec):
    return (- rr + function_interp(rr, E_vec) + P_loc(rr, R0, E_vec, T_vec, Delta_vec)) * np.sin(theta) - \
        2.0 * function_interp(rr, T_vec) * np.sin(2*theta)


# Compute \partial_theta Z
def partial_theta_of_Z(rr, theta, R0, E_vec, T_vec, Delta_vec):
    return (rr + function_interp(rr, E_vec) - P_loc(rr, R0, E_vec, T_vec, Delta_vec)) * np.cos(theta) - \
        2.0 * function_interp(rr, T_vec) * np.cos(2*theta)

# Compute the covariant matrix coefficients (in the poloidal plan)
def covariant_coefficients(rr, theta, R0, E_vec, E_prime_vec, T_vec, T_prime_vec, Delta_vec, Delta_prime_vec):

    dr_R = partial_r_of_R(rr, theta, R0, E_vec, E_prime_vec, T_vec, T_prime_vec, Delta_vec, Delta_prime_vec)
    dr_Z = partial_r_of_Z(rr, theta, R0, E_vec, E_prime_vec, T_vec, T_prime_vec, Delta_vec, Delta_prime_vec)
    dtheta_R = partial_theta_of_R(rr, theta, R0, E_vec, T_vec, Delta_vec)
    dtheta_Z = partial_theta_of_Z(rr, theta, R0, E_vec, T_vec, Delta_vec)

    g_rr = dr_R**2 + dr_Z**2
    g_rtheta = dr_R*dtheta_R + dr_Z*dtheta_Z
    g_thetatheta = dtheta_R**2 + dtheta_Z**2

    return g_rr, g_rtheta, g_thetatheta


# Compute the contravariant matrix coefficients (in the poloidal plan)
def contravariant_coefficients(rr, theta, R0, E_vec, E_prime_vec, T_vec, T_prime_vec, Delta_vec, Delta_prime_vec):

    # To avoid difficulties (Jacobian=0), we slightly modify the radius
    if (rr == 0.0):
        rr = 0.0000001

    dr_R = partial_r_of_R(rr, theta, R0, E_vec, E_prime_vec, T_vec, T_prime_vec, Delta_vec, Delta_prime_vec)
    dr_Z = partial_r_of_Z(rr, theta, R0, E_vec, E_prime_vec, T_vec, T_prime_vec, Delta_vec, Delta_prime_vec)
    dtheta_R = partial_theta_of_R(rr, theta, R0, E_vec, T_vec, Delta_vec)
    dtheta_Z = partial_theta_of_Z(rr, theta, R0, E_vec, T_vec, Delta_vec)

    J2 = (dr_R*dtheta_Z - dr_Z*dtheta_R)**2

    g_rr = (dtheta_Z**2 + dtheta_R**2) / J2
    g_thetatheta = (dr_R**2 + dr_Z**2 ) / J2
    g_rtheta = - (dr_R*dtheta_R + dr_Z*dtheta_Z) / J2

    return g_rr, g_rtheta, g_thetatheta


# Compute the norm of a vector A
# Inputs contravariant components of vec_A & covariant metric
# Output: A_norm = \sqrt{ \sum_{i=0:2,j=0:2} A^i *A^j * g_ij }
def compute_norm_atpoint(contra_vecA, co_metric):

    # Ensure contra_vecA is a numpy array
    contra_vecA = np.array(contra_vecA)
    
    # Compute the squared norm using matrix multiplication
    Anorm_squared = contra_vecA @ co_metric @ contra_vecA
    
    # Take the square root to get the norm
    Anorm_atpoint = np.sqrt(Anorm_squared)

    return Anorm_atpoint


# Compute the norm of a vector A
# Inputs contravariant components of vec_A & covariant metric
# Output: A_norm = \sqrt{ \sum_{i=0:2,j=0:2} A^i *A^j * g_ij }
def compute_norm_novecto(contra_vecA, co_metric):

    shape_co_metric = np.shape(co_metric)
    nb_dims = len(shape_co_metric)-2
    nb_grid_tor3 = shape_co_metric[-1] if nb_dims > 2 else 1
    shape_Anorm = shape_co_metric[2:]
    Anorm = np.zeros(shape_Anorm, dtype=float)
    for ir in range(shape_Anorm[0]):
        for itheta in range(shape_Anorm[1]):
            for iphi in range(nb_grid_tor3):
                indices = (ir, itheta, iphi) if nb_grid_tor3>1 else (ir, itheta)
                co_metric_ijk = co_metric[:, :, *indices]
                Anorm[indices] = compute_norm_atpoint(contra_vecA[:, *indices], co_metric_ijk)

    return Anorm


def compute_norm(contra_vecA, co_metric):
    # Ensure inputs are numpy arrays
    contra_vecA = np.array(contra_vecA)
    co_metric = np.array(co_metric)

    # Compute the squared norm using einsum for vectorized matrix multiplication
    Anorm_squared = np.einsum('i...,ij...,j...->...', contra_vecA, co_metric, contra_vecA)
    
    # Compute the norm by taking the square root
    Anorm = np.sqrt(Anorm_squared)

    return Anorm


# Computation of the magnetic field in a Culham configuration, i.e:
#    vec_B = B0*R0*(f(r) gradphi x gradr + g(r) gradphi)
#  Therefore, the contravariant coordinates of the magnetic field are given by:
#    - B.gradr = 0
#    - B.gradtheta = B0*R0*f(r)*gradphi x gradr.gradtheta
#    - B.gradphi =  B0*R0*g(r)*gradphi.gradphi
#  Rk: J is the jacobian of the metric tensor {g_ij},
#      i.e J^{-1}=gradphi x gradr.gradtheta
def compute_magnetic_field_contra_novecto(R0, f_func, g_func, contra_metric):

    # Ensure f_loc and g_loc are a numpy array
    f_func = np.array(f_func)
    g_func = np.array(g_func)

    shape_contra_metric = np.shape(contra_metric)
    nb_dims = len(shape_contra_metric)-2
    nb_grid_tor3 = shape_contra_metric[-1] if nb_dims > 2 else 1
    shape_B_contra = shape_contra_metric[1:]
    B_contra = np.zeros(shape_B_contra, dtype=float)

    for ir in range(shape_B_contra[1]):
        for itheta in range(shape_B_contra[2]):
            for iphi in range(nb_grid_tor3):
                indices = (ir, itheta, iphi) if nb_grid_tor3>1 else (ir, itheta)
                Jacobian = 1.0/np.sqrt(np.linalg.det(contra_metric[:, :, *indices]))
                B_contra[1, *indices] = R0 * f_func[ir] / Jacobian
                gradphi2 = contra_metric[2, 2, *indices]
                B_contra[2, *indices] = R0 * g_func[ir] * gradphi2

    return B_contra


# Computation of the magnetic field in a Culham configuration, i.e:
#    vec_B = B0*R0*(f(r) gradphi x gradr + g(r) gradphi)
#  Therefore, the contravariant coordinates of the magnetic field are given by:
#    - B.gradr = 0
#    - B.gradtheta = B0*R0*f(r)*gradphi x gradr.gradtheta
#    - B.gradphi =  B0*R0*g(r)*gradphi.gradphi
#  Rk: J is the jacobian of the metric tensor {g_ij},
#      i.e J^{-1}=gradphi x gradr.gradtheta
def compute_magnetic_field_contra(R0, f_func, g_func, contra_metric):

    # Ensure f_func and g_func are numpy arrays
    f_func = np.array(f_func)
    g_func = np.array(g_func)

    # Get dimensions
    shape_contra_metric = np.shape(contra_metric)
    print("shape_contra_metric=",shape_contra_metric)
    nb_dims = len(shape_contra_metric) - 2
    nb_grid_tor3 = shape_contra_metric[-1] if nb_dims > 2 else 1

    # Initialize B_contra
    shape_B_contra = shape_contra_metric[1:]
    B_contra = np.zeros(shape_B_contra, dtype=float)

    # Compute B_contra (by using vectorized operations)
    if nb_grid_tor3 > 1:
        Jacobian = 1.0 / np.sqrt(np.linalg.det(contra_metric.transpose(2, 3, 4, 0, 1)))
        gradphi2 = contra_metric[2, 2]
        B_contra[1] = R0 * f_func[:, None, None] / Jacobian
        B_contra[2] = R0 * g_func[:, None, None] * gradphi2
    else:
        Jacobian = 1.0 / np.sqrt(np.linalg.det(contra_metric.transpose(2, 3, 0, 1)))
        gradphi2 = contra_metric[2, 2]
        B_contra[1] = R0 * f_func[:, None] / Jacobian
        B_contra[2] = R0 * g_func[:, None] * gradphi2

    return B_contra

