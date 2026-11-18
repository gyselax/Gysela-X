"""Mapping between Fortran 90 (F90) and C++ simulation variables."""

# Variables in init_state/mesh5d_r000.h5
rg = "tor1"
thetag = "tor2"
phig = "tor3"
vparg = "vpar"
mug = "mu"

# Variables in init_state/magnet_config_r000.h5
R = "R_coord"
Z = "Z_coord"
B = "B_norm"
B_gradr = "B_tor1_contra"
B_gradtheta = "B_tor2_contra"
B_gradphi = "B_tor3_contra"
g11 = "CovariantMetricTensor_11"
g12 = "CovariantMetricTensor_12"
g13 = "CovariantMetricTensor_13"
g21 = "CovariantMetricTensor_21"
g22 = "CovariantMetricTensor_22"
g23 = "CovariantMetricTensor_23"
g31 = "CovariantMetricTensor_31"
g32 = "CovariantMetricTensor_32"
g33 = "CovariantMetricTensor_33"
gradx1gradx1 = "ContravariantMetricTensor_11"
gradx1gradx2 = "ContravariantMetricTensor_12"
gradx1gradx3 = "ContravariantMetricTensor_13"
gradx2gradx1 = "ContravariantMetricTensor_21"
gradx2gradx2 = "ContravariantMetricTensor_22"
gradx2gradx3 = "ContravariantMetricTensor_23"
gradx3gradx1 = "ContravariantMetricTensor_31"
gradx3gradx2 = "ContravariantMetricTensor_32"
gradx3gradx3 = "ContravariantMetricTensor_33"

safety_factor = "safety_factor_tor1"

# Fortran variables with no equivalence in C++ until now
# --> Variables that could be interesting to save in C++
# - jacob_space              Dataset {65, 64}
# - mu0J_gradphi             Dataset {65, 64}
# - mu0J_gradr               Dataset {65, 64}
# - mu0J_gradtheta           Dataset {65, 64}
# - mu0J_phi                 Dataset {65, 64}
# - mu0J_r                   Dataset {65, 64}
# - mu0J_theta               Dataset {65, 64}

# --> Variables not useful in C++
# - Bphi                     Dataset {65, 64}
# - Br                       Dataset {65, 64}
# - Btheta                   Dataset {65, 64}
# - Delta_r                  Dataset {64}
# - Deltaprime_r             Dataset {64}
# - E_r                      Dataset {64}
# - Eprime_r                 Dataset {64}
# - Pfunc_r                  Dataset {64}
# - Pfuncprime_r             Dataset {64}
# - T_r                      Dataset {64}
# - Tprime_r                 Dataset {64}
# - betap_r                  Dataset {64}
# - dBdr                     Dataset {65, 64}
# - dBdtheta                 Dataset {65, 64}
# - ffunc_r                  Dataset {64}
# - ffuncprime_r             Dataset {64}
# - gfunc_r                  Dataset {64}
# - gfuncprime_r             Dataset {64}
# - intdtheta_Js             Dataset {64}
# - intdthetadphi_Js         Dataset {64}
# - li_r                     Dataset {64}
# - pressterm_prime_r        Dataset {64}
# - pressterm_r              Dataset {64}
# - psi                      Dataset {64}
# - shear                    Dataset {64}

# C++ variables with no equivalence in Fortran
# - R0                       Dataset {SCALAR}
# - parallel_momentum_init   Dataset {2, 32, 64}
# - beta                     Dataset {SCALAR}
# - charges                  Dataset {2}
# - current_tor1             Dataset {32}
# - dPsidr_tor1              Dataset {32}
# - delta                    Dataset {SCALAR}
# - density_init             Dataset {2, 32, 64}
# - kappa                    Dataset {SCALAR}
# - masses                   Dataset {2}
# - metric1                  Dataset {3}
# - metric2                  Dataset {3}
# - pressure_tor1            Dataset {32}
# - temperature_init         Dataset {2, 32, 64}

# -- Variables maybe not useful even in C++
# - Ns_min                   Dataset {2}
# - Ts_min                   Dataset {2}
# - q0                       Dataset {SCALAR}
# - qa                       Dataset {SCALAR}
# - species                  Dataset {2}

# --> Variables not useful in Fortran
# - breakpoints_mu           Dataset {65}
# - breakpoints_tor1         Dataset {30}
# - breakpoints_tor2         Dataset {65}
# - breakpoints_vpar         Dataset {129}
