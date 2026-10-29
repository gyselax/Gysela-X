// SPDX-License-Identifier: MIT

#pragma once

#include <unordered_map>

#include "geometry_tokamak.hpp"
#include "timers.hpp"

/**
 * @brief An abstract class for solving a Vlasov equation.
 */
class IVlasovSolverTokamak
{
public:
    using DVectorConstFieldSpMuTor3D_cov = VectorConstField<
            double,
            IdxRangeSpMuTor3D,
            VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>;
    using DVectorConstFieldSpTor3DMu_cov = VectorConstField<
            double,
            IdxRangeSpTor3DMu,
            VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>;

    virtual ~IVlasovSolverTokamak() = default;

    /**
     * @brief Solves a Vlasov equation on a timestep dt.
     * 
     * @param[in, out] fdistribu_sptor3Dv2D_tor3Dsplit value of the distribution function distributed in tor3D direction.
     * @param[in, out] fdistribu_buffer_sptv2Dtor3D_v2Dsplit buffer used to temporary store the distribution function distributed in v2D direction.
     * @param[in] grad_gyroPhi_cov_tor3Dsplit The gradient of the gyroaveraged electrostatic potential, distributed in space.
     * @param[in] grad_gyroPhi_cov_v2Dsplit The gradient of the gyroaveraged electrostatic potential, distributed in velocity.
     * @param[in] dt The timestep.
     * @param[in, out] timers An object containing timers.
     * 
     * @return The distribution function after solving the Vlasov equation.
     */
    virtual void operator()(
            DFieldSpTor3DV2D const fdistribu_sptor3Dv2D_tor3Dsplit,
            DFieldSpV2DTor3D const fdistribu_buffer_spv2Dtor3D_v2Dsplit,
            DVectorConstFieldSpTor3DMu_cov const grad_gyroPhi_cov_tor3Dsplit,
            DVectorConstFieldSpMuTor3D_cov const grad_gyroPhi_cov_v2Dsplit,
            double dt,
            Timers& timers) const = 0;
};
