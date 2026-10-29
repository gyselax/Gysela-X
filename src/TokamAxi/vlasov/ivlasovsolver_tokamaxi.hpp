// SPDX-License-Identifier: MIT

#pragma once

#include <unordered_map>

#include "geometry_tokamaxi.hpp"
#include "timers.hpp"

/**
 * @brief An abstract class for solving a Vlasov equation.
 */
class IVlasovSolverTokamAxi
{
public:
    using DVectorConstFieldSpMuTor2D_cov = VectorConstField<
            double,
            IdxRangeSpMuTor2D,
            VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>;
    using DVectorConstFieldSpTor2DMu_cov = VectorConstField<
            double,
            IdxRangeSpTor2DMu,
            VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>;

    virtual ~IVlasovSolverTokamAxi() = default;

    /**
     * @brief Solves a Vlasov equation on a timestep dt.
     * 
     * @param[in, out] fdistribu_sptor2Dv2D_tor2Dsplit value of the distribution function distributed in tor2D direction.
     * @param[in, out] fdistribu_buffer_sptv2Dtor2D_v2Dsplit buffer used to temporary store the distribution function distributed in v2D direction.
     * @param[in] grad_gyroPhi_cov_tor2Dsplit The gradient of the gyroaveraged electrostatic potential, distributed in space.
     * @param[in] grad_gyroPhi_cov_v2Dsplit The gradient of the gyroaveraged electrostatic potential, distributed in velocity.
     * @param[in] dt The timestep.
     * @param[in, out] timers An object containing timers.
     * 
     * @return The distribution function after solving the Vlasov equation.
     */
    virtual void operator()(
            DFieldSpTor2DV2D const fdistribu_sptor2Dv2D_tor2Dsplit,
            DFieldSpV2DTor2D const fdistribu_buffer_spv2Dtor2D_v2Dsplit,
            DVectorConstFieldSpTor2DMu_cov const grad_gyroPhi_cov_tor2Dsplit,
            DVectorConstFieldSpMuTor2D_cov const grad_gyroPhi_cov_v2Dsplit,
            double dt,
            Timers& timers) const = 0;
};
