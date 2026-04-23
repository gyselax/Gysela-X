// SPDX-License-Identifier: MIT

#pragma once

#include <unordered_map>

#include "geometry_tokamaxi.hpp"

/**
 * @brief An abstract class for solving a Vlasov equation.
 */
class IVlasovSolver
{
public:
    using DVectorConstFieldTor2D_cov
            = VectorConstField<double, IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>;

    virtual ~IVlasovSolver() = default;

    /**
     * @brief Solves a Vlasov equation on a timestep dt.
     * 
     * @param[in, out] fdistribu_sptor2Dv2D_tor2Dsplit value of the distribution function distributed in tor2D direction.
     * @param[in] fdistribu_buffer_sptv2Dtor2D_v2Dsplit buffer used to temporary store the distribution function distributed in v2D direction.
     * @param[in] electrostatic_potential The electrostatic potential.
     * @param[in] gradPhi_cov The covariant component of the derivative of the electrostatic potential
     * @param[in] dt The timestep. 
     *
     * @return The distribution function after solving the Vlasov equation.
     */
    virtual void operator()(
            DFieldSpTor2DV2D const fdistribu_sptor2Dv2D_tor2Dsplit,
            DFieldSpV2DTor2D const fdistribu_buffer_spv2Dtor2D_v2Dsplit,
            DConstFieldTor2D const electrostatic_potential,
            DVectorConstFieldTor2D_cov const gradPhi_cov,
            double dt,
            std::unordered_map<std::string, double>& timers) const = 0;
};
