// SPDX-License-Identifier: MIT

#pragma once

#include <ddc/ddc.hpp>

#include "ddc_aliases.hpp"
#include "geometry_tokamaxi.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "timers.hpp"

/**
 * @brief An abstract class that allows to solve the Quasi-Neutrality equation
 *
 */
class IQNSolverTokamAxi
{
public:
    virtual ~IQNSolverTokamAxi() = default;

    /**
     * The operator which solves the equation using the method described by the class.
     *
     * @param[out] electrostatic_potential The electrostatic potential, the result of the QN solver.
     * @param[out] grad_elecpot_cov_tor2Dsplit The gradient of the electrostatic potential, distributed in space.
     * @param[out] grad_elecpot_cov_v2Dsplit The gradient of the electrostatic potential, distributed in velocity.
     * @param[in] fdistribu_sptor2Dv2D_tor2Dsplit The kinetic distribution functions, distributed in space.
     * @param[in, out] timers An object containing timers.
     */
    virtual void operator()(
            DFieldTor2D const& electrostatic_potential,
            DVectorField<IdxRangeSpTor2DMu, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
                    grad_elecpot_cov_tor2Dsplit,
            DVectorField<IdxRangeSpMuTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
                    grad_elecpot_cov_v2Dsplit,
            DConstFieldSpTor2DV2D const& fdistribu_sptor2Dv2D_tor2Dsplit,
            Timers& timers) const = 0;
};
