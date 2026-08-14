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
class IQNSolver
{
public:
    virtual ~IQNSolver() = default;

    /**
     * The operator which solves the equation using the method described by the class.
     *
     * @param[out] electrostatic_potential The electrostatic potential, the result of the QN solver.
     * @param[out] grad_elecpot_cov The gradient of the electrostatic potential.
     * @param[in]  fdistribu_sptor2Dv2D_tor2Dsplit The kinetic distribution functions, distributed in space.
     * @param[in, out] timers An object containing timers.
     */
    virtual void operator()(
            DFieldTor2D electrostatic_potential,
            DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
                    grad_elecpot_cov,
            DConstFieldSpTor2DV2D const& fdistribu_sptor2Dv2D_tor2Dsplit,
            Timers& timers) const = 0;
};
