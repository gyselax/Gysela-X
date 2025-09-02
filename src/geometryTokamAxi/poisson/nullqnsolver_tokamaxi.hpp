// SPDX-License-Identifier: MIT

#pragma once

#include "geometry.hpp"
#include "iqnsolver_tokamaxi.hpp"

/**
 * @brief A Quasi-Neutrality solver which does nothing.
 * This can potentially be useful when debugging.
 */
class NullQNSolverTokamAxi : public IQNSolverTokamAxi
{
public:
    NullQNSolverTokamAxi() = default;

    ~NullQNSolverTokamAxi() override = default;

    /** @brief A QN Solver which does nothing
     *
     * @param[out] electrostatic_potential The electrostatic potential, the result of the QN solver.
     * @param[out] grad_elecpot_cov The gradient of the electrostatic potential.
     * @param[in]  fdistribu_spv2Dtor2D_v2Dsplit The kinetic distribution functions.
     */
    void operator()(
            DFieldTor2D electrostatic_potential,
            DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
                    grad_elecpot_cov,
            DConstFieldSpV2DTor2D fdistribu_spv2Dtor2D_v2Dsplit) const override;
};
