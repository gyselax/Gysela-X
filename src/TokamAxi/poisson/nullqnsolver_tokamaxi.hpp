// SPDX-License-Identifier: MIT

#pragma once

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
     * @param[out] grad_elecpot_cov_tor2Dsplit The gradient of the electrostatic potential, distributed in space.
     * @param[out] grad_elecpot_cov_v2Dsplit The gradient of the electrostatic potential, distributed in velocity.
     * @param[in] fdistribu_spv2Dtor2D_v2Dsplit The kinetic distribution functions.
     * @param[in, out] timers An object containing timers.
     */
    void operator()(
            DFieldTor2D const& electrostatic_potential,
            DVectorField<IdxRangeSpTor2DMu, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
                    grad_elecpot_cov_tor2Dsplit,
            DVectorField<IdxRangeSpMuTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
                    grad_elecpot_cov_v2Dsplit,
            DConstFieldSpTor2DV2D const& fdistribu_sptor2Dv2D_tor2Dsplit,
            Timers& timers) const override;
};
