// SPDX-License-Identifier: MIT

#pragma once

#include "iqnsolver_tokamak.hpp"

/**
 * @brief A Quasi-Neutrality solver which does nothing.
 * This can potentially be useful when debugging.
 */
class NullQNSolverTokamak : public IQNSolverTokamak
{
public:
    NullQNSolverTokamak() = default;

    ~NullQNSolverTokamak() override = default;

    /** @brief A QN Solver which does nothing
     *
     * @param[out] electrostatic_potential The electrostatic potential, the result of the QN solver.
     * @param[out] grad_elecpot_cov_tor2Dsplit The gradient of the electrostatic potential, distributed in space.
     * @param[out] grad_elecpot_cov_v2Dsplit The gradient of the electrostatic potential, distributed in velocity.
     * @param[in] fdistribu_spv2Dtor2D_v2Dsplit The kinetic distribution functions.
     * @param[in, out] timers An object containing timers.
     */
    void operator()(
            DFieldTor3D const& electrostatic_potential,
            DVectorField<IdxRangeSpTor3DMu, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
                    grad_elecpot_cov_tor2Dsplit,
            DVectorField<IdxRangeSpMuTor3D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
                    grad_elecpot_cov_v2Dsplit,
            DConstFieldSpTor3DV2D const& fdistribu_sptor3Dv2D_tor2Dsplit,
            Timers& timers) const override;
};
