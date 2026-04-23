// SPDX-License-Identifier: MIT

#pragma once

#include "geometry_tokamaxi.hpp"
#include "iqnsolver.hpp"

/**
 * @brief A Quasi-Neutrality solver which does nothing.
 * This can potentially be useful when debugging.
 */
class NullQNSolver : public IQNSolver
{
public:
    NullQNSolver() = default;

    ~NullQNSolver() override = default;

    /** @brief A QN Solver which does nothing
     *
     * @param[out] electrostatic_potential The electrostatic potential, the result of the QN solver.
     * @param[out] grad_elecpot_cov The gradient of the electrostatic potential.
     * @param[in]  fdistribu_spv2Dtor2D_v2Dsplit The kinetic distribution functions.
     */
    void operator()(
            DFieldTor2D const electrostatic_potential,
            DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
                    grad_elecpot_cov,
            DConstFieldSpTor2DV2D const& fdistribu_sptor2Dv2D_tor2Dsplit,
            std::unordered_map<std::string, double>& timers) const override;
};
