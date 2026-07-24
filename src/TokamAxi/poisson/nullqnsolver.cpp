// SPDX-License-Identifier: MIT

#include "nullqnsolver.hpp"

void NullQNSolver::operator()(
        DFieldTor2D const,
        DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const,
        DConstFieldSpTor2DV2D const&,
        Timers&) const
{
}
