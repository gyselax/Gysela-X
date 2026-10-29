// SPDX-License-Identifier: MIT

#include "nullqnsolver_tokamak.hpp"

void NullQNSolverTokamak::operator()(
        DFieldTor3D const&,
        DVectorField<IdxRangeSpTor3DMu, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&,
        DVectorField<IdxRangeSpMuTor3D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&,
        DConstFieldSpTor3DV2D const&,
        Timers&) const
{
}
