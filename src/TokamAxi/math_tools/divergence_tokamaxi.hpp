// SPDX-License-Identifier: MIT
/**
 * @brief Compute the divergence of a vector field in toroidal coordinates
 * (axisymmetric case).
 */

#pragma once

#include "geometry_tokamaxi.hpp"
#include "gradient_creator.hpp"
#include "ipartial_derivative.hpp"

class DivergenceContravariantTokamAxi
{
private:
    IPartialDerivativeCreator<IdxRangeTor2D, Rho> const& m_creator_partial_derivative_rho;
    IPartialDerivativeCreator<IdxRangeTor2D, Theta> const& m_creator_partial_derivative_theta;
    DConstFieldTor2D m_jacobian;

public:
    DivergenceContravariantTokamAxi(
            IPartialDerivativeCreator<IdxRangeTor2D, Rho> const& creator_partial_derivative_rho,
            IPartialDerivativeCreator<IdxRangeTor2D, Theta> const& creator_partial_derivative_theta,
            DConstFieldTor2D jacobian);

    void operator()(
            DFieldTor2D div_func,
            DVectorConstField<IdxRangeTor2D, VectorIndexSet<Rho, Theta, Phi>> const& vec_contra)
            const;
};
