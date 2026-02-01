// SPDX-License-Identifier: MIT
/**
 * @file gradient_tokamaxi.hpp
 * File Describing useful mathematical functions to compute covariant components of the gradient
 */

#pragma once

#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "geometry_tokamaxi.hpp"
#include "ipartial_derivative.hpp"
#include "vector_field.hpp"

class GradientCovTokamAxi
{
private:
    IPartialDerivativeCreator<IdxRangeTor2D, Rho> const& m_creator_partial_derivative_rho;
    IPartialDerivativeCreator<IdxRangeTor2D, Theta> const& m_creator_partial_derivative_theta;

public:
    GradientCovTokamAxi(
            IPartialDerivativeCreator<IdxRangeTor2D, Rho> const& creator_partial_derivative_rho,
            IPartialDerivativeCreator<IdxRangeTor2D, Theta> const&
                    creator_partial_derivative_theta);

    void operator()(
            DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> grad_func_cov,
            DConstFieldTor2D func) const;
};
