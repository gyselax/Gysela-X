// SPDX-License-Identifier: MIT
/**
 * @file gradient_tokamaxi.cpp
 * File Describing useful mathematical functions to compute covariant components of the gradient
 */


#include "gradient_tokamaxi.hpp"


GradientCovTokamAxi::GradientCovTokamAxi(
        IPartialDerivativeCreator<IdxRangeTor2D, Rho> const& creator_partial_derivative_rho,
        IPartialDerivativeCreator<IdxRangeTor2D, Theta> const& creator_partial_derivative_theta)
    : m_creator_partial_derivative_rho(creator_partial_derivative_rho)
    , m_creator_partial_derivative_theta(creator_partial_derivative_theta)
{
}

void GradientCovTokamAxi::operator()(
        DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> grad_func_cov,
        DConstFieldTor2D func) const
{
    IdxRangeTor2D idxrange_tor2d(get_idx_range(func));
    std::unique_ptr<IPartialDerivative<IdxRangeTor2D, Rho>> const ptr_dfunc_drho
            = m_creator_partial_derivative_rho.create_instance(get_const_field(func));
    IPartialDerivative<IdxRangeTor2D, Rho> const& dfunc_drho = *ptr_dfunc_drho;
    std::unique_ptr<IPartialDerivative<IdxRangeTor2D, Theta>> const ptr_dfunc_dtheta
            = m_creator_partial_derivative_theta.create_instance(get_const_field(func));
    IPartialDerivative<IdxRangeTor2D, Theta> const& dfunc_dtheta = *ptr_dfunc_dtheta;

    dfunc_drho(ddcHelper::get<Rho_cov>(grad_func_cov));
    dfunc_dtheta(ddcHelper::get<Theta_cov>(grad_func_cov));

    ddc::parallel_fill(ddcHelper::get<Phi_cov>(grad_func_cov), 0.0);
}
