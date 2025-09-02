// SPDX-License-Identifier: MIT

#include <cassert>
#include <cmath>
#include <complex>

#include <ddc/ddc.hpp>

#include "central_fdm_partial_derivatives.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "fke_qnsolver_tokamaxi.hpp"
#include "vector_index_tools.hpp"

void FKEQNSolverTokamAxi::compute_alpha_beta(
        DFieldTor2D const coeff_alpha,
        DFieldTor2D const coeff_beta,
        DConstFieldTor2D B_norm,
        DConstFieldSpTor2D density_sptor2d)
{
    IdxRangeTor2D idxrange_glob_tor2d(get_idx_range(density_sptor2d));
    IdxRangeSp idxrange_glob_kinsp(get_idx_range(density_sptor2d));

    //--> \alpha(\rho,\theta,t) = \sum_i \hatAi n_i(\rho,\theta,t)
    ddc::parallel_fill(coeff_alpha, 0.);
    IdxRangeSp idxrange_ions(idxrange_glob_kinsp); //[TODO] Select only ions
    ddc::for_each(idxrange_ions, [&](IdxSp const iion) {
        ddc::parallel_for_each(
                Kokkos::DefaultExecutionSpace(),
                idxrange_glob_tor2d,
                KOKKOS_LAMBDA(IdxTor2D const idx_tor2d) {
                    double hat_Ai = mass(iion);
                    double B_norm_point = B_norm(idx_tor2d);
                    coeff_alpha(idx_tor2d) += hat_Ai * density_sptor2d(iion, idx_tor2d)
                                              / (B_norm_point * B_norm_point);
                });
    });

    //--> \beta(\rho,\theta,t) = 0 in the case of full kinetic electrons
    ddc::parallel_fill(coeff_beta, 0.);
}


void FKEQNSolverTokamAxi::compute_alpha_beta_spline(
        SplineTor2D const coeff_alpha_spline,
        SplineTor2D const coeff_beta_spline,
        SplineTor2DBuilder const& spline_builder_tor2d,
        DConstFieldTor2D B_norm,
        DConstFieldSpTor2D density_sptor2d)
{
    // Computation of alpha and beta coefficients
    IdxRangeTor2D idxrange_glob_tor2d(get_idx_range(density_sptor2d));
    DFieldMemTor2D coeff_alpha_alloc(idxrange_glob_tor2d);
    DFieldTor2D coeff_alpha(get_field(coeff_alpha_alloc));
    DFieldMemTor2D coeff_beta_alloc(idxrange_glob_tor2d);
    DFieldTor2D coeff_beta(get_field(coeff_beta_alloc));
    compute_alpha_beta(coeff_alpha, coeff_beta, B_norm, density_sptor2d);

    // Computation of alpha and beta spline coefficients
    spline_builder_tor2d(coeff_alpha_spline, get_const_field(coeff_alpha));
    spline_builder_tor2d(coeff_beta_spline, get_const_field(coeff_beta));
}


FKEQNSolverTokamAxi::FKEQNSolverTokamAxi(
        SplineTor2DBuilder const& spline_builder_tor2d,
        SplineTor2DEvaluator const& spline_evaluator_tor2d,
        PoissonSolver const& poisson_solver,
        ChargeDensityCalculatorTokamAxi const& compute_rhs)
    : m_spline_builder_tor2d(spline_builder_tor2d)
    , m_spline_evaluator_tor2d(spline_evaluator_tor2d)
    , m_poisson_solver(poisson_solver)
    , m_compute_rhs(compute_rhs)
{
}

void FKEQNSolverTokamAxi::operator()(
        DFieldTor2D electrostatic_potential,
        DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> grad_elecpot_cov,
        DConstFieldSpV2DTor2D fdistribu_spv2Dtor2D_v2Dsplit) const
{
    Kokkos::Profiling::pushRegion("FKEQNSolverTokamAxi");
    assert((get_idx_range(electrostatic_potential)
            == get_idx_range<GridTor1, GridTor2>(fdistribu_spv2Dtor2D_v2Dsplit)));
    IdxRangeTor2D const idxrange_tor2d = get_idx_range(electrostatic_potential);

    // Compute RHS of the Quasi-Neutrality equation
    DFieldMemTor2D rhs_alloc(idxrange_tor2d);
    m_compute_rhs(get_field(rhs_alloc), get_const_field(fdistribu_spv2Dtor2D_v2Dsplit));

    // Solve the QN equation
    SplineTor2DMem rhs_spline_alloc(get_spline_idx_range(m_spline_builder_tor2d));
    SplineTor2D rhs_spline = get_field(rhs_spline_alloc);
    m_spline_builder_tor2d(rhs_spline, get_const_field(rhs_alloc));
    EvaluatorCallTor2D tmp_spline_evaluator(m_spline_evaluator_tor2d, get_const_field(rhs_spline));
    m_poisson_solver(tmp_spline_evaluator, electrostatic_potential);
    Kokkos::Profiling::popRegion();

    // Computation of Grad Phi covariant components (Phi being the electrostatic potential)
    Kokkos::Profiling::pushRegion("GradPhiCompute");
    CentralFDMPartialDerivativeCreator<IdxRangeTor2D, Rho> const creator_partial_derivative_rho;
    CentralFDMPartialDerivativeCreator<IdxRangeTor2D, Theta> const creator_partial_derivative_theta;

    std::unique_ptr<IPartialDerivative<IdxRangeTor2D, Rho>> const ptr_dPhi_drho
            = creator_partial_derivative_rho.create_instance(
                    get_const_field(electrostatic_potential));
    IPartialDerivative<IdxRangeTor2D, Rho> const& dPhi_drho = *ptr_dPhi_drho;
    std::unique_ptr<IPartialDerivative<IdxRangeTor2D, Theta>> const ptr_dPhi_dtheta
            = creator_partial_derivative_theta.create_instance(
                    get_const_field(electrostatic_potential));
    IPartialDerivative<IdxRangeTor2D, Theta> const& dPhi_dtheta = *ptr_dPhi_dtheta;
    dPhi_drho(ddcHelper::get<Rho_cov>(grad_elecpot_cov));
    dPhi_dtheta(ddcHelper::get<Theta_cov>(grad_elecpot_cov));
    ddc::parallel_fill(
            ddcHelper::get<Phi_cov>(grad_elecpot_cov),
            0.0); //[NB] Axisymmetric assumption

    Kokkos::Profiling::popRegion();
}
