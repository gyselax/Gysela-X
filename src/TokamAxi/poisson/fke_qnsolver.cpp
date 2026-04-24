// SPDX-License-Identifier: MIT

#include <cassert>
#include <cmath>
#include <complex>

#include <ddc/ddc.hpp>

#include "ddc_alias_inline_functions.hpp"
#include "fke_qnsolver.hpp"
#include "gradient_tokamaxi.hpp"

using std::chrono::steady_clock;

void FKEQNSolver::compute_alpha_beta(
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
    const std::source_location location = std::source_location::current();
    ddc::host_for_each(idxrange_ions, [&](IdxSp const iion) {
        ddc::parallel_for_each(
                location.function_name(),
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


FKEQNSolver::FKEQNSolver(
        IPolarPoissonLikeSolver<IdxRangeTor2D, IdxRangeTor2D> const& poisson_solver,
        ChargeDensityCalculator const& compute_rhs,
        GradientCovTokamAxi const& gradient_cov)
    : m_poisson_solver(poisson_solver)
    , m_compute_rhs(compute_rhs)
    , m_gradient_cov(gradient_cov)
{
}

void FKEQNSolver::operator()(
        DFieldTor2D electrostatic_potential,
        DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> grad_elecpot_cov,
        DConstFieldSpTor2DV2D const& fdistribu_sptor2Dv2D_tor2Dsplit,
        std::unordered_map<std::string, double>& timers) const
{
    steady_clock::time_point start_timer;

    IdxRangeTor2D const idxrange_tor2d = get_idx_range(electrostatic_potential);

    // Compute RHS of the Quasi-Neutrality equation
    Kokkos::Profiling::pushRegion("(GX) QN RHS");
    start_timer = steady_clock::now();
    DFieldMemTor2D rhs_alloc("rhs (FKEQNSolver::operator())", idxrange_tor2d);
    m_compute_rhs(get_field(rhs_alloc), get_const_field(fdistribu_sptor2Dv2D_tor2Dsplit));
    timers["QN equation/RHS"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    Kokkos::Profiling::popRegion();

    // Solve the QN equation
    Kokkos::Profiling::pushRegion("(GX) QN Solve");
    start_timer = steady_clock::now();
    m_poisson_solver(electrostatic_potential, get_const_field(rhs_alloc));
    timers["QN equation/solve"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    Kokkos::Profiling::popRegion();

    // Computation of Grad Phi covariant components (Phi being the electrostatic potential)
    Kokkos::Profiling::pushRegion("(GX) Grad Phi");
    start_timer = steady_clock::now();
    m_gradient_cov(grad_elecpot_cov, get_const_field(electrostatic_potential));
    timers["QN equation/gradient Phi"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
    Kokkos::Profiling::popRegion();
}
