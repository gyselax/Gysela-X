// SPDX-License-Identifier: MIT

#include <ddc/ddc.hpp>

#include "fke_qnsolver_tokamak.hpp"

void FKEQNSolverTokamak::compute_alpha_beta(
        DFieldTor3D const coeff_alpha,
        DFieldTor3D const coeff_beta,
        DConstFieldTor2D B_norm,
        DConstFieldSpTor3D density_sptor3d)
{
    IdxRangeTor3D idxrange_glob_tor3d(get_idx_range(density_sptor3d));
    IdxRangeSp idxrange_glob_kinsp(get_idx_range(density_sptor3d));

    //--> \alpha(\rho,\theta,t) = \sum_i \hatAi n_i(\rho,\theta,t)
    ddc::parallel_fill(coeff_alpha, 0.);
    IdxRangeSp idxrange_ions(idxrange_glob_kinsp); //[TODO] Select only ions
    const std::source_location location = std::source_location::current();
    ddc::host_for_each(idxrange_ions, [&](IdxSp const iion) {
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_glob_tor3d,
                KOKKOS_LAMBDA(IdxTor3D const idx_tor3d) {
                    double hat_Ai = mass(iion);
                    double B_norm_point = B_norm(IdxTor2D(idx_tor3d));
                    coeff_alpha(idx_tor3d) += hat_Ai * density_sptor3d(iion, idx_tor3d)
                                              / (B_norm_point * B_norm_point);
                });
    });

    //--> \beta(\rho,\theta,t) = 0 in the case of full kinetic electrons
    ddc::parallel_fill(coeff_beta, 0.);
}

FKEQNSolverTokamak::FKEQNSolverTokamak(
        IPolarPoissonLikeSolver<IdxRangeTor2D, IdxRangeTor3D> const& poisson_solver,
        ChargeDensityTokamak const& compute_rhs,
        GradientGyroType const& gradient_gyro)
    : m_poisson_solver(poisson_solver)
    , m_compute_rhs(compute_rhs)
    , m_gradient_gyro(gradient_gyro)
{
}

void FKEQNSolverTokamak::operator()(
        DFieldTor3D const& electrostatic_potential,
        DVectorField<IdxRangeSpTor3DMu, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
                grad_gyropotential_cov_tor2Dsplit,
        DVectorField<IdxRangeSpMuTor3D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
                grad_gyropotential_cov_v2Dsplit,
        DConstFieldSpTor3DV2D const& fdistribu_sptor3Dv2D_tor2Dsplit,
        Timers& timers) const
{
    auto wtime = Timers::get_time();

    IdxRangeTor3D const idxrange_tor3d = get_idx_range(electrostatic_potential);

    // Compute RHS of the Quasi-Neutrality equation
    Kokkos::Profiling::pushRegion("(GX) QN RHS");
    DFieldMemTor3D rhs_alloc("rhs (FKEQNSolverTokamak::operator())", idxrange_tor3d);
    m_compute_rhs(get_field(rhs_alloc), get_const_field(fdistribu_sptor3Dv2D_tor2Dsplit));
    timers.log("QN equation/RHS", wtime);
    Kokkos::Profiling::popRegion();

    // Solve the QN equation
    Kokkos::Profiling::pushRegion("(GX) QN Solve");
    m_poisson_solver(electrostatic_potential, get_const_field(rhs_alloc));
    timers.log("QN equation/solve", wtime);
    Kokkos::Profiling::popRegion();

    // Computation of the gradient of the gyroaveraged electric potential
    Kokkos::Profiling::pushRegion("(GX) Grad Phi");
    m_gradient_gyro(
            grad_gyropotential_cov_tor2Dsplit,
            grad_gyropotential_cov_v2Dsplit,
            get_const_field(electrostatic_potential));
    timers.log("QN equation/gradient Phi", wtime);
    Kokkos::Profiling::popRegion();
}
