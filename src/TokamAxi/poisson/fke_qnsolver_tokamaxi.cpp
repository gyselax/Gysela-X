// SPDX-License-Identifier: MIT

#include <cassert>
#include <cmath>
#include <complex>
#include <iomanip>

#include <ddc/ddc.hpp>
#include <hip/hip_runtime.h>

#include "fke_qnsolver_tokamaxi.hpp"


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

FKEQNSolverTokamAxi::FKEQNSolverTokamAxi(
        IPolarPoissonLikeSolver<IdxRangeTor2D, IdxRangeTor2D> const& poisson_solver,
        ChargeDensityTokamAxi const& compute_rhs,
        GradientGyroType const& gradient_gyro)
    : m_poisson_solver(poisson_solver)
    , m_compute_rhs(compute_rhs)
    , m_gradient_gyro(gradient_gyro)
{
}

void FKEQNSolverTokamAxi::operator()(
        DFieldTor2D const& electrostatic_potential,
        DVectorField<IdxRangeSpTor2DMu, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
                grad_gyropotential_cov_tor2Dsplit,
        DVectorField<IdxRangeSpMuTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
                grad_gyropotential_cov_v2Dsplit,
        DConstFieldSpTor2DV2D const& fdistribu_sptor2Dv2D_tor2Dsplit,
        Timers& timers) const
{
    auto wtime = Timers::get_time();

    IdxRangeTor2D const idxrange_tor2d = get_idx_range(electrostatic_potential);

    // Compute RHS of the Quasi-Neutrality equation
    Kokkos::Profiling::pushRegion("(GX) QN RHS");
    size_t mem_free, mem_total, line;
    DFieldMemTor2D rhs_alloc("rhs (FKEQNSolverTokamAxi::operator())", idxrange_tor2d);
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "QN RHS " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
    m_compute_rhs(get_field(rhs_alloc), get_const_field(fdistribu_sptor2Dv2D_tor2Dsplit));
    timers.log("QN equation/RHS", wtime);
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "QN RHS " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
    Kokkos::Profiling::popRegion();

    // Solve the QN equation
    Kokkos::Profiling::pushRegion("(GX) QN Solve");
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "QN Solve " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
    m_poisson_solver(electrostatic_potential, get_const_field(rhs_alloc));
    timers.log("QN equation/solve", wtime);
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "QN Solve " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
    Kokkos::Profiling::popRegion();

    // Computation of the gradient of the gyroaveraged electric potential
    Kokkos::Profiling::pushRegion("(GX) Grad Phi");
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Grad Phi " << (line = __LINE__) << " before " << ((mem_total-mem_free)/1024/1024) << std::endl;
    m_gradient_gyro(
            grad_gyropotential_cov_tor2Dsplit,
            grad_gyropotential_cov_v2Dsplit,
            get_const_field(electrostatic_potential));
    timers.log("QN equation/gradient Phi", wtime);
    Kokkos::fence(); hipMemGetInfo(&mem_free, &mem_total); std::cout << "Grad Phi " << line << " after " << ((mem_total-mem_free)/1024/1024) << std::endl;
    Kokkos::Profiling::popRegion();
}
