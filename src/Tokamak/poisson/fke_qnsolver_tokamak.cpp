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
        GradientGyroType const& gradient_gyro,
        MPITransposeAllToAll<LayoutTor3DMu_Tor2DSplit, LayoutTor3DMu_MuTor3Split>
                transpose_tor3D_mutor3)
    : m_poisson_solver(poisson_solver)
    , m_compute_rhs(compute_rhs)
    , m_gradient_gyro(gradient_gyro)
    , m_idxrange_tor3_tor3split(
              transpose_tor3D_mutor3.template get_local_idx_range<LayoutTor3DMu_MuTor3Split>())
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    IdxRangeMu idxrange_mu_global(
            transpose_tor3D_mutor3.template get_local_idx_range<LayoutTor3DMu_Tor2DSplit>());
    IdxRangeMu idxrange_mu_split(
            transpose_tor3D_mutor3.template get_local_idx_range<LayoutTor3DMu_MuTor3Split>());
    assert(idxrange_mu_global.size() % idxrange_mu_split.size() == 0);
    m_n_mu = idxrange_mu_global.size() % idxrange_mu_split.size();
    int mu_rank = (idxrange_mu_split.front() - idxrange_mu_global.front()).value()
                  / idxrange_mu_split.size();
    MPI_Comm_split(MPI_COMM_WORLD, mu_rank, rank, &m_comm_musplit);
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

    IdxRangeTor3 const idxrange_glob_tor3
            = get_idx_range<GridTor3>(grad_gyropotential_cov_tor2Dsplit);

    IdxRangeTor2D idxrange_glob_tor2d(get_idx_range(electrostatic_potential));
    IdxRangeTor3D idxrange_tor3d_tor3split(idxrange_glob_tor2d, m_idxrange_tor3_tor3split);

    // Compute RHS of the Quasi-Neutrality equation
    Kokkos::Profiling::pushRegion("(GX) QN RHS");
    DFieldMemTor3D rhs_alloc("rhs (FKEQNSolverTokamak::operator())", idxrange_tor3d_tor3split);
    m_compute_rhs(get_field(rhs_alloc), get_const_field(fdistribu_sptor3Dv2D_tor2Dsplit));
    timers.log("QN equation/RHS", wtime);
    Kokkos::Profiling::popRegion();

    // Solve the QN equation
    Kokkos::Profiling::pushRegion("(GX) QN Solve");
    m_poisson_solver(
            electrostatic_potential[m_idxrange_tor3_tor3split],
            get_const_field(rhs_alloc));
    timers.log("QN equation/solve", wtime);
    Kokkos::Profiling::popRegion();

    // Gather electrostatic_potential from all threads ready for gradient_gyro

    // Some ranks are inactive, so MPI_Gatherv must be used
    int comm_size;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    std::vector<int> recv_counts(comm_size, 0);
    std::vector<int> recv_displs(comm_size, 0);
    int const recv_block_size = idxrange_tor3d_tor3split.size();
    int j = 0;
    for (int i = 0; i < comm_size; ++i) {
        if (i % m_n_mu == 0) {
            recv_counts[i] = recv_block_size;
            recv_displs[i] = j * recv_block_size;
            ++j;
        }
    }

    MPI_Allgatherv(
            MPI_IN_PLACE,
            idxrange_tor3d_tor3split.size(),
            MPI_DOUBLE,
            electrostatic_potential.data_handle(),
            recv_counts.data(),
            recv_displs.data(),
            MPI_DOUBLE,
            m_comm_musplit);

    std::cout << "Grad gyro" << std::endl;
    // Computation of the gradient of the gyroaveraged electric potential
    Kokkos::Profiling::pushRegion("(GX) Grad Phi");
    m_gradient_gyro(
            grad_gyropotential_cov_tor2Dsplit,
            grad_gyropotential_cov_v2Dsplit,
            get_const_field(electrostatic_potential));
    std::cout << "Done Grad gyro" << std::endl;
    timers.log("QN equation/gradient Phi", wtime);
    Kokkos::Profiling::popRegion();
}
