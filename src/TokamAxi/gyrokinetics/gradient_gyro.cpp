// SPDX-License-Identifier: MIT
/**
 * @file gradient_gyro.cpp
 * Class computing the gradient of the gyroaverage of a field and returning the result in 2
 * different data distribution layouts.
 */

#include "gradient_gyro.hpp"

GradientGyro::GradientGyro(
        GradientCov const& gradient_cov,
        MPITransposeAllToAll<LayoutTor2DMu_Tor2DSplit, LayoutTor2DMu_MuSplit> const&
                transpose_tor2D_mu,
        std::unique_ptr<GyroaverageOperatorType> const& gyroaverage_ptr)
    : m_gradient_cov(gradient_cov)
    , m_transpose_tor2D_mu(transpose_tor2D_mu)
    , m_gyroaverage_ptr(gyroaverage_ptr)
{
}

void GradientGyro::operator()(
        DVectorField<IdxRangeSpTor2DMu, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
                grad_gyro_cov_tor2Dsplit,
        DVectorField<IdxRangeSpMuTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
                grad_gyro_cov_v2Dsplit,
        DConstFieldTor2D func) const
{
    // Index ranges of the gradient (distributed in velocity)
    IdxRangeSpMuTor2D idx_range_gradient
            = get_idx_range(ddcHelper::get<Rho_cov>(grad_gyro_cov_v2Dsplit));
    IdxRangeSpTor2D idx_range_gradient_1mu(idx_range_gradient);
    // Index ranges of the gyroaverage (same if all ranks are active)
    IdxRangeSpMuTor2D idx_range_gyroaverage
            = m_transpose_tor2D_mu.get_local_idx_range<LayoutTor2DMu_MuSplit>();
    IdxRangeSpTor2D idx_range_gyroaverage_1mu(idx_range_gyroaverage);

    // Working array containing gyro-averaged data
    DFieldMemSpTor2D func_gavg_alloc("func_gavg", idx_range_gyroaverage_1mu);
    DFieldSpTor2D func_gavg = get_field(func_gavg_alloc);

    // Memory of grad_gyro_cov_v2Dsplit but re-indexed so its mu values match the gyroaverage (which
    // are the same anyway if there are no active ranks)
    DVectorField<IdxRangeSpMuTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
            grad_gyro_cov_at_gavg(
                    idx_range_gyroaverage,
                    ddcHelper::get<Rho_cov>(grad_gyro_cov_v2Dsplit).data_handle(),
                    ddcHelper::get<Theta_cov>(grad_gyro_cov_v2Dsplit).data_handle(),
                    ddcHelper::get<Phi_cov>(grad_gyro_cov_v2Dsplit).data_handle());

    //---------------------------------------------------------------------
    // Phase 1: Gyroaverage and gradient
    //---------------------------------------------------------------------
    IdxRange<GridMu> idxrange_mu_gavg(idx_range_gyroaverage);
    IdxRange<Species> idxrange_species(idx_range_gyroaverage);
    for (Idx<GridMu> const imu : idxrange_mu_gavg) {
        for (Idx<Species> const isp : idxrange_species) {
            // First copy func into a temporary buffer
            ddc::parallel_deepcopy(func_gavg[isp], func);

            // Gyro-average in-place if activated
            if (m_gyroaverage_ptr != nullptr) {
                Idx<Species, GridMu> idx_gyro_params(isp, imu);
                (*m_gyroaverage_ptr)(func_gavg[isp], idx_gyro_params);
            }

            // Compute the gradient
            m_gradient_cov(grad_gyro_cov_at_gavg[isp][imu], get_const_field(func_gavg[isp]));
        }
    }

    Kokkos::fence("Fence before transposition");

    //---------------------------------------------------------------------
    // Phase 2: MPI transpositions to the layout distributed in space
    //---------------------------------------------------------------------
    m_transpose_tor2D_mu(
            Kokkos::DefaultExecutionSpace(),
            ddcHelper::get<Rho_cov>(grad_gyro_cov_tor2Dsplit),
            get_const_field(ddcHelper::get<Rho_cov>(grad_gyro_cov_at_gavg)));
    m_transpose_tor2D_mu(
            Kokkos::DefaultExecutionSpace(),
            ddcHelper::get<Theta_cov>(grad_gyro_cov_tor2Dsplit),
            get_const_field(ddcHelper::get<Theta_cov>(grad_gyro_cov_at_gavg)));
    // Derivative in phi filled with 0s
    ddc::parallel_fill(ddcHelper::get<Phi_cov>(grad_gyro_cov_tor2Dsplit), 0.0);

    //---------------------------------------------------------------------
    // Phase 3: If there were inactive ranks, move/share the data to match
    // the v2Dsplit distribution
    //---------------------------------------------------------------------

    // Get information on active/inactive ranks
    int rank, comm_size;
    MPI_Comm_rank(m_transpose_tor2D_mu.communicator(), &rank);
    MPI_Comm_size(m_transpose_tor2D_mu.communicator(), &comm_size);
    int n_active_ranks = m_transpose_tor2D_mu.n_active_ranks<LayoutTor2DMu_MuSplit>();
    bool const all_ranks_active = (n_active_ranks == comm_size);

    if (!all_ranks_active) {
        // Buffer that will contain the gyroavraged potential received
        DFieldMemSpTor2D func_gavg_recv_alloc("func_gavg_recv", idx_range_gyroaverage_1mu);
        DFieldSpTor2D func_gavg_recv = get_field(func_gavg_recv_alloc);

        MPI_Request request;
        MPI_Status status;
        bool const is_rank_active = (idxrange_mu_gavg.size() > 0);
        int rank_stride = comm_size / n_active_ranks;
        int data_size = idx_range_gyroaverage_1mu.size();

        // All ranks receive data (only rank 0 get it from itself)
        int rank_source = rank / rank_stride;
        MPI_Irecv(
                func_gavg_recv.data_handle(),
                data_size,
                MPI_type_descriptor_t<double>,
                rank_source,
                0,
                MPI_COMM_WORLD,
                &request);

        // If this rank is active, send the gyroaverage potential data
        if (is_rank_active) {
            for (int i = 0; i < rank_stride; i++) {
                int rank_destination = rank * rank_stride + i;
                std::cout << __FILE__ << ":" << __LINE__ << " rank " << rank << " sends data to "
                          << rank_destination << std::endl;
                MPI_Send(
                        func_gavg.data_handle(),
                        data_size,
                        MPI_type_descriptor_t<double>,
                        rank_destination,
                        0,
                        MPI_COMM_WORLD);
            }
        }

        // Wait for the data to arrive
        MPI_Wait(&request, &status);

        // Recompute the gradient (if there were inactive ranks, there is a single mu value)
        Idx<GridMu> imu = IdxRange<GridMu>(idx_range_gradient).front();
        for (Idx<Species> const isp : idxrange_species) {
            m_gradient_cov(grad_gyro_cov_v2Dsplit[isp][imu], get_const_field(func_gavg_recv[isp]));
        }
    }
}
