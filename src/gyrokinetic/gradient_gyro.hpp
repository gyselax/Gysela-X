// SPDX-License-Identifier: MIT
/**
 * @file gradient_gyro.hpp
 * Class computing the gradient of the gyroaverage of a field and returning the result in 2
 * different data distribution layouts.
 */

#pragma once

#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "geometry_torus.hpp"
#include "geometry_velocity.hpp"
#include "gradient_creator.hpp"
#include "gyroaverage_operator.hpp"
#include "mpitransposealltoall.hpp"
#include "vector_field.hpp"

template <class LayoutTor2DSplit, class LayoutMuSplit, class SplineTor2DInterpolatorType>
class GradientGyro
{
public:
    using IdxRangeSpSpatialMu = typename LayoutTor2DSplit::idx_range_type;
    using IdxRangeSpMuSpatial = typename LayoutMuSplit::idx_range_type;
    using IdxRangeSpatial = ddc::remove_dims_of_t<IdxRangeSpMuSpatial, Species, GridMu>;
    using IdxRangeBatch
            = ddc::remove_dims_of_t<IdxRangeSpSpatialMu, Species, GridTor1, GridTor2, GridMu>;

    using GyroaverageOperatorType = GyroAverageOperator<
            SplineTor2DInterpolatorType,
            IdxRange<Species, GridMu>,
            IdxRangeBatch>;
    using GradientCov = GradientCreator<IdxRangeSpatial, Tor1, Tor2, Tor3>;

private:
    GradientCov const& m_gradient_cov;
    MPITransposeAllToAll<LayoutTor2DSplit, LayoutMuSplit> m_transpose_tor2D_mu;
    std::unique_ptr<GyroaverageOperatorType> const& m_gyroaverage_ptr;

public:
    /**
     * @brief Constructor.
     *
     * @param[in] gradient_cov Operator to compute coviariant gradients.
     * @param[in] transpose_tor2D_mu MPI transposition between distribution in space and in mu.
     * @param[in] gyroaverage_ptr Gyroaverage operator (or nullptr).
     */
    GradientGyro(
            GradientCov const& gradient_cov,
            MPITransposeAllToAll<LayoutTor2DSplit, LayoutMuSplit> const& transpose_tor2D_mu,
            std::unique_ptr<GyroaverageOperatorType> const& gyroaverage_ptr);

    /**
     * @brief Operator performing a gyroaverage before computing the gradient and distributing the
     * data to have it distributed in both space and velocity.
     *
     * If transpose_tor2D_mu has inactive ranks, its data does not align with the V2DSplit so a set
     * of send/recv are used to move the data between the gyroaveraging and the gradient.
     *
     * @param[out] grad_gyro_cov_tor2Dsplit The gradient, distributed in space.
     * @param[out] grad_gyro_cov_v2Dsplit The gradient, distributed in velocity.
     * @param[in] func Target field to differentiate.
     */
    void operator()(
            DVectorField<IdxRangeSpSpatialMu, VectorIndexSet<Tor1_cov, Tor2_cov, Tor3_cov>>
                    grad_gyro_func_cov_tor2Dsplit,
            DVectorField<IdxRangeSpMuSpatial, VectorIndexSet<Tor1_cov, Tor2_cov, Tor3_cov>>
                    grad_gyro_func_cov_v2Dsplit,
            DConstField<IdxRangeSpatial> func) const;
};

template <class LayoutTor2DSplit, class LayoutMuSplit, class SplineTor2DInterpolatorType>
GradientGyro<LayoutTor2DSplit, LayoutMuSplit, SplineTor2DInterpolatorType>::GradientGyro(
        GradientCov const& gradient_cov,
        MPITransposeAllToAll<LayoutTor2DSplit, LayoutMuSplit> const& transpose_tor2D_mu,
        std::unique_ptr<GyroaverageOperatorType> const& gyroaverage_ptr)
    : m_gradient_cov(gradient_cov)
    , m_transpose_tor2D_mu(transpose_tor2D_mu)
    , m_gyroaverage_ptr(gyroaverage_ptr)
{
}

template <class LayoutTor2DSplit, class LayoutMuSplit, class SplineTor2DInterpolatorType>
void GradientGyro<LayoutTor2DSplit, LayoutMuSplit, SplineTor2DInterpolatorType>::operator()(
        DVectorField<IdxRangeSpSpatialMu, VectorIndexSet<Tor1_cov, Tor2_cov, Tor3_cov>>
                grad_gyro_cov_tor2Dsplit,
        DVectorField<IdxRangeSpMuSpatial, VectorIndexSet<Tor1_cov, Tor2_cov, Tor3_cov>>
                grad_gyro_cov_v2Dsplit,
        DConstField<IdxRangeSpatial> func) const
{
    using IdxRangeSpSpatial = ddc::combine_t<IdxRange<Species>, IdxRangeSpatial>;
    // Index ranges of the gradient (distributed in velocity)
    IdxRangeSpMuSpatial idx_range_gradient
            = get_idx_range(ddcHelper::get<Tor1_cov>(grad_gyro_cov_v2Dsplit));
    IdxRangeSpSpatial idx_range_gradient_1mu(idx_range_gradient);
    // Index ranges of the gyroaverage (same if all ranks are active)
    IdxRangeSpMuSpatial idx_range_gyroaverage
            = m_transpose_tor2D_mu.template get_local_idx_range<LayoutMuSplit>();
    IdxRangeSpSpatial idx_range_gyroaverage_1mu(idx_range_gyroaverage);

    // Working array containing gyro-averaged data
    DFieldMem<IdxRangeSpSpatial> func_gavg_alloc("func_gavg", idx_range_gyroaverage_1mu);
    DField<IdxRangeSpSpatial> func_gavg = get_field(func_gavg_alloc);

    // Memory of grad_gyro_cov_v2Dsplit but re-indexed so its mu values match the gyroaverage (which
    // are the same anyway if there are no active ranks)
    DVectorField<IdxRangeSpMuSpatial, VectorIndexSet<Tor1_cov, Tor2_cov, Tor3_cov>>
            grad_gyro_cov_at_gavg(
                    idx_range_gyroaverage,
                    ddcHelper::get<Tor1_cov>(grad_gyro_cov_v2Dsplit).data_handle(),
                    ddcHelper::get<Tor2_cov>(grad_gyro_cov_v2Dsplit).data_handle(),
                    ddcHelper::get<Tor3_cov>(grad_gyro_cov_v2Dsplit).data_handle());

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
            ddcHelper::get<Tor1_cov>(grad_gyro_cov_tor2Dsplit),
            get_const_field(ddcHelper::get<Tor1_cov>(grad_gyro_cov_at_gavg)));
    m_transpose_tor2D_mu(
            Kokkos::DefaultExecutionSpace(),
            ddcHelper::get<Tor2_cov>(grad_gyro_cov_tor2Dsplit),
            get_const_field(ddcHelper::get<Tor2_cov>(grad_gyro_cov_at_gavg)));
    // Derivative in phi filled with 0s
    ddc::parallel_fill(ddcHelper::get<Tor3_cov>(grad_gyro_cov_tor2Dsplit), 0.0);

    //---------------------------------------------------------------------
    // Phase 3: If there were inactive ranks, move/share the data to match
    // the v2Dsplit distribution
    //---------------------------------------------------------------------

    // Get information on active/inactive ranks
    int rank, comm_size;
    MPI_Comm_rank(m_transpose_tor2D_mu.communicator(), &rank);
    MPI_Comm_size(m_transpose_tor2D_mu.communicator(), &comm_size);
    int n_active_ranks = m_transpose_tor2D_mu.template n_active_ranks<LayoutMuSplit>();
    bool const all_ranks_active = (n_active_ranks == comm_size);

    if (!all_ranks_active) {
        // Buffer that will contain the gyroavraged potential received
        DFieldMem<IdxRangeSpSpatial>
                func_gavg_recv_alloc("func_gavg_recv", idx_range_gyroaverage_1mu);
        DField<IdxRangeSpSpatial> func_gavg_recv = get_field(func_gavg_recv_alloc);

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
