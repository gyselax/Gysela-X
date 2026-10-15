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
                grad_cov_tor2Dsplit,
        DVectorField<IdxRangeSpMuTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
                grad_cov_v2Dsplit,
        DConstFieldTor2D func_v2Dsplit) const
{
    DFieldMemTor2D func_gavg_alloc("func_gavg", get_idx_range(func_v2Dsplit));
    DFieldTor2D func_gavg = get_field(func_gavg_alloc);

    IdxRange<Species> idxrange_species(get_idx_range(grad_cov_v2Dsplit));
    IdxRange<GridMu> idxrange_loc_mu(get_idx_range(grad_cov_v2Dsplit));
    for (Idx<Species> const isp : idxrange_species) {
        for (Idx<GridMu> const imu : idxrange_loc_mu) {
            // First copy func into a temporary buffer
            ddc::parallel_deepcopy(func_gavg, func_v2Dsplit);

            // Gyro-average in-place if activated
            if (m_gyroaverage_ptr != nullptr) {
                Idx<Species, GridMu> idx_gyro_params(isp, imu);
                (*m_gyroaverage_ptr)(func_gavg, idx_gyro_params);
            }

            // Gradient
            m_gradient_cov(grad_cov_v2Dsplit[isp][imu], get_const_field(func_gavg));
        }
    }

    // MPI transpositions
    m_transpose_tor2D_mu(
            Kokkos::DefaultExecutionSpace(),
            ddcHelper::get<Rho_cov>(grad_cov_tor2Dsplit),
            get_const_field(ddcHelper::get<Rho_cov>(grad_cov_v2Dsplit)));
    m_transpose_tor2D_mu(
            Kokkos::DefaultExecutionSpace(),
            ddcHelper::get<Theta_cov>(grad_cov_tor2Dsplit),
            get_const_field(ddcHelper::get<Theta_cov>(grad_cov_v2Dsplit)));

    // Derivative in phi filled with 0s
    ddc::parallel_fill(ddcHelper::get<Phi_cov>(grad_cov_tor2Dsplit), 0.0);
}
