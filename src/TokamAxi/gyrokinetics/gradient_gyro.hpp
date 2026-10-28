// SPDX-License-Identifier: MIT
/**
 * @file gradient_gyro.hpp
 * Class computing the gradient of the gyroaverage of a field and returning the result in 2
 * different data distribution layouts.
 */

#pragma once

#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "geometry_tokamaxi.hpp"
#include "gradient_creator.hpp"
#include "gyroaverage_operator.hpp"
#include "mpi_layout_tokamaxi.hpp"
#include "mpitransposealltoall.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "vector_field.hpp"

class GradientGyro
{
private:
    using GradientCov = GradientCreator<IdxRangeTor2D, Rho, Theta, Phi>;
    GradientCov const& m_gradient_cov;

    MPITransposeAllToAll<Layout_Mublock_noVpar_Tor2DSplit, Layout_Mublock_noVpar_MuSplit>
            m_transpose_mublock_novpar;

    using GyroaverageOperatorType
            = GyroAverageOperator<SplineTor2DInterpolator, IdxRange<Species, GridMu>>;
    std::unique_ptr<GyroaverageOperatorType> const& m_gyroaverage_ptr;

public:
    /**
     * @brief Constructor.
     *
     * @param[in] gradient_cov Operator to compute coviariant gradients.
     * @param[in] transpose_mublock_novpar MPI transposition between distribution in space and in mu.
     * @param[in] gyroaverage_ptr Gyroaverage operator (or nullptr).
     */
    GradientGyro(
            GradientCov const& gradient_cov,
            MPITransposeAllToAll<
                    Layout_Mublock_noVpar_Tor2DSplit,
                    Layout_Mublock_noVpar_MuSplit> const& transpose_mublock_novpar,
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
            DVectorField<IdxRangeSpTor2DMu, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
                    grad_gyro_func_cov_tor2Dsplit,
            DVectorField<IdxRangeSpMuTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
                    grad_gyro_func_cov_v2Dsplit,
            DConstFieldTor2D func) const;
};
