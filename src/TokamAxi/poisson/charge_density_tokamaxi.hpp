// SPDX-License-Identifier: MIT

#pragma once

#include <mpi.h>

#include <ddc/ddc.hpp>

#include "Bstar.hpp"
#include "aliases_coordtransform_tokamaxi.hpp"
#include "ddc_helper.hpp"
#include "geometry_tokamaxi.hpp"
#include "gyroaverage_operator.hpp"
#include "mpi_layout_tokamaxi.hpp"
#include "mpitransposealltoall.hpp"
#include "quadrature.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp"

/**
 * @brief A class which computes charges density required for RHS of Quasi-neutrality solver.
 *
 * A class which computes charges density at a spacial coordinate @f$z@f$ as:
 * @f$ \int_{\mu} \sum_s q_s <\int_{v_\parallel} J_v f_s(z,v_\parallel,\mu) dv_parallel> d\mu @f$
 * where @f$ q_s @f$ is the charge of the species @f$ s @f$,
 * @f$ J_v @f$ is the velocity jacobian equal to @f$ 2\pi \Bparstar @f$,
 * @f$ f_s(z,v_\parallel,\mu) @f$ is the distribution function of species @f$ s @f$,
 * and @f$< >@f$ is the gyro-average operator.
 */
class ChargeDensityTokamAxi
{
private:
    MPI_Comm m_comm;
    MPITransposeAllToAll<Layout_Mublock_noVpar_Tor2DSplit, Layout_Mublock_noVpar_MuSplit>
            m_transpose_mublock_novpar;
    Quadrature<IdxRangeVpar, IdxRangeSpTor2DV2D> m_quadrature_vpar;
    Quadrature<IdxRangeMu, IdxRangeMuTor2D> m_quadrature_mu;
    DConstFieldSpTor2D m_density_equil;
    DConstFieldSpTor2D m_temperature_equil;
    DConstFieldSpTor2D m_Upar_equil;

    using BstarOp = Bstar<ToroidalAxiToCartesianMapping, IdxRangeSpTor2DVpar>;
    BstarOp m_Bstars_op;

    using GyroaverageOperatorType
            = GyroAverageOperator<SplineTor2DInterpolator, IdxRange<Species, GridMu>>;
    std::unique_ptr<GyroaverageOperatorType> const& m_gyroaverage_ptr;

public:
    /**
     * @brief Create a MpiChargeDensityTokamAxi object.
     * @param[in] comm MPI communicator across which the calculation is carried out.
     * @param[in] transpose_mublock_novpar MPI transposition between distribution in space and in mu.
     * @param[in] quadrature_coeffs_dvpar Coefficients of the quadrature in vpar.
     * @param[in] quadrature_coeffs_dmu Coefficients of the quadrature in mu.
     * @param[in] density_equil The Equilibrium density of the species.
     * @param[in] temperature_equil Equilibrium temperature of the species.
     * @param[in] Upar_equil Equilibrium parallel velocity of the species.
     * @param[in] Bstars_op Operator representing Bstar.
     * @param[in] gyroaverage_ptr Gyroaverage operator (or nullptr).
     */
    explicit ChargeDensityTokamAxi(
            MPI_Comm const& comm,
            MPITransposeAllToAll<
                    Layout_Mublock_noVpar_Tor2DSplit,
                    Layout_Mublock_noVpar_MuSplit> const& transpose_mublock_novpar,
            DConstFieldVpar const& quadrature_coeffs_dvpar,
            DConstFieldMu const& quadrature_coeffs_dmu,
            DConstFieldSpTor2D const& density_equil,
            DConstFieldSpTor2D const& temperature_equil,
            DConstFieldSpTor2D const& Upar_equil,
            BstarOp const& Bstars_op,
            std::unique_ptr<GyroaverageOperatorType> const& gyroaverage_ptr);

    /**
     * @brief Computes the charge density from the distribution function.
     * @param[out] charge_density Charge density.
     * @param[in] allfdistribu_tor2Dsplit Distribution functions, distributed in space.
     */
    void operator()(
            DFieldTor2D charge_density,
            DConstFieldSpTor2DV2D const& allfdistribu_tor2Dsplit) const;
};
