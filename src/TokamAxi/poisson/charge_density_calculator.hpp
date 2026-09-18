// SPDX-License-Identifier: MIT

#pragma once

#include <mpi.h>

#include <ddc/ddc.hpp>

#include "Bstar.hpp"
#include "aliases_coordtransform_tokamaxi.hpp"
#include "ddc_helper.hpp"
#include "geometry_tokamaxi.hpp"
#include "mpitransposealltoall.hpp"
#include "quadrature.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp"

/**
 * @brief A class which computes charges density required for RHS of Quasi-neutrality solver.
 *
 * A class which computes charges density as:
 * @f$ \sum_s \int_{v_\parallel} \int_{\mu} J_v q_s f_s(\rho,\theta,v_\parallel,\mu) dv_parallel d\mu @f$
 * where @f$ q_s @f$ is the charge of the species @f$ s @f$ and
 * @f$ f_s(\rho,\theta,v_\parallel,\mu) @f$ is the distribution function of species @f$ s @f$.
 * @f$ J_v @f$ is the velocity jacobian equal to @f$ 2\pi \Bparstar @f$
 */
class ChargeDensityCalculator
{
private:
    MPI_Comm m_comm;
    Quadrature<IdxRangeV2D, IdxRangeTor2DV2D> m_quadrature;
    DConstFieldSpTor2D m_density_equil;
    DConstFieldSpTor2D m_temperature_equil;
    DConstFieldSpTor2D m_Upar_equil;

    using BstarOp = Bstar<ToroidalAxiToCartesianMapping, IdxRangeSpTor2DVpar>;
    BstarOp m_Bstars_op;

public:
    /**
     * @brief Create a MpiChargeDensityCalculator object.
     * @param[in] comm The MPI communicator across which the calculation is carried out.
     * @param[in] quadrature_coeffs Coefficients of the quadrature.
     * @param[in] density_equil The equilibrium density of the species.
     * @param[in] temperature_equil The equilibrium temperature of the species.
     * @param[in] Upar_equil The equilibrium parallel velocity of the species.
     */
    //VG//*/ @param[in] Bstar_s @f$ \Bparstar @f$ values.
    explicit ChargeDensityCalculator(
            MPI_Comm comm,
            DConstFieldV2D quadrature_coeffs,
            DConstFieldSpTor2D density_equil,
            DConstFieldSpTor2D temperature_equil,
            DConstFieldSpTor2D Upar_equil,
            BstarOp Bstars_op);

    /**
     * @brief Computes the charge density from the distribution function.
     * @param[out] charge_density The charge density.
     * @param[in] allfdistribu_tor2Dsplit The distribution function of all species, distributed in space.
     */
    void operator()(
            DFieldTor2D charge_density,
            DConstFieldSpTor2DV2D const& allfdistribu_tor2Dsplit) const;
};
