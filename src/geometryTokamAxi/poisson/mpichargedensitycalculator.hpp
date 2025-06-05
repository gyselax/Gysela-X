// SPDX-License-Identifier: MIT

#pragma once

#include <mpi.h>

#include <ddc/ddc.hpp>

#include "ddc_helper.hpp"
#include "ichargedensitycalculator.hpp"
#include "geometry.hpp"
#include "quadrature.hpp"

/**
 * @brief A class which computes charges density required for RHS of Quasi-neutrality solver.
 *
 * A class which computes charges density as:
 * @f$ \sum_s \int_{v_\parallel} \int_{\mu} J_v q_s f_s(\rho,\theta,v_\parallel,\mu) dv_parallel d\mu @f$
 * where @f$ q_s @f$ is the charge of the species @f$ s @f$ and
 * @f$ f_s(\rho,\theta,v_\parallel,\mu) @f$ is the distribution function of species @f$ s @f$.
 */
class MpiChargeDensityCalculator : public IChargeDensityCalculator
{
private:
    IChargeDensityCalculator const& m_local_charge_density_calculator;
    MPI_Comm m_comm;

public:
    /**
     * @brief Create a MpiChargeDensityCalculator object.
     * @param[in] comm The MPI communicator across which the calculation is carried out.
     * @param[in] local_charge_density_calculator
     *                 An operator which calculates the density locally
     *                 on a given MPI node. The results from this operator
     *                 will then be combined using MPI.
     */
    explicit MpiChargeDensityCalculator(
            MPI_Comm comm,
            IChargeDensityCalculator const& local_charge_density_calculator);

    /**
     * @brief Computes the charge density rho from the distribution function.
     * @param[in, out] rho
     * @param[in] allfdistribu 
     */
    void operator()(DFieldTor2D rho, DConstFieldSpV2DTor2D allfdistribu) const final;
};
