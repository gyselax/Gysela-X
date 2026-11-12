// SPDX-License-Identifier: MIT
#pragma once

#include "aliases_coordtransform_tokamaxi.hpp"
#include "charge_density.hpp"
#include "geometry_tokamak.hpp"
#include "gyroaverage_operator.hpp"
#include "spline_definitions_tokamak.hpp"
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
 *
 * Alias of the shared ChargeDensity for the tokamak simulation.
 */
using ChargeDensityTokamak = ChargeDensity<
        IdxRangeSpTor3DV2D,
        IdxRangeSpV2DTor3D,
        Bstar<ToroidalAxiToCartesianMapping,
              IdxRangeSpTor2DVpar,
              MetricTensorEvaluator<ToroidalAxiToCartesianMapping, CoordTor2D>>,
        GyroAverageOperator<SplineTor2DInterpolator, IdxRange<Species, GridMu>, IdxRangeTor3>,
        IdxRangeSpTor2D>;
