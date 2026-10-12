// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>

#include <ddc/ddc.hpp>

#include "aliases_coordtransform_tokamaxi.hpp"
#include "geometry_tokamaxi.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp"


// Define a structure to describe the mapping
using ToroidalToCartesianMetricTensorEvaluator
        = MetricTensorEvaluator<ToroidalAxiToCartesianMapping, Coord<Rho, Theta>>;
struct MappingData
{
    VectorSplineTor2DMem<R, Z> spline_RZ_alloc;
    IdxRangeTor2D const idxrange_RZ_tor2D;
    const Curvilinear2DToRZ mapping_tor2d_to_RZ;
    const ToroidalAxiToCartesianMapping mapping_tor3d_to_cartesian;
    const ToroidalToCartesianMetricTensorEvaluator get_metric_tor3d_to_cartesian;

    // For pre-computed Jacobian
    DFieldMemTor2D jacobian_alloc;
    DFieldTor2D jacobian;
};

// Read and initialise the mapping, the metric tensor evaluator and pre-compute the Jacobian
MappingData initialise_mapping(
        IdxRangeTor2D const& idxrange_glob_tor2d,
        SplineTor2DInterpolator const& spline_interpolator_tor2d,
        ToroidalToCartesianMetricTensorEvaluator::StorageMemType& precomputed_metric_alloc);

void PDIplot_mapping(MappingData const& mapping_data);
