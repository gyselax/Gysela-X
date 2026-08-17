// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <iostream>
#include <sstream>

#include <ddc/ddc.hpp>

#include "aliases_coordtransform_tokamaxi.hpp"
#include "geometry_tokamaxi.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp"
#include "toroidal_axi_to_cartesian.hpp"

using std::cerr;
using std::cout;
using std::endl;

// Define a structure to describe the mapping
using ToroidalToCartesianMetricTensorEvaluator
        = MetricTensorEvaluator<ToroidalAxiToCartesianMapping, Coord<Rho, Theta>>;
struct MappingData
{
    SplineTor2DMem spline_R_alloc;
    SplineTor2DMem spline_Z_alloc;
    IdxRangeTor2D const idxrange_RZ_tor2D;
    const Curvilinear2DToRZ mapping_tor2d_to_RZ;
    const ToroidalAxiToCartesianMapping mapping_tor3d_to_cartesian;
    const ToroidalToCartesianMetricTensorEvaluator get_metric_tor3d_to_cartesian;
};


MappingData initialise_mapping_and_metric(
        SplineTor2DBuilder const& spline_builder_tor2d,
        SplineTor2DEvaluator const& spline_evaluator_tor2d,
        DConstFieldTor2D_host const& R_coord_alloc_host,
        DConstFieldTor2D_host const& Z_coord_alloc_host,
        ToroidalToCartesianMetricTensorEvaluator::StorageMemType& precomputed_metric_alloc);

void io_mapping(MappingData const& mapping_data);
