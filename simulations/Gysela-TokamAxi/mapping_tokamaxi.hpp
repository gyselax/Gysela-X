// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <iostream>
#include <sstream>

#include <ddc/ddc.hpp>

#include "aliases_coordtransform_tokamaxi.hpp"
#include "geometry_tokamaxi.hpp"
#include "interpolator_definitions_tokamaxi.hpp"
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
    VectorCoeffTor2DMem<R, Z> coeff_RZ_alloc;
    IdxRangeTor2D const idxrange_RZ_tor2D;
    const Curvilinear2DToRZ mapping_tor2d_to_RZ;
    const ToroidalAxiToCartesianMapping mapping_tor3d_to_cartesian;
    const ToroidalToCartesianMetricTensorEvaluator get_metric_tor3d_to_cartesian;
};


MappingData initialise_mapping_and_metric(
        Tor2DInterpolator const& interpolator_tor2d,
        DConstFieldTor2D_host const& R_coord_alloc_host,
        DConstFieldTor2D_host const& Z_coord_alloc_host,
        ToroidalToCartesianMetricTensorEvaluator::StorageMemType& precomputed_metric_alloc);

void io_mapping(MappingData const& mapping_data);
