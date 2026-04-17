// SPDX-License-Identifier: MIT
#include "advection_field_tor2d_impl.hpp"
#include "geometry_tokamaxi.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp" // Includes specialisation of the metric tensor

template class AdvectionFieldTor2D<
        ToroidalAxiToCartesianMapping,
        IdxRangeTor2D,
        IdxRangeSpV2DTor2D,
        IdxRangeTor2D>;
