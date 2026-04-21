// SPDX-License-Identifier: MIT
#include "advection_field_vpar_impl.hpp"
#include "geometry_tokamaxi.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp" // Includes specialisation of the metric tensor

template class AdvectionFieldVpar<
        ToroidalAxiToCartesianMapping,
        IdxRangeTor2D,
        IdxRangeSpTor2DV2D,
        IdxRangeTor2D>;
