// SPDX-License-Identifier: MIT
#include "advection_field_rhotheta_impl.hpp"
#include "geometry_tokamaxi.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "toroidal_metric_tensor_evaluator.hpp" // Includes specialisation of the metric tensor

template class AdvectionFieldRhoTheta<
        Curvilinear2DToRZ,
        IdxRangeTor2D,
        IdxRangeSpV2DTor2D,
        IdxRangeTor2D>;
