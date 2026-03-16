// SPDX-License-Identifier: MIT
#pragma once

#include "advection_field_rhotheta.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "toroidal_metric_tensor_evaluator.hpp"

template class AdvectionFieldRhoTheta<
        Curvilinear2DToRZ,
        IdxRangeTor2D,
        IdxRangeSpV2DTor2D,
        IdxRangeTor2D>;

namespace vlasov_vpar2dvpar {

using AdvecFieldTor2D = AdvectionFieldRhoTheta<
        Curvilinear2DToRZ,
        IdxRangeTor2D,
        IdxRangeSpV2DTor2D,
        IdxRangeTor2D>;

}
