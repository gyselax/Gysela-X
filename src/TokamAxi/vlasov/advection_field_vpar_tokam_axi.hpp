// SPDX-License-Identifier: MIT
#pragma once

#include "advection_field_vpar.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "toroidal_metric_tensor_evaluator.hpp"

template class AdvectionFieldVpar<
        Curvilinear2DToRZ,
        IdxRangeTor2D,
        IdxRangeSpTor2DV2D,
        IdxRangeTor2D>;

namespace vlasov_vpar2dvpar {

using AdvecFieldVpar
        = AdvectionFieldVpar<Curvilinear2DToRZ, IdxRangeTor2D, IdxRangeSpTor2DV2D, IdxRangeTor2D>;

}
