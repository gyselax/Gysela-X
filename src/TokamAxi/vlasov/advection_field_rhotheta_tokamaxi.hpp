// SPDX-License-Identifier: MIT
#pragma once

#include "advection_field_tor2d.hpp"
#include "spline_definitions_tokamaxi.hpp"

extern template class AdvectionFieldTor2D<
        ToroidalAxiToCartesianMapping,
        IdxRangeTor2D,
        IdxRangeSpV2DTor2D,
        IdxRangeTor2D>;

namespace vlasov_vpar2dvpar {

using AdvecFieldTor2D = AdvectionFieldTor2D<
        ToroidalAxiToCartesianMapping,
        IdxRangeTor2D,
        IdxRangeSpV2DTor2D,
        IdxRangeTor2D>;

}
