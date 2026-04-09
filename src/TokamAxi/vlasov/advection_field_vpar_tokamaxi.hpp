// SPDX-License-Identifier: MIT
#pragma once

#include "advection_field_vpar.hpp"
#include "spline_definitions_tokamaxi.hpp"

extern template class AdvectionFieldVpar<
        Toroidal3DToCartesian,
        IdxRangeTor2D,
        IdxRangeSpTor2DV2D,
        IdxRangeTor2D>;

namespace vlasov_vpar2dvpar {

using AdvecFieldVpar = AdvectionFieldVpar<
        Toroidal3DToCartesian,
        IdxRangeTor2D,
        IdxRangeSpTor2DV2D,
        IdxRangeTor2D>;

}
