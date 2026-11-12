// SPDX-License-Identifier: MIT
#pragma once

#include "advection_field_parallel.hpp"
#include "aliases_coordtransform_tokamaxi.hpp"
#include "geometry_tokamaxi.hpp"
#include "operators_tokamaxi.hpp"

namespace tokamaxi_operators {
using AdvecFieldParallel = AdvectionFieldParallel<
        ToroidalAxiToCartesianMapping,
        IdxRangeTor2D,
        IdxRangeSpV2DTor2D,
        IdxRangeTor2D>;
} // namespace tokamaxi_operators
