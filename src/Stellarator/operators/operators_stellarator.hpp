// SPDX-License-Identifier: MIT
#pragma once
#include "Bstar.hpp"
#include "advection_field_vpar.hpp"
#include "aliases_coordtransform_stellarator.hpp"
#include "bsl_advection_1d.hpp"
#include "euler.hpp"
#include "geometry_stellarator.hpp"
#include "spline_definitions_stellarator.hpp"

namespace stellarator_operators {

using BstarOp = Bstar<Tor3DToXYZ, IdxRangeSpTor3DVpar>;

using AdvecFieldVpar = AdvectionFieldVpar<
        Tor3DToXYZ,
        MetricTensorEvaluator<Tor3DToXYZ, CoordTor3D>,
        IdxRangeTor3D,
        IdxRangeSpTor3DV2D>;

using AdvectionVpar = BslAdvection1D<
        GridVpar,
        IdxRangeSpTor3DV2D,
        IdxRangeSpTor3DV2D,
        SplineVparInterpolator,
        SplineVparInterpolator,
        EulerBuilder>;

} // namespace stellarator_operators
