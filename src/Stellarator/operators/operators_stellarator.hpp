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

using MetricTensor = MetricTensorEvaluator<Tor3DToXYZ, CoordTor3D>;

using BstarOp = Bstar<Tor3DToXYZ, IdxRangeSpTor3DVpar, MetricTensor>;

using AdvecFieldVpar
        = AdvectionFieldVpar<Tor3DToXYZ, MetricTensor, IdxRangeTor3D, IdxRangeSpTor3DV2D, BstarOp>;

using AdvectionVpar = BslAdvection1D<
        GridVpar,
        IdxRangeSpTor3DV2D,
        IdxRangeSpTor3DV2D,
        SplineVparInterpolator,
        SplineVparInterpolator,
        EulerBuilder>;

} // namespace stellarator_operators
