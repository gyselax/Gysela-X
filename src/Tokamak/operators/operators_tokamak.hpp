// SPDX-License-Identifier: MIT
#pragma once
#include "Bstar.hpp"
#include "advection_field_tor3d.hpp"
#include "advection_field_vpar.hpp"
#include "aliases_coordtransform_tokamaxi.hpp"
#include "bsl_advection_1d.hpp"
#include "bsl_advection_polar.hpp"
#include "euler.hpp"
#include "geometry_tokamak.hpp"
#include "polar_foot_finder.hpp"
#include "rk2.hpp"
#include "spline_definitions_tokamak.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp"

namespace tokamak_operators {

using BstarOp = Bstar<ToroidalAxiToCartesianMapping, IdxRangeSpTor2DVpar>;

using AdvecFieldVpar = AdvectionFieldVpar<
        ToroidalAxiToCartesianMapping,
        MetricTensorEvaluator<ToroidalAxiToCartesianMapping, CoordTor2D>,
        IdxRangeTor2D,
        IdxRangeSpTor3DV2D>;

using AdvectionVpar = BslAdvection1D<
        GridVpar,
        IdxRangeSpTor3DV2D,
        IdxRangeSpTor3DV2D,
        SplineVparInterpolator,
        SplineVparInterpolator,
        EulerBuilder>;

using AdvecFieldTor2D = AdvectionFieldTor3D<
        ToroidalAxiToCartesianMapping,
        MetricTensorEvaluator<ToroidalAxiToCartesianMapping, CoordTor2D>,
        IdxRangeTor2D,
        IdxRangeSpV2DTor3D>;

using AdvecFieldTor2Dsplit = AdvectionFieldTor3D<
        ToroidalAxiToCartesianMapping,
        MetricTensorEvaluator<ToroidalAxiToCartesianMapping, CoordTor2D>,
        IdxRangeTor2D,
        IdxRangeSpTor3DV2D>;

using IdxRangeAdvecTor2D = IdxRangeSpV2DTor3D;
using SplineTor2DFootFinder = PolarFootFinder<
        FootFindingSpace::LOGICAL,
        AdvectionFieldSpace::LOGICAL,
        Curvilinear2DToRZ,
        IdxRangeSpV2DTor3D,
        RK2Builder,
        SplineTor2DInterpolator>;
using AdvectionTor2D = BslAdvectionPolar<
        SplineTor2DFootFinder,
        Curvilinear2DToRZ,
        SplineTor2DFDistribInterpolator>;

using AdvecFieldTor3 = AdvectionFieldTor3D<
        ToroidalAxiToCartesianMapping,
        MetricTensorEvaluator<ToroidalAxiToCartesianMapping, CoordTor2D>,
        IdxRangeTor2D,
        IdxRangeSpV2DTor3D>;
using AdvectionTor3 = BslAdvection1D<
        GridTor3,
        IdxRangeSpV2DTor3D,
        IdxRangeSpV2DTor3D,
        SplineTor3Interpolator,
        SplineTor3Interpolator,
        EulerBuilder>;
} // namespace tokamak_operators
