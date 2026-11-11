// SPDX-License-Identifier: MIT
#pragma once

#include "Bstar.hpp"
#include "advection_field_parallel.hpp"
#include "advection_field_tor3d.hpp"
#include "advection_field_vpar.hpp"
#include "aliases_coordtransform_tokamaxi.hpp"
#include "bsl_advection_1d.hpp"
#include "bsl_advection_polar.hpp"
#include "euler.hpp"
#include "polar_foot_finder.hpp"
#include "rk2.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp"

namespace vlasov_tokamaxi {
using Mapping2D = Curvilinear2DToRZ;
using IdxRangeB = IdxRangeTor2D;
using IdxRangeSpTor2DMuAdvecVpar
        = ddc::replace_dim_of_t<IdxRangeSpTor2DV2D, GridVpar, ddc::Deriv<Vpar>>;

//-----------------------------------------------------
// --> Bstar
//-----------------------------------------------------
using IdxRangeBstar = IdxRangeSpTor2DVpar;
using IdxBstar = typename IdxRangeBstar::discrete_element_type;
using BstarOp = Bstar<ToroidalAxiToCartesianMapping, IdxRangeBstar>;

using AdvecFieldVpar = AdvectionFieldVpar<
        ToroidalAxiToCartesianMapping,
        MetricTensorEvaluator<ToroidalAxiToCartesianMapping, CoordTor2D>,
        IdxRangeTor2D,
        IdxRangeSpTor2DV2D>;

using AdvectionVpar = BslAdvection1D<
        GridVpar,
        IdxRangeSpTor2DV2D,
        IdxRangeSpTor2DV2D,
        SplineVparInterpolator,
        SplineVparInterpolator,
        EulerBuilder>;

using AdvecFieldTor2D = AdvectionFieldTor3D<
        ToroidalAxiToCartesianMapping,
        MetricTensorEvaluator<ToroidalAxiToCartesianMapping, CoordTor2D>,
        IdxRangeTor2D,
        IdxRangeSpV2DTor2D>;

using AdvecFieldTor2Dsplit = AdvectionFieldTor3D<
        ToroidalAxiToCartesianMapping,
        MetricTensorEvaluator<ToroidalAxiToCartesianMapping, CoordTor2D>,
        IdxRangeTor2D,
        IdxRangeSpTor2DV2D>;

using IdxRangeAdvecTor2D = IdxRangeSpV2DTor2D;
using SplineTor2DFootFinder = PolarFootFinder<
        FootFindingSpace::LOGICAL,
        AdvectionFieldSpace::LOGICAL,
        Mapping2D,
        IdxRangeAdvecTor2D,
        RK2Builder,
        SplineTor2DInterpolator>;
using AdvectionTor2D
        = BslAdvectionPolar<SplineTor2DFootFinder, Mapping2D, SplineTor2DFDistribInterpolator>;

using AdvecFieldParallel = AdvectionFieldParallel<
        ToroidalAxiToCartesianMapping,
        IdxRangeTor2D,
        IdxRangeSpV2DTor2D,
        IdxRangeTor2D>;
using AdvectionParallel = BslAdvection1D<
        GridTor2,
        IdxRangeSpV2DTor2D,
        IdxRangeSpV2DTor2D,
        SplineTor2Interpolator,
        SplineTor2Interpolator,
        RK2Builder>;
} // namespace vlasov_tokamaxi
