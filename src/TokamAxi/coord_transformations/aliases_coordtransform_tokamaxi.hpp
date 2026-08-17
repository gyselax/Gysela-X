// SPDX-License-Identifier: MIT
#pragma once

#include "Bstar.hpp"
#include "geometry_tokamaxi.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "toroidal_axi_to_cartesian.hpp"

//-----------------------------------------------------
// --> Mapping
//-----------------------------------------------------
using Curvilinear2DToRZ = DiscretePoloidalCSSplineMapping<R, Z, SplineTor2DEvaluator, Tor1, Tor2>;
using ToroidalAxiToCartesianMapping = ToroidalAxiToCartesian<Curvilinear2DToRZ>;

//-----------------------------------------------------
// --> Bstar
//-----------------------------------------------------
using IdxRangeBstar = IdxRangeSpTor2DVpar;
using IdxBstar = typename IdxRangeBstar::discrete_element_type;
using BstarOp = Bstar<ToroidalAxiToCartesianMapping, IdxRangeBstar>;