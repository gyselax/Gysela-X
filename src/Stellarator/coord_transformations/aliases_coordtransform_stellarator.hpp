// SPDX-License-Identifier: MIT
#pragma once

#include "Bstar.hpp"
#include "geometry_stellarator.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "toroidal_axi_to_cartesian.hpp"

//-----------------------------------------------------
// --> Mapping
//-----------------------------------------------------
using Curvilinear2DToRZ = DiscreteMapping<Coord<Tor1, Tor2>, Coord<R, Z>, SplineTor1Tor2Evaluator>;
using ToroidalAxiToCartesianMapping = ToroidalAxiToCartesian<Curvilinear2DToRZ>;

//-----------------------------------------------------
// --> Bstar
//-----------------------------------------------------
using IdxRangeBstar = IdxRangeSpTor2DVpar;
using IdxBstar = typename IdxRangeBstar::discrete_element_type;
using BstarOp = Bstar<ToroidalAxiToCartesianMapping, IdxRangeBstar>;
