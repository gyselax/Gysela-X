#pragma once
#include "coordinates_cartesian.hpp"
#include "coordinates_cylindrical.hpp"
#include "lagrange_definitions_tokamaxi.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "toroidal_axi_to_cartesian.hpp"

using Tor1Tor2FDistribBuilder = SplineTor1Tor2FDistribBuilder;
using Tor1Tor2Builder = SplineTor1Tor2Builder;
using Tor1Tor2Evaluator = SplineTor1Tor2Evaluator;
using Tor1Tor2Evaluator_host = SplineTor1Tor2Evaluator_host;
using Tor1Tor2EvaluatorNullBound = SplineTor1Tor2EvaluatorNullBound;
//using VparInterpolator = SplineVparInterpolator;
using Tor2Interpolator = SplineTor2Interpolator;
using Tor2DBuilder = SplineTor2DBuilder;
using Tor2DFDistribBuilder = SplineTor2DFDistribBuilder;
using Tor2DEvaluator = SplineTor2DEvaluator;
using Tor2DEvaluator_host = SplineTor2DEvaluator_host;
using Tor2DEvaluatorNullBound = SplineTor2DEvaluatorNullBound;
//
//using SplineTor2DMem = DFieldMem<IdxRangeBSTor2D>;
//using SplineTor2D = DField<IdxRangeBSTor2D>;
//using ConstSplineTor2D = DConstField<IdxRangeBSTor2D>;

//using Tor1Tor2FDistribBuilder = LagrangeTor1Tor2FDistribBuilder;
//using Tor1Tor2Builder = LagrangeTor1Tor2Builder;
//using Tor1Tor2Evaluator = LagrangeTor1Tor2Evaluator;
//using Tor1Tor2Evaluator_host = LagrangeTor1Tor2Evaluator_host;
//using Tor1Tor2EvaluatorNullBound = LagrangeTor1Tor2EvaluatorNullBound;
using VparInterpolator = LagrangeVparInterpolator;
//using Tor2Interpolator = LagrangeTor2Interpolator;
//using Tor2DBuilder = LagrangeTor2DBuilder;
//using Tor2DFDistribBuilder = LagrangeTor2DFDistribBuilder;
//using Tor2DEvaluator = LagrangeTor2DEvaluator;
//using Tor2DEvaluator_host = LagrangeTor2DEvaluator_host;
//using Tor2DEvaluatorNullBound = LagrangeTor2DEvaluatorNullBound;

//-----------------------------------------------------
// --> Mapping
//-----------------------------------------------------
using Curvilinear2DToRZ = DiscretePoloidalCSSplineMapping<R, Z, SplineTor2DEvaluator, Tor1, Tor2>;
using ToroidalAxiToCartesianMapping = ToroidalAxiToCartesian<Curvilinear2DToRZ>;
