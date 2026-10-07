// SPDX-License-Identifier: MIT
#pragma once

// Include the tokamaxi spline definitions which provide all base spline types
#include "geometry_stellarator.hpp"
#include "spline_definitions_tokamaxi.hpp"

/*
 * @file spline_definitions_stellarator.hpp
 *   Spline definitions extending tokamaxi splines for 5D stellarator geometry
 *   Adds only Tor3-specific spline definitions
 */

//-----------------------------------------------------
// Additional Tor3 spline definitions for stellarator
// (Tokamaxi already defines: Tor1, Tor2, Vpar, Mu splines, builders, evaluators, etc.)
//-----------------------------------------------------
// Tor3 spline degree
int constexpr BSDegreeTor3 = 3;

// Tor3 BSplines
struct BSplinesTor3 : ddc::NonUniformBSplines<Tor3, BSDegreeTor3, Tor3::PERIODIC>
{
};

// Tor3 boundary condition
ddc::SplineBuilderClosure constexpr SplineTor3Closure = ddc::SplineBuilderClosure::PERIODIC;

// Tor3 interpolation points
using SplineInterpPointsTor3 = ddcHelper::
        NonUniformInterpolationPoints<BSplinesTor3, SplineTor3Closure, SplineTor3Closure>;

// Tor3 BSpline index range
using IdxRangeBSTor3 = IdxRange<BSplinesTor3>;
using IdxRangeBSTor3D = IdxRange<BSplinesTor1, BSplinesTor2, BSplinesTor3>;

//TODO: Improve radial extrapolation conditions
//See: https://github.com/CExA-project/ddc/pull/1236
using SplineTor3DInterpolator = PolarSplineInterpolator<
        Kokkos::DefaultExecutionSpace,
        IdxRange<BSplinesTor1, BSplinesTor2, BSplinesTor3>,
        IdxRangeTor3D,
        CentralFDMPartialDerivative<IdxRange<GridTor1, GridTor2, GridTor3>, Tor1>,
        ddc::SplineBuilderClosure::HERMITE,
        ddc::detail::TypeSeq<
                ddc::NullExtrapolationRule, // boundary at rho=rhomin
                ddc::NullExtrapolationRule>>; // boundary at rho=rhomax
// Better extrapolation:
//ddc::detail::TypeSeq<
//        ddc::ConstantExtrapolationRule<Tor1, Tor2>, // boundary at rho=rhomin
//        ddc::ConstantExtrapolationRule<Tor1, Tor2>>>; // boundary at rho=rhomax
// Ideal extrapolation (matching Tokamak):
//ddc::detail::TypeSeq<
//        AcrossTheOriginExtrapolationRule<
//                BSplinesTor1,
//                BSplinesTor2>, // boundary at rho=rhomin
//        ddc::ConstantExtrapolationRule<Tor1, Tor2>>>; // boundary at rho=rhomax

using SplineTor3DEvaluator = typename SplineTor3DInterpolator::EvaluatorType;
