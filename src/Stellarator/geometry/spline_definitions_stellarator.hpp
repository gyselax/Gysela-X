// SPDX-License-Identifier: MIT
#pragma once

// Include the tokamaxi spline definitions which provide all base spline types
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
struct BSplinesTor3 : ddc::NonUniformBSplines<Tor3, BSDegreeTor3>
{
};

// Tor3 boundary condition
ddc::SplineBuilderClosure constexpr SplineTor3Closure = ddc::SplineBuilderClosure::PERIODIC;

// Tor3 interpolation points
using SplineInterpPointsTor3 = ddcHelper::
        NonUniformInterpolationPoints<BSplinesTor3, SplineTor3Closure, SplineTor3Closure>;

// Tor3 BSpline index range
using IdxRangeBSTor3 = IdxRange<BSplinesTor3>;

using IdxRangeSplineTor2D =
        typename InterpolationBuilderTraits<SplineTor1Tor2Builder>::coeff_idx_range_type;

template <class... Dims>
using VectorSplineTor2DMem = DVectorFieldMem<IdxRangeSplineTor2D, VectorIndexSet<Dims...>>;
template <class... Dims>
using VectorSplineTor2D = DVectorField<IdxRangeSplineTor2D, VectorIndexSet<Dims...>>;
