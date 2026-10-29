// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/kernels/splines.hpp>

#include "coordinates_cartesian.hpp"
#include "coordinates_cylindrical.hpp"
#include "discrete_mapping.hpp"
#include "extrapolation_across_the_origin.hpp"
#include "geometry_tokamak.hpp"
#include "i_interpolation.hpp"
#include "polar_bsplines.hpp"
#include "polar_spline_builder_2d.hpp"
#include "polar_spline_interpolator.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "spline_interpolation.hpp"

//-----------------------------------------------------
// --> Splines definition
//-----------------------------------------------------
// Splines definition
int constexpr BSDegreeTor3 = 3;

bool constexpr BSUniformTor3 = true;

struct BSplinesTor3 : BSplineSuperclass<Tor3, BSDegreeTor3, BSUniformTor3>
{
};

ddc::SplineBuilderClosure constexpr SplineTor3Closure = ddc::SplineBuilderClosure::PERIODIC;
using SplineTor3Extrapolation = ExtrapolationRule::Periodic;

using SplineInterpPointsTor3 = ddcHelper::
        NonUniformInterpolationPoints<BSplinesTor3, SplineTor3Closure, SplineTor3Closure>;

// ---- BSplines ----
using IdxRangeBSTor3 = IdxRange<BSplinesTor3>;

// 1D spline builder and evaluator in phi direction
using SplineTor3Interpolator = SplineInterpolator<
        Kokkos::DefaultExecutionSpace,
        IdxRange<BSplinesTor3>,
        IdxRangeTor3,
        SplineTor3Extrapolation,
        SplineBoundaryClosures<SplineTor3Closure, SplineTor3Closure>>;
