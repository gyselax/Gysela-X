// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/kernels/splines.hpp>

#include "coordinates_cartesian.hpp"
#include "coordinates_cylindrical.hpp"
#include "extrapolation_across_the_origin.hpp"
#include "geometry_tokamaxi.hpp"
#include "i_interpolation.hpp"
#include "polar_bsplines.hpp"
#include "spline_interpolation.hpp"
#include "toroidal_axi_to_cartesian.hpp"

//-----------------------------------------------------
// --> Splines definition
//-----------------------------------------------------
// Splines definition
int constexpr BSDegreeTor1 = 3;
int constexpr BSDegreeTor2 = 3;
int constexpr BSDegreeVpar = 3;
int constexpr BSDegreeMu = 3;

struct BSplinesTor1 : ddc::NonUniformBSplines<Tor1, BSDegreeTor1>
{
};
struct BSplinesTor2 : ddc::NonUniformBSplines<Tor2, BSDegreeTor2>
{
};
struct PolarBSplinesTor1Tor2 : PolarBSplines<BSplinesTor1, BSplinesTor2, 1>
{
};
struct BSplinesVpar : ddc::NonUniformBSplines<Vpar, BSDegreeVpar>
{
};
struct BSplinesMu : ddc::NonUniformBSplines<Mu, BSDegreeMu>
{
};
ddc::BoundCond constexpr SplineTor1Boundary = ddc::BoundCond::GREVILLE;
ddc::BoundCond constexpr SplineTor2Boundary = ddc::BoundCond::PERIODIC;
ddc::BoundCond constexpr SplineVparBoundary = ddc::BoundCond::HOMOGENEOUS_HERMITE;
ddc::BoundCond constexpr SplineMuBoundary = ddc::BoundCond::HERMITE;
ExtrapolationRule constexpr SplineVparExtrapolation = ExtrapolationRule::CONSTANT;

using SplineInterpPointsR = ddcHelper::
        NonUniformInterpolationPoints<BSplinesTor1, SplineTor1Boundary, SplineTor1Boundary>;
using SplineInterpPointsTor2 = ddcHelper::
        NonUniformInterpolationPoints<BSplinesTor2, SplineTor2Boundary, SplineTor2Boundary>;
using SplineInterpPointsVpar = ddcHelper::
        NonUniformInterpolationPoints<BSplinesVpar, SplineVparBoundary, SplineVparBoundary>;
using SplineInterpPointsMu
        = ddcHelper::NonUniformInterpolationPoints<BSplinesMu, SplineMuBoundary, SplineMuBoundary>;

// ---- BSplines ----
using IdxRangeBSTor1 = IdxRange<BSplinesTor1>;
using IdxRangeBSTor2 = IdxRange<BSplinesTor2>;
using IdxRangeBSTor1Tor2 = IdxRange<BSplinesTor1, BSplinesTor2>;

// 2D spline builder and evaluator in Tor2D assuming that:
//  - Tor2D is (Tor1,Tor2)
using SplineTor1Tor2Builder = ddc::SplineBuilder2D<
        Kokkos::DefaultExecutionSpace,
        typename Kokkos::DefaultExecutionSpace::memory_space,
        BSplinesTor1,
        BSplinesTor2,
        GridTor1,
        GridTor2,
        SplineTor1Boundary, // boundary at rho=rhomin
        SplineTor1Boundary, // boundary at rho=rhomax
        SplineTor2Boundary,
        SplineTor2Boundary,
        ddc::SplineSolver::LAPACK>;
using SplineTor1Tor2Evaluator = ddc::SplineEvaluator2D<
        Kokkos::DefaultExecutionSpace,
        typename Kokkos::DefaultExecutionSpace::memory_space,
        BSplinesTor1,
        BSplinesTor2,
        GridTor1,
        GridTor2,
        AcrossTheOriginExtrapolationRule<
                BSplinesTor1,
                BSplinesTor2>, // boundary at rho=rhomin
        ddc::ConstantExtrapolationRule<Tor1, Tor2>, // boundary at rho=rhomax
        ddc::PeriodicExtrapolationRule<Tor2>,
        ddc::PeriodicExtrapolationRule<Tor2>>;
using SplineTor1Tor2Evaluator_host = ddc::SplineEvaluator2D<
        Kokkos::DefaultHostExecutionSpace,
        typename Kokkos::HostSpace,
        BSplinesTor1,
        BSplinesTor2,
        GridTor1,
        GridTor2,
        AcrossTheOriginExtrapolationRule<
                BSplinesTor1,
                BSplinesTor2>, // boundary at rho=rmin
        ddc::ConstantExtrapolationRule<Tor1, Tor2>, // boundary at rho=rhomax
        ddc::PeriodicExtrapolationRule<Tor2>,
        ddc::PeriodicExtrapolationRule<Tor2>>;

using SplineTor1Tor2EvaluatorNullBound = ddc::SplineEvaluator2D<
        Kokkos::DefaultExecutionSpace,
        typename Kokkos::DefaultExecutionSpace::memory_space,
        BSplinesTor1,
        BSplinesTor2,
        GridTor1,
        GridTor2,
        AcrossTheOriginExtrapolationRule<
                BSplinesTor1,
                BSplinesTor2>, // boundary at rho=rhomin
        ddc::NullExtrapolationRule, // boundary at rho=rhomax
        ddc::PeriodicExtrapolationRule<Tor2>,
        ddc::PeriodicExtrapolationRule<Tor2>>;

// 1D spline builder and evaluator in vpar direction
using SplineVparInterpolator = SplineInterpolator<
        Kokkos::DefaultExecutionSpace,
        BSplinesVpar,
        GridVpar,
        SplineVparExtrapolation,
        SplineVparExtrapolation,
        SplineVparBoundary,
        SplineVparBoundary>;

// 1D spline builder and evaluator in mu direction
using SplineMuBuilder = ddc::SplineBuilder<
        Kokkos::DefaultExecutionSpace,
        Kokkos::DefaultExecutionSpace::memory_space,
        BSplinesMu,
        GridMu,
        SplineMuBoundary,
        SplineMuBoundary,
        ddc::SplineSolver::LAPACK>;


// Tor2D spline representation
using IdxRangeBSTor2D = IdxRangeBSTor1Tor2;
using SplineTor2DBuilder = SplineTor1Tor2Builder;
using SplineTor2DEvaluator = SplineTor1Tor2Evaluator;
using SplineTor2DEvaluator_host = SplineTor1Tor2Evaluator_host;
using SplineTor2DEvaluatorNullBound = SplineTor1Tor2EvaluatorNullBound;
using SplineTor2DMem = DFieldMem<IdxRangeBSTor2D>;
using SplineTor2D = DField<IdxRangeBSTor2D>;
using ConstSplineTor2D = DConstField<IdxRangeBSTor2D>;

//-----------------------------------------------------
// --> Mapping
//-----------------------------------------------------
using Curvilinear2DToRZ = DiscretePoloidalCSSplineMapping<R, Z, SplineTor2DEvaluator, Tor1, Tor2>;
using ToroidalAxiToCartesianMapping = ToroidalAxiToCartesian<Curvilinear2DToRZ>;
