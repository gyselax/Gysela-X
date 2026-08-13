// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/kernels/splines.hpp>

#include "coordinates_cartesian.hpp"
#include "coordinates_cylindrical.hpp"
#include "discrete_mapping.hpp"
#include "extrapolation_across_the_origin.hpp"
#include "geometry_tokamaxi.hpp"
#include "i_interpolation.hpp"
#include "polar_bsplines.hpp"
#include "polar_spline_builder_2d.hpp"
#include "polar_spline_interpolator.hpp"
#include "spline_interpolation.hpp"
#include "toroidal_axi_to_cartesian.hpp"

//-----------------------------------------------------
// --> Splines definition
//-----------------------------------------------------
// Splines definition
int constexpr BSDegreeTor1 = 3;
int constexpr BSDegreeTor2 = 3;
int constexpr BSDegreeVpar = 3;

bool constexpr BSUniformTor1 = false; //Polar splines require a closed knot sequence
bool constexpr BSUniformTor2 = true;
bool constexpr BSUniformVpar = true;

template <class Dim, int BSDegree, bool Uniform>
using BSplineSuperclass = std::conditional_t<
        Uniform,
        ddc::UniformBSplines<Dim, BSDegree>,
        ddc::NonUniformBSplines<Dim, BSDegree>>;

struct BSplinesTor1 : BSplineSuperclass<Tor1, BSDegreeTor1, BSUniformTor1>
{
};
struct BSplinesTor2 : BSplineSuperclass<Tor2, BSDegreeTor2, BSUniformTor2>
{
};
struct BSplinesVpar : BSplineSuperclass<Vpar, BSDegreeVpar, BSUniformVpar>
{
};

// Uncomment for Neumann boundary conditions around the o-point
//ddc::SplineBuilderClosure constexpr FDistribSplineTor1ClosureCentral
//        = ddc::SplineBuilderClosure::HOMOGENEOUS_HERMITE;
ddc::SplineBuilderClosure constexpr FDistribSplineTor1ClosureCentral
        = ddc::SplineBuilderClosure::HERMITE;
ddc::SplineBuilderClosure constexpr SplineTor1ClosureOuter = ddc::SplineBuilderClosure::HERMITE;
ddc::SplineBuilderClosure constexpr SplineTor2Closure = ddc::SplineBuilderClosure::PERIODIC;
ddc::SplineBuilderClosure constexpr SplineVparClosure
        = ddc::SplineBuilderClosure::HOMOGENEOUS_HERMITE;
using SplineVparExtrapolation = ExtrapolationRule::Constant_Constant;
using SplineTor2Extrapolation = ExtrapolationRule::Periodic;

using SplineInterpPointsR = ddcHelper::NonUniformInterpolationPoints<
        BSplinesTor1,
        FDistribSplineTor1ClosureCentral,
        SplineTor1ClosureOuter>;
using SplineInterpPointsTor2 = ddcHelper::
        NonUniformInterpolationPoints<BSplinesTor2, SplineTor2Closure, SplineTor2Closure>;
using SplineInterpPointsVpar = ddcHelper::
        NonUniformInterpolationPoints<BSplinesVpar, SplineVparClosure, SplineVparClosure>;

// ---- BSplines ----
using IdxRangeBSTor1 = IdxRange<BSplinesTor1>;
using IdxRangeBSTor2 = IdxRange<BSplinesTor2>;
using IdxRangeBSTor1Tor2 = IdxRange<BSplinesTor1, BSplinesTor2>;

// 2D spline builder and evaluator in Tor2D assuming that:
//  - Tor2D is (Tor1,Tor2)
using SplineTor1Tor2Builder = PolarSplineBuilder2D<
        Kokkos::DefaultExecutionSpace,
        typename Kokkos::DefaultExecutionSpace::memory_space,
        BSplinesTor1,
        BSplinesTor2,
        GridTor1,
        GridTor2,
        ddc::SplineSolver::LAPACK,
        CentralFDMPartialDerivative<IdxRange<GridTor1, GridTor2>, Tor1>,
        ddc::SplineBuilderClosure::HERMITE>;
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

using SplineTor2DFDistribInterpolator = PolarSplineInterpolator<
        Kokkos::DefaultExecutionSpace,
        IdxRange<BSplinesTor1, BSplinesTor2>,
        IdxRangeTor2D,
        CentralFDMPartialDerivative<IdxRange<GridTor1, GridTor2>, Tor1>,
        FDistribSplineTor1ClosureCentral,
        ddc::detail::TypeSeq<
                AcrossTheOriginExtrapolationRule<
                        BSplinesTor1,
                        BSplinesTor2>, // boundary at rho=rhomin
                ddc::ConstantExtrapolationRule<Tor1, Tor2>>, // boundary at rho=rhomax>>;
        ExtrapolationRule::Periodic>;

// 1D spline builder and evaluator in vpar direction
using SplineVparInterpolator = SplineInterpolator<
        Kokkos::DefaultExecutionSpace,
        IdxRange<BSplinesVpar>,
        IdxRangeVpar,
        SplineVparExtrapolation,
        SplineBoundaryClosures<SplineVparClosure, SplineVparClosure>>;

// Tor2D spline representation
using IdxRangeBSTor2D = IdxRangeBSTor1Tor2;
using SplineTor2DBuilder = SplineTor1Tor2Builder;
using SplineTor2DEvaluator = SplineTor1Tor2Evaluator;
using SplineTor2DEvaluator_host = SplineTor1Tor2Evaluator_host;
using SplineTor2DEvaluatorNullBound = SplineTor1Tor2EvaluatorNullBound;
using SplineTor2DMem = DFieldMem<IdxRangeBSTor2D>;
using SplineTor2D = DField<IdxRangeBSTor2D>;
using ConstSplineTor2D = DConstField<IdxRangeBSTor2D>;

// 1D spline builder and evaluator in Tor2:
using SplineTor2Interpolator = SplineInterpolator<
        Kokkos::DefaultExecutionSpace,
        IdxRange<BSplinesTor2>,
        IdxRangeTor2,
        SplineTor2Extrapolation,
        SplineBoundaryClosures<SplineTor2Closure, SplineTor2Closure>>;

template<class... Dims>
using VectorSplineTor2DMem = DVectorFieldMem<IdxRangeBSTor2D, VectorIndexSet<Dims...>>;
template<class... Dims>
using VectorSplineTor2D = DVectorField<IdxRangeBSTor2D, VectorIndexSet<Dims...>>;

//-----------------------------------------------------
// --> Mapping
//-----------------------------------------------------
using Curvilinear2DToRZ = DiscreteMapping<Coord<Tor1, Tor2>, Coord<R, Z>, SplineTor2DEvaluator>;
using ToroidalAxiToCartesianMapping = ToroidalAxiToCartesian<Curvilinear2DToRZ>;
