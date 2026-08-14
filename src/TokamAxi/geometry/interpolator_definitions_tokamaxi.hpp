#pragma once
#include "coordinates_cartesian.hpp"
#include "coordinates_cylindrical.hpp"
#include "lagrange_definitions_tokamaxi.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "toroidal_axi_to_cartesian.hpp"

constexpr bool is_spline_interpolation = false;


using Tor2DInterpolator = std::
        conditional_t<is_spline_interpolation, SplineTor2DInterpolator, LagrangeTor2DInterpolator>;
using Tor2DFDistribInterpolator = std::conditional_t<
        is_spline_interpolation,
        SplineTor2DFDistribInterpolator,
        LagrangeTor2DInterpolator>;
using Tor1Tor2Builder = std::
        conditional_t<is_spline_interpolation, SplineTor1Tor2Builder, LagrangeTor1Tor2Builder>;
using Tor1Tor2Evaluator = std::
        conditional_t<is_spline_interpolation, SplineTor1Tor2Evaluator, LagrangeTor1Tor2Evaluator>;
using Tor2DBuilder
        = std::conditional_t<is_spline_interpolation, SplineTor2DBuilder, LagrangeTor2DBuilder>;
using Tor2DEvaluator
        = std::conditional_t<is_spline_interpolation, SplineTor2DEvaluator, LagrangeTor2DEvaluator>;

using Tor2Interpolator = std::
        conditional_t<is_spline_interpolation, SplineTor2Interpolator, LagrangeTor2Interpolator>;
using VparInterpolator = std::
        conditional_t<is_spline_interpolation, SplineVparInterpolator, LagrangeVparInterpolator>;

using IdxRangeCoeffTor2D = typename InterpolationBuilderTraits<Tor1Tor2Builder>::coeff_idx_range_type;

template <class... Dims>
using VectorCoeffTor2DMem = DVectorFieldMem<IdxRangeCoeffTor2D, VectorIndexSet<Dims...>>;
template <class... Dims>
using VectorCoeffTor2D = DVectorField<IdxRangeCoeffTor2D, VectorIndexSet<Dims...>>;

//-----------------------------------------------------
// --> Mapping
//-----------------------------------------------------
using Curvilinear2DToRZ = DiscreteMapping<Coord<Tor1, Tor2>, Coord<R, Z>, Tor2DEvaluator>;
using ToroidalAxiToCartesianMapping = ToroidalAxiToCartesian<Curvilinear2DToRZ>;
