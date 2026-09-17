#pragma once
#include "polar_spline_builder_2d.hpp"
#include "polar_spline_builder_3d.hpp"

namespace detail {

template <
        class ExecSpace,
        class IdxRangeBSplines,
        class IdxRangeGrids,
        ddc::SplineSolver Solver,
        class DerivativeMethod,
        ddc::SplineBuilderClosure SplineTor1ClosureCentral,
        std::size_t LagrangeDegree = 3>
struct PolarSplineBuilderSelector;

template <
        class ExecSpace,
        class BSplines1,
        class BSplines2,
        class Grid1,
        class Grid2,
        ddc::SplineSolver Solver,
        class DerivativeMethod,
        ddc::SplineBuilderClosure SplineTor1ClosureCentral,
        std::size_t LagrangeDegree>
struct PolarSplineBuilderSelector<
        ExecSpace,
        IdxRange<BSplines1, BSplines2>,
        IdxRange<Grid1, Grid2>,
        Solver,
        DerivativeMethod,
        SplineTor1ClosureCentral,
        LagrangeDegree>
{
    using type = PolarSplineBuilder2D<
            ExecSpace,
            typename ExecSpace::memory_space,
            BSplines1,
            BSplines2,
            Grid1,
            Grid2,
            Solver,
            DerivativeMethod,
            SplineTor1ClosureCentral,
            LagrangeDegree>;
};

template <
        class ExecSpace,
        class BSplines1,
        class BSplines2,
        class BSplines3,
        class Grid1,
        class Grid2,
        class Grid3,
        ddc::SplineSolver Solver,
        class DerivativeMethod,
        ddc::SplineBuilderClosure SplineTor1ClosureCentral,
        std::size_t LagrangeDegree>
struct PolarSplineBuilderSelector<
        ExecSpace,
        IdxRange<BSplines1, BSplines2, BSplines3>,
        IdxRange<Grid1, Grid2, Grid3>,
        Solver,
        DerivativeMethod,
        SplineTor1ClosureCentral,
        LagrangeDegree>
{
    using type = PolarSplineBuilder3D<
            ExecSpace,
            typename ExecSpace::memory_space,
            BSplines1,
            BSplines2,
            BSplines3,
            Grid1,
            Grid2,
            Grid3,
            Solver,
            DerivativeMethod,
            SplineTor1ClosureCentral,
            LagrangeDegree>;
};

} // namespace detail

template <
        class ExecSpace,
        class IdxRangeBSplines,
        class IdxRangeGrids,
        ddc::SplineSolver Solver,
        class DerivativeMethod,
        ddc::SplineBuilderClosure SplineTor1ClosureCentral,
        std::size_t LagrangeDegree = 3>
using PolarSplineBuilder = typename detail::PolarSplineBuilderSelector<
        ExecSpace,
        IdxRangeBSplines,
        IdxRangeGrids,
        Solver,
        DerivativeMethod,
        SplineTor1ClosureCentral,
        LagrangeDegree>::type;
