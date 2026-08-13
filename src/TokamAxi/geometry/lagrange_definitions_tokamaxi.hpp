#pragma once
#include "geometry_tokamaxi.hpp"
#include "lagrange_basis_non_uniform.hpp"
#include "lagrange_basis_uniform.hpp"
#include "lagrange_interpolation.hpp"
#include "nd_identity_interpolation_builder.hpp"
#include "nd_lagrange_evaluator.hpp"

//-----------------------------------------------------
// --> Lagranges definition
//-----------------------------------------------------
// Lagranges definition
int constexpr LDegreeTor1 = 3;
int constexpr LDegreeTor2 = 3;
int constexpr LDegreeVpar = 3;

bool constexpr LUniformTor1 = false;
bool constexpr LUniformTor2 = true;
bool constexpr LUniformVpar = true;

template <class Dim, int LDegree, bool Uniform>
using LagrangeBasisSuperclass = std::conditional_t<
        Uniform,
        UniformLagrangeBasis<Dim, LDegree>,
        NonUniformLagrangeBasis<Dim, LDegree>>;

struct LagrangeBasisTor1 : LagrangeBasisSuperclass<Tor1, LDegreeTor1, LUniformTor1>
{
};
struct LagrangeBasisTor2 : LagrangeBasisSuperclass<Tor2, LDegreeTor2, LUniformTor2>
{
};
struct LagrangeBasisVpar : LagrangeBasisSuperclass<Vpar, LDegreeVpar, LUniformVpar>
{
};

using LagrangeVparExtrapolation = ExtrapolationRule::Constant_Constant;
using LagrangeTor2Extrapolation = ExtrapolationRule::Periodic;

// ---- IdxRange ----
using IdxRangeLTor1 = IdxRange<LagrangeBasisTor1>;
using IdxRangeLTor2 = IdxRange<LagrangeBasisTor2>;
using IdxRangeLTor1Tor2 = IdxRange<LagrangeBasisTor1, LagrangeBasisTor2>;

using DataType = double;
using LagrangeTor1Tor2Builder = NDIdentityInterpolationBuilder<
        Kokkos::DefaultExecutionSpace,
        Kokkos::DefaultExecutionSpace::memory_space,
        DataType,
        IdxRangeTor2D,
        IdxRangeLTor1Tor2>;
using LagrangeTor1Tor2FDistribBuilder = LagrangeTor1Tor2Builder;
using LagrangeTor1Tor2Evaluator = NDLagrangeEvaluator<
        LagrangeEvaluator<
                Kokkos::DefaultExecutionSpace,
                Kokkos::DefaultExecutionSpace::memory_space,
                DataType,
                LagrangeBasisTor1,
                GridTor1,
                ddc::ConstantExtrapolationRule<Tor1>,
                ddc::ConstantExtrapolationRule<Tor1>>,
        LagrangeEvaluator<
                Kokkos::DefaultExecutionSpace,
                Kokkos::DefaultExecutionSpace::memory_space,
                DataType,
                LagrangeBasisTor2,
                GridTor2,
                ddc::PeriodicExtrapolationRule<Tor2>,
                ddc::PeriodicExtrapolationRule<Tor2>>>;
using LagrangeTor1Tor2Evaluator_host = NDLagrangeEvaluator<
        LagrangeEvaluator<
                Kokkos::DefaultHostExecutionSpace,
                typename Kokkos::HostSpace,
                DataType,
                LagrangeBasisTor1,
                GridTor1,
                ddc::ConstantExtrapolationRule<Tor1>,
                ddc::ConstantExtrapolationRule<Tor1>>,
        LagrangeEvaluator<
                Kokkos::DefaultHostExecutionSpace,
                typename Kokkos::HostSpace,
                DataType,
                LagrangeBasisTor2,
                GridTor2,
                ddc::PeriodicExtrapolationRule<Tor2>,
                ddc::PeriodicExtrapolationRule<Tor2>>>;
using LagrangeTor1Tor2EvaluatorNullBound = NDLagrangeEvaluator<
        LagrangeEvaluator<
                Kokkos::DefaultExecutionSpace,
                Kokkos::DefaultExecutionSpace::memory_space,
                DataType,
                LagrangeBasisTor1,
                GridTor1,
                ddc::NullExtrapolationRule,
                ddc::NullExtrapolationRule>,
        LagrangeEvaluator<
                Kokkos::DefaultExecutionSpace,
                Kokkos::DefaultExecutionSpace::memory_space,
                DataType,
                LagrangeBasisTor2,
                GridTor2,
                ddc::PeriodicExtrapolationRule<Tor2>,
                ddc::PeriodicExtrapolationRule<Tor2>>>;
using LagrangeVparInterpolator = LagrangeInterpolator<
        Kokkos::DefaultExecutionSpace,
        LagrangeBasisVpar,
        GridVpar,
        LagrangeVparExtrapolation>;

// Tor2D spline representation
using LagrangeTor2DBuilder = LagrangeTor1Tor2Builder;
using LagrangeTor2DFDistribBuilder = LagrangeTor1Tor2FDistribBuilder;
using LagrangeTor2DEvaluator = LagrangeTor1Tor2Evaluator;
using LagrangeTor2DEvaluator_host = LagrangeTor1Tor2Evaluator_host;
using LagrangeTor2DEvaluatorNullBound = LagrangeTor1Tor2EvaluatorNullBound;

// 1D spline builder and evaluator in Tor2:
using LagrangeTor2Interpolator = LagrangeInterpolator<
        Kokkos::DefaultExecutionSpace,
        LagrangeBasisTor2,
        GridTor2,
        LagrangeTor2Extrapolation>;
