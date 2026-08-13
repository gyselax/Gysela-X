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
using LagrangeTor2DInterpolator = LagrangeInterpolator<
        Kokkos::DefaultExecutionSpace,
        IdxRange<LagrangeBasisTor1, LagrangeBasisTor2>,
        IdxRangeTor2D,
        ExtrapolationRule::Null_Null,
        ExtrapolationRule::Periodic>;
using LagrangeTor1Tor2Builder = typename LagrangeTor2DInterpolator::BuilderType;
using LagrangeTor1Tor2Evaluator = typename LagrangeTor2DInterpolator::EvaluatorType;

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

using LagrangeTor2DBuilder = LagrangeTor1Tor2Builder;
using LagrangeTor2DEvaluator = LagrangeTor1Tor2Evaluator;

// 1D builder and evaluator in Tor2:
using LagrangeTor2Interpolator = LagrangeInterpolator<
        Kokkos::DefaultExecutionSpace,
        LagrangeBasisTor2,
        GridTor2,
        LagrangeTor2Extrapolation>;

// 1D builder and evaluator in Vpar:
using LagrangeVparInterpolator = LagrangeInterpolator<
        Kokkos::DefaultExecutionSpace,
        LagrangeBasisVpar,
        GridVpar,
        LagrangeVparExtrapolation>;
