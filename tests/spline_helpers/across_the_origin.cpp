#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "extrapolation_across_the_origin.hpp"
#include "math_tools.hpp"

namespace {

struct R
{
    static constexpr bool PERIODIC = false;
};

struct Theta
{
    static constexpr bool PERIODIC = true;
};

struct BSplinesR : ddc::NonUniformBSplines<R, 3, R::PERIODIC>
{
};

struct BSplinesTheta : ddc::UniformBSplines<Theta, 3, Theta::PERIODIC>
{
};

struct BSplinesRRefined : ddc::NonUniformBSplines<R, 3, R::PERIODIC>
{
};

struct BSplinesThetaRefined : ddc::UniformBSplines<Theta, 3, Theta::PERIODIC>
{
};

struct BSplinesRUniform : ddc::UniformBSplines<R, 3, R::PERIODIC>
{
};

struct BSplinesRUniformRefined : ddc::UniformBSplines<R, 3, R::PERIODIC>
{
};


ddc::SplineBuilderClosure constexpr SplineRClosure = ddc::SplineBuilderClosure::GREVILLE;
ddc::SplineBuilderClosure constexpr SplineThetaClosure = ddc::SplineBuilderClosure::PERIODIC;

using SplineInterpPointsR
        = ddc::GrevilleInterpolationPoints<BSplinesR, SplineRClosure, SplineRClosure>;
using SplineInterpPointsTheta
        = ddc::GrevilleInterpolationPoints<BSplinesTheta, SplineThetaClosure, SplineThetaClosure>;

using SplineInterpPointsRRefined
        = ddc::GrevilleInterpolationPoints<BSplinesRRefined, SplineRClosure, SplineRClosure>;
using SplineInterpPointsThetaRefined = ddc::
        GrevilleInterpolationPoints<BSplinesThetaRefined, SplineThetaClosure, SplineThetaClosure>;

using SplineInterpPointsRUniform
        = ddc::GrevilleInterpolationPoints<BSplinesRUniform, SplineRClosure, SplineRClosure>;

// --- Discrete dimensions
struct GridR : SplineInterpPointsR::interpolation_discrete_dimension_type
{
};
struct GridTheta : SplineInterpPointsTheta::interpolation_discrete_dimension_type
{
};

struct GridRRefined : SplineInterpPointsRRefined::interpolation_discrete_dimension_type
{
};
struct GridThetaRefined : SplineInterpPointsThetaRefined::interpolation_discrete_dimension_type
{
};

using SplineRThetaBuilder = ddc::SplineBuilder2D<
        Kokkos::DefaultExecutionSpace,
        typename Kokkos::DefaultExecutionSpace::memory_space,
        BSplinesR,
        BSplinesTheta,
        GridR,
        GridTheta,
        SplineRClosure, // boundary at r=0
        SplineRClosure, // boundary at rmax
        SplineThetaClosure,
        SplineThetaClosure,
        ddc::SplineSolver::LAPACK>;

using SplineRThetaEvaluator = ddc::SplineEvaluatorND<
        Kokkos::DefaultExecutionSpace,
        typename Kokkos::DefaultExecutionSpace::memory_space,
        ddc::detail::TypeSeq<BSplinesR, BSplinesTheta>,
        ddc::detail::TypeSeq<GridR, GridTheta>,
        ddc::detail::TypeSeq<
                AcrossTheOriginExtrapolationRule<
                        BSplinesR,
                        BSplinesTheta>, // boundary at r=0
                ddc::NullExtrapolationRule, // boundary at rmax
                ddc::PeriodicExtrapolationRule<Theta>,
                ddc::PeriodicExtrapolationRule<Theta>>>;

using SplineRThetaBuilderRefined = ddc::SplineBuilder2D<
        Kokkos::DefaultExecutionSpace,
        typename Kokkos::DefaultExecutionSpace::memory_space,
        BSplinesRRefined,
        BSplinesThetaRefined,
        GridRRefined,
        GridThetaRefined,
        SplineRClosure, // boundary at r=0
        SplineRClosure, // boundary at rmax
        SplineThetaClosure,
        SplineThetaClosure,
        ddc::SplineSolver::LAPACK>;

using SplineRThetaEvaluatorRefined = ddc::SplineEvaluatorND<
        Kokkos::DefaultExecutionSpace,
        typename Kokkos::DefaultExecutionSpace::memory_space,
        ddc::detail::TypeSeq<BSplinesRRefined, BSplinesThetaRefined>,
        ddc::detail::TypeSeq<GridRRefined, GridThetaRefined>,
        ddc::detail::TypeSeq<
                AcrossTheOriginExtrapolationRule<
                        BSplinesRRefined,
                        BSplinesThetaRefined>, // boundary at r=0
                ddc::NullExtrapolationRule, // boundary at rmax
                ddc::PeriodicExtrapolationRule<Theta>,
                ddc::PeriodicExtrapolationRule<Theta>>>;

using SplineRThetaBuilderUniform = ddc::SplineBuilder2D<
        Kokkos::DefaultExecutionSpace,
        typename Kokkos::DefaultExecutionSpace::memory_space,
        BSplinesRUniform,
        BSplinesTheta,
        GridR,
        GridTheta,
        SplineRClosure, // boundary at r=0
        SplineRClosure, // boundary at rmax
        SplineThetaClosure,
        SplineThetaClosure,
        ddc::SplineSolver::LAPACK>;

using SplineRThetaEvaluatorUniform = ddc::SplineEvaluatorND<
        Kokkos::DefaultExecutionSpace,
        typename Kokkos::DefaultExecutionSpace::memory_space,
        ddc::detail::TypeSeq<BSplinesRUniform, BSplinesTheta>,
        ddc::detail::TypeSeq<GridR, GridTheta>,
        ddc::detail::TypeSeq<
                AcrossTheOriginExtrapolationRule<
                        BSplinesRUniform,
                        BSplinesTheta>, // boundary at r=0
                ddc::NullExtrapolationRule, // boundary at rmax
                ddc::PeriodicExtrapolationRule<Theta>,
                ddc::PeriodicExtrapolationRule<Theta>>>;

KOKKOS_INLINE_FUNCTION double test_polynomial(double r)
{
    return 4.5 * r * r - 3.2;
}

KOKKOS_FUNCTION double test_func(ddc::Coordinate<R, Theta> pos)
{
    double const r = ddc::get<R>(pos);
    double const theta = ddc::get<Theta>(pos);

    double const x = r * Kokkos::cos(theta);
    double const y = r * Kokkos::sin(theta);

    return Kokkos::cos(2 * Kokkos::numbers::pi * (x + 0.001))
           * Kokkos::cos(2 * Kokkos::numbers::pi * (y + 0.0007));
}

void test_exact_for_polynomial()
{
    std::vector<Coord<R>> r_breakpoints(10);
    for (int i(0); i < 10; ++i) {
        r_breakpoints[i] = Coord<R>(0.1 * (i + 1));
    }
    ddc::init_discrete_space<BSplinesR>(r_breakpoints);
    ddc::init_discrete_space<GridR>(SplineInterpPointsR::template get_sampling<GridR>());
    ddc::init_discrete_space<
            BSplinesTheta>(Coord<Theta>(0.0), Coord<Theta>(2 * M_PI), IdxStep<GridTheta>(5));
    ddc::init_discrete_space<GridTheta>(
            SplineInterpPointsTheta::template get_sampling<GridTheta>());

    IdxRange<GridR, GridTheta> idx_range(
            SplineInterpPointsR::template get_domain<GridR>(),
            SplineInterpPointsTheta::template get_domain<GridTheta>());

    AcrossTheOriginExtrapolationRule<BSplinesR, BSplinesTheta> rmin_rule;
    ddc::NullExtrapolationRule rmax_rule;
    ddc::PeriodicExtrapolationRule<Theta> theta_rule;
    SplineRThetaBuilder builder(idx_range);
    SplineRThetaEvaluator evaluator(rmin_rule, rmax_rule, theta_rule, theta_rule);

    DFieldMem<IdxRange<GridR, GridTheta>> func_vals_mem(idx_range);
    DField<IdxRange<GridR, GridTheta>> func_vals(func_vals_mem);
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idx_range,
            KOKKOS_LAMBDA(Idx<GridR, GridTheta> idx) {
                Idx<GridR> idx_r(idx);
                double r = ddc::coordinate(idx_r);
                func_vals(idx) = test_polynomial(r);
            });

    DFieldMem<IdxRange<BSplinesR, BSplinesTheta>> spline_mem(get_spline_idx_range(builder));
    DField<IdxRange<BSplinesR, BSplinesTheta>> spline(spline_mem);

    builder(spline, get_const_field(func_vals));

    double r = 0.05;
    double val = 0;
    Kokkos::parallel_reduce(
            "test r=0.05",
            1,
            KOKKOS_LAMBDA(const int i, double& local_val) {
                local_val = evaluator(Coord<R, Theta>(r, 0.1), get_const_field(spline));
            },
            val);
    ASSERT_NEAR(val, test_polynomial(r), 1e-13);

    r = 0.00;
    val = 0;
    Kokkos::parallel_reduce(
            "test r=0.00",
            1,
            KOKKOS_LAMBDA(const int i, double& local_val) {
                local_val = evaluator(Coord<R, Theta>(r, 0.1), get_const_field(spline));
            },
            val);
    ASSERT_NEAR(val, test_polynomial(r), 1e-13);

    r = 0.0324;
    val = 0;
    Kokkos::parallel_reduce(
            "test r=0.0324",
            1,
            KOKKOS_LAMBDA(const int i, double& local_val) {
                local_val = evaluator(Coord<R, Theta>(r, 0.1), get_const_field(spline));
            },
            val);
    ASSERT_NEAR(val, test_polynomial(r), 1e-13);
}

void test_uniform_exact_for_polynomial()
{
    ddc::init_discrete_space<
            BSplinesRUniform>(Coord<R>(0.1), Coord<R>(2 * M_PI), IdxStep<GridTheta>(10));
    ddc::init_discrete_space<GridR>(SplineInterpPointsRUniform::template get_sampling<GridR>());
    ddc::init_discrete_space<
            BSplinesTheta>(Coord<Theta>(0.0), Coord<Theta>(2 * M_PI), IdxStep<GridTheta>(5));
    ddc::init_discrete_space<GridTheta>(
            SplineInterpPointsTheta::template get_sampling<GridTheta>());

    IdxRange<GridR, GridTheta> idx_range(
            SplineInterpPointsRUniform::template get_domain<GridR>(),
            SplineInterpPointsTheta::template get_domain<GridTheta>());

    AcrossTheOriginExtrapolationRule<BSplinesRUniform, BSplinesTheta> rmin_rule;
    ddc::NullExtrapolationRule rmax_rule;
    ddc::PeriodicExtrapolationRule<Theta> theta_rule;
    SplineRThetaBuilderUniform builder(idx_range);
    SplineRThetaEvaluatorUniform evaluator(rmin_rule, rmax_rule, theta_rule, theta_rule);

    DFieldMem<IdxRange<GridR, GridTheta>> func_vals_mem(idx_range);
    DField<IdxRange<GridR, GridTheta>> func_vals(func_vals_mem);
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idx_range,
            KOKKOS_LAMBDA(Idx<GridR, GridTheta> idx) {
                Idx<GridR> idx_r(idx);
                double r = ddc::coordinate(idx_r);
                func_vals(idx) = test_polynomial(r);
            });

    DFieldMem<IdxRange<BSplinesRUniform, BSplinesTheta>> spline_mem(get_spline_idx_range(builder));
    DField<IdxRange<BSplinesRUniform, BSplinesTheta>> spline(spline_mem);

    builder(spline, get_const_field(func_vals));

    double r = 0.05;
    double val = 0;
    Kokkos::parallel_reduce(
            "test r=0.05",
            1,
            KOKKOS_LAMBDA(const int i, double& local_val) {
                local_val = evaluator(Coord<R, Theta>(r, 0.1), get_const_field(spline));
            },
            val);
    ASSERT_NEAR(val, test_polynomial(r), 1e-13);

    r = 0.00;
    val = 0;
    Kokkos::parallel_reduce(
            "test r=0.00",
            1,
            KOKKOS_LAMBDA(const int i, double& local_val) {
                local_val = evaluator(Coord<R, Theta>(r, 0.1), get_const_field(spline));
            },
            val);
    ASSERT_NEAR(val, test_polynomial(r), 1e-13);

    r = 0.0324;
    val = 0;
    Kokkos::parallel_reduce(
            "test r=0.0324",
            1,
            KOKKOS_LAMBDA(const int i, double& local_val) {
                local_val = evaluator(Coord<R, Theta>(r, 0.1), get_const_field(spline));
            },
            val);
    ASSERT_NEAR(val, test_polynomial(r), 1e-13);
}

void test_convergence()
{
    int npoints_r(20);
    int npoints_theta = npoints_r * 2;
    std::vector<Coord<R>> r_breakpoints(npoints_r);
    for (int i(0); i < npoints_r; ++i) {
        r_breakpoints[i] = Coord<R>(1.0 / (npoints_r - 0.5) * (0.5 + i));
    }
    ddc::init_discrete_space<BSplinesR>(r_breakpoints);
    ddc::init_discrete_space<GridR>(SplineInterpPointsR::template get_sampling<GridR>());
    ddc::init_discrete_space<BSplinesTheta>(
            Coord<Theta>(0.0),
            Coord<Theta>(2 * M_PI),
            IdxStep<GridTheta>(npoints_theta));
    ddc::init_discrete_space<GridTheta>(
            SplineInterpPointsTheta::template get_sampling<GridTheta>());

    IdxRange<GridR, GridTheta> idx_range(
            SplineInterpPointsR::template get_domain<GridR>(),
            SplineInterpPointsTheta::template get_domain<GridTheta>());

    AcrossTheOriginExtrapolationRule<BSplinesR, BSplinesTheta> rmin_rule;
    ddc::NullExtrapolationRule rmax_rule;
    ddc::PeriodicExtrapolationRule<Theta> theta_rule;
    SplineRThetaBuilder builder(idx_range);
    SplineRThetaEvaluator evaluator(rmin_rule, rmax_rule, theta_rule, theta_rule);

    DFieldMem<IdxRange<GridR, GridTheta>> func_vals_mem(idx_range);
    DField<IdxRange<GridR, GridTheta>> func_vals(func_vals_mem);
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idx_range,
            KOKKOS_LAMBDA(Idx<GridR, GridTheta> idx) {
                func_vals(idx) = test_func(ddc::coordinate(idx));
            });

    DFieldMem<IdxRange<BSplinesR, BSplinesTheta>> spline_mem(get_spline_idx_range(builder));
    DField<IdxRange<BSplinesR, BSplinesTheta>> spline(spline_mem);

    builder(spline, get_const_field(func_vals));

    npoints_r *= 2;
    npoints_theta = npoints_r * 2;
    // Refined results
    std::vector<Coord<R>> r_breakpoints_refined(npoints_r);
    for (int i(0); i < npoints_r; ++i) {
        r_breakpoints_refined[i] = Coord<R>(1.0 / (npoints_r - 0.5) * (0.5 + i));
    }
    ddc::init_discrete_space<BSplinesRRefined>(r_breakpoints_refined);
    ddc::init_discrete_space<GridRRefined>(
            SplineInterpPointsRRefined::template get_sampling<GridRRefined>());
    ddc::init_discrete_space<BSplinesThetaRefined>(
            Coord<Theta>(0.0),
            Coord<Theta>(2 * M_PI),
            IdxStep<GridTheta>(npoints_theta));
    ddc::init_discrete_space<GridThetaRefined>(
            SplineInterpPointsThetaRefined::template get_sampling<GridThetaRefined>());

    IdxRange<GridRRefined, GridThetaRefined> idx_range_refined(
            SplineInterpPointsRRefined::template get_domain<GridRRefined>(),
            SplineInterpPointsThetaRefined::template get_domain<GridThetaRefined>());

    AcrossTheOriginExtrapolationRule<BSplinesRRefined, BSplinesThetaRefined> rmin_rule_refined;
    SplineRThetaBuilderRefined builder_refined(idx_range_refined);
    SplineRThetaEvaluatorRefined
            evaluator_refined(rmin_rule_refined, rmax_rule, theta_rule, theta_rule);

    DFieldMem<IdxRange<GridRRefined, GridThetaRefined>> func_vals_refined_mem(idx_range_refined);
    DField<IdxRange<GridRRefined, GridThetaRefined>> func_vals_refined(func_vals_refined_mem);
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idx_range_refined,
            KOKKOS_LAMBDA(Idx<GridRRefined, GridThetaRefined> idx) {
                func_vals_refined(idx) = test_func(ddc::coordinate(idx));
            });

    DFieldMem<IdxRange<BSplinesRRefined, BSplinesThetaRefined>> spline_refined_mem(
            get_spline_idx_range(builder_refined));
    DField<IdxRange<BSplinesRRefined, BSplinesThetaRefined>> spline_refined(spline_refined_mem);

    builder_refined(spline_refined, get_const_field(func_vals_refined));

    // Check that some convergence is seen. The exact order depends on the shape of the
    // function at the point. As a result we only test that we converge not the rate of
    // convergence.
    ddc::Coordinate<R, Theta> pos(0.0, 0.0);
    double val = 0;
    double val_refined = 0;
    Kokkos::parallel_reduce(
            "test pos=(0.0,0.0)",
            1,
            KOKKOS_LAMBDA(const int i, double& local_val) {
                local_val = evaluator(pos, get_const_field(spline));
            },
            val);
    Kokkos::parallel_reduce(
            "test pos=(0.0,0.0)",
            1,
            KOKKOS_LAMBDA(const int i, double& local_val) {
                local_val = evaluator_refined(pos, get_const_field(spline_refined));
            },
            val_refined);
    double exact_val = test_func(pos);
    double order = std::log(std::fabs(val - exact_val) / std::fabs(val_refined - exact_val))
                   / std::log(2.0);
    ASSERT_GT(order, 1);

    pos = ddc::Coordinate<R, Theta>(r_breakpoints_refined[0] / 2, 0.7);
    val = 0;
    val_refined = 0;
    Kokkos::parallel_reduce(
            "test pos=(dr/2,0.7)",
            1,
            KOKKOS_LAMBDA(const int i, double& local_val) {
                local_val = evaluator(pos, get_const_field(spline));
            },
            val);
    Kokkos::parallel_reduce(
            "test pos=(dr/2,0.7)",
            1,
            KOKKOS_LAMBDA(const int i, double& local_val) {
                local_val = evaluator_refined(pos, get_const_field(spline_refined));
            },
            val_refined);
    exact_val = test_func(pos);
    order = std::log(std::fabs(val - exact_val) / std::fabs(val_refined - exact_val))
            / std::log(2.0);
    ASSERT_GT(order, 1);

    pos = ddc::Coordinate<R, Theta>(r_breakpoints_refined[0] * 0.9, 4.0);
    val = 0;
    val_refined = 0;
    Kokkos::parallel_reduce(
            "test pos=(dr*0.9,4.0)",
            1,
            KOKKOS_LAMBDA(const int i, double& local_val) {
                local_val = evaluator(pos, get_const_field(spline));
            },
            val);
    Kokkos::parallel_reduce(
            "test pos=(dr*0.9,4.0)",
            1,
            KOKKOS_LAMBDA(const int i, double& local_val) {
                local_val = evaluator_refined(pos, get_const_field(spline_refined));
            },
            val_refined);
    exact_val = test_func(pos);
    order = std::log(std::fabs(val - exact_val) / std::fabs(val_refined - exact_val))
            / std::log(2.0);
    ASSERT_GT(order, 1);
}

} // namespace

TEST(AcrossTheOriginExtrapolation, ExactForPolynomial)
{
    test_exact_for_polynomial();
}

TEST(AcrossTheOriginExtrapolation, UniformExactForPolynomial)
{
    test_uniform_exact_for_polynomial();
}
TEST(AcrossTheOriginExtrapolation, Convergence)
{
    test_convergence();
}
