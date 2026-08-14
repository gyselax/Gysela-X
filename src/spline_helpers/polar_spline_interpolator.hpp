#pragma once
#include "extrapolation_rule_choice.hpp"
#include "polar_spline_builder_2d.hpp"

template <
        class ExecSpace,
        class IdxRangeBSplines,
        class IdxRangeGrids,
        class DerivativeMethod,
        ddc::SplineBuilderClosure SplineTor1ClosureCentral,
        class ExtrapRuleTor1,
        class ExtrapRuleTor2,
        std::size_t LagrangeDegree = 3>
class PolarSplineInterpolator
{
    using BSplinesTor1 = ddc::type_seq_element_t<0, ddc::to_type_seq_t<IdxRangeBSplines>>;
    using BSplinesTor2 = ddc::type_seq_element_t<1, ddc::to_type_seq_t<IdxRangeBSplines>>;

    using Tor1 = typename BSplinesTor1::continuous_dimension_type;
    using Tor2 = typename BSplinesTor2::continuous_dimension_type;

    using InterpGridTor1 = ddc::type_seq_element_t<0, ddc::to_type_seq_t<IdxRangeGrids>>;
    using InterpGridTor2 = ddc::type_seq_element_t<1, ddc::to_type_seq_t<IdxRangeGrids>>;

    using ExtrapolationRuleTor1
            = extrapolation_rule_t<ExtrapRuleTor1, double, BSplinesTor1, IdxRange<InterpGridTor1>>;
    using ExtrapolationRuleTor2
            = extrapolation_rule_t<ExtrapRuleTor2, double, BSplinesTor2, IdxRange<InterpGridTor2>>;

    using MinExtrapolationRuleTor1 = ddc::type_seq_element_t<0, ExtrapolationRuleTor1>;
    using MaxExtrapolationRuleTor1 = ddc::type_seq_element_t<1, ExtrapolationRuleTor1>;
    using MinExtrapolationRuleTor2 = ddc::type_seq_element_t<0, ExtrapolationRuleTor2>;
    using MaxExtrapolationRuleTor2 = ddc::type_seq_element_t<1, ExtrapolationRuleTor2>;

public:
    using BuilderType = PolarSplineBuilder2D<
            ExecSpace,
            typename ExecSpace::memory_space,
            BSplinesTor1,
            BSplinesTor2,
            InterpGridTor1,
            InterpGridTor2,
            ddc::SplineSolver::LAPACK,
            DerivativeMethod,
            SplineTor1ClosureCentral,
            LagrangeDegree>;


    using EvaluatorType = ddc::SplineEvaluator2D<
            ExecSpace,
            typename ExecSpace::memory_space,
            BSplinesTor1,
            BSplinesTor2,
            InterpGridTor1,
            InterpGridTor2,
            MinExtrapolationRuleTor1,
            MaxExtrapolationRuleTor1,
            MinExtrapolationRuleTor2,
            MaxExtrapolationRuleTor2>;

    /// @brief The number of interpolation dimensions.
    static constexpr std::size_t rank()
    {
        return 2;
    }


private:
    MinExtrapolationRuleTor1 m_min_extrapolation1;
    MaxExtrapolationRuleTor1 m_max_extrapolation1;
    MinExtrapolationRuleTor2 m_min_extrapolation2;
    MaxExtrapolationRuleTor2 m_max_extrapolation2;
    BuilderType m_builder;
    EvaluatorType m_evaluator;

public:
    explicit PolarSplineInterpolator(IdxRangeGrids idx_range) requires(
            (is_extrapolation_rule_auto_constructible_v<MinExtrapolationRuleTor1, InterpGridTor1, double, BSplinesTor1>)&&(is_extrapolation_rule_auto_constructible_v<MaxExtrapolationRuleTor1, InterpGridTor1, double, BSplinesTor1>)&&(
                    is_extrapolation_rule_auto_constructible_v<
                            MinExtrapolationRuleTor2,
                            InterpGridTor2,
                            double,
                            BSplinesTor2>)&&(is_extrapolation_rule_auto_constructible_v<MaxExtrapolationRuleTor2, InterpGridTor2, double, BSplinesTor2>))
        : m_min_extrapolation1(get_extrapolation<
                               MinExtrapolationRuleTor1,
                               double,
                               Tor1,
                               IdxRange<InterpGridTor1, InterpGridTor2>,
                               IdxRange<BSplinesTor1, BSplinesTor2>>(Extremity::FRONT))
        , m_max_extrapolation1(get_extrapolation<
                               MaxExtrapolationRuleTor1,
                               double,
                               Tor1,
                               IdxRange<InterpGridTor1, InterpGridTor2>,
                               IdxRange<BSplinesTor1, BSplinesTor2>>(Extremity::BACK))
        , m_min_extrapolation2(get_extrapolation<
                               MinExtrapolationRuleTor2,
                               double,
                               Tor2,
                               IdxRange<InterpGridTor1, InterpGridTor2>,
                               IdxRange<BSplinesTor1, BSplinesTor2>>(Extremity::FRONT))
        , m_max_extrapolation2(get_extrapolation<
                               MaxExtrapolationRuleTor2,
                               double,
                               Tor2,
                               IdxRange<InterpGridTor1, InterpGridTor2>,
                               IdxRange<BSplinesTor1, BSplinesTor2>>(Extremity::BACK))
        , m_builder(idx_range)
        , m_evaluator(
                  m_min_extrapolation1,
                  m_max_extrapolation1,
                  m_min_extrapolation2,
                  m_max_extrapolation2)
    {
    }

    explicit PolarSplineInterpolator(
            IdxRangeGrids idx_range,
            MinExtrapolationRuleTor1 min_extrapolation_rule1,
            MaxExtrapolationRuleTor1 max_extrapolation_rule1,
            MinExtrapolationRuleTor2 min_extrapolation_rule2,
            MaxExtrapolationRuleTor2 max_extrapolation_rule2)
        : m_min_extrapolation1(std::move(min_extrapolation_rule1))
        , m_max_extrapolation1(std::move(max_extrapolation_rule1))
        , m_min_extrapolation2(std::move(min_extrapolation_rule2))
        , m_max_extrapolation2(std::move(max_extrapolation_rule2))
        , m_builder(idx_range)
        , m_evaluator(
                  m_min_extrapolation1,
                  m_max_extrapolation1,
                  m_min_extrapolation2,
                  m_max_extrapolation2)
    {
    }

    /**
     * @brief Return a const reference to the owned spline builder.
     * @return The BuilderType instance.
     */
    BuilderType const& get_builder() const
    {
        return m_builder;
    }

    /**
     * @brief Return a const reference to the owned spline evaluator.
     * @return The EvaluatorType instance.
     */
    EvaluatorType const& get_evaluator() const
    {
        return m_evaluator;
    }
};
