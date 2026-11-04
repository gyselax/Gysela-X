#pragma once
#include "extrapolation_rule_choice.hpp"
#include "polar_spline_builder.hpp"

namespace detail {
template <
        class ExecSpace,
        class IdxRangeBSplines,
        class IdxRangeGrids,
        class MinExtrapolationRuleTor1,
        class MaxExtrapolationRuleTor1>
struct SplineEvaluatorSelector;

template <
        class ExecSpace,
        class BSplines1,
        class BSplines2,
        class Grid1,
        class Grid2,
        class MinExtrapolationRuleTor1,
        class MaxExtrapolationRuleTor1>
struct SplineEvaluatorSelector<
        ExecSpace,
        IdxRange<BSplines1, BSplines2>,
        IdxRange<Grid1, Grid2>,
        MinExtrapolationRuleTor1,
        MaxExtrapolationRuleTor1>
{
    using type = ddc::SplineEvaluatorND<
            ExecSpace,
            typename ExecSpace::memory_space,
            ddc::TypeSeq<BSplines1, BSplines2>,
            ddc::TypeSeq<Grid1, Grid2>,
            ddc::TypeSeq<
                    MinExtrapolationRuleTor1,
                    MaxExtrapolationRuleTor1,
                    ddc::PeriodicExtrapolationRule<typename BSplines2::continuous_dimension_type>,
                    ddc::PeriodicExtrapolationRule<typename BSplines2::continuous_dimension_type>>>;
};

template <
        class ExecSpace,
        class BSplines1,
        class BSplines2,
        class BSplines3,
        class Grid1,
        class Grid2,
        class Grid3,
        class MinExtrapolationRuleTor1,
        class MaxExtrapolationRuleTor1>
struct SplineEvaluatorSelector<
        ExecSpace,
        IdxRange<BSplines1, BSplines2, BSplines3>,
        IdxRange<Grid1, Grid2, Grid3>,
        MinExtrapolationRuleTor1,
        MaxExtrapolationRuleTor1>
{
    using type = ddc::SplineEvaluatorND<
            ExecSpace,
            typename ExecSpace::memory_space,
            ddc::TypeSeq<BSplines1, BSplines2, BSplines3>,
            ddc::TypeSeq<Grid1, Grid2, Grid3>,
            ddc::TypeSeq<
                    MinExtrapolationRuleTor1,
                    MaxExtrapolationRuleTor1,
                    ddc::PeriodicExtrapolationRule<typename BSplines2::continuous_dimension_type>,
                    ddc::PeriodicExtrapolationRule<typename BSplines2::continuous_dimension_type>,
                    ddc::PeriodicExtrapolationRule<typename BSplines3::continuous_dimension_type>,
                    ddc::PeriodicExtrapolationRule<typename BSplines3::continuous_dimension_type>>>;
};

template <class IdxRangeGrids>
struct GetPeriodicRules;

template <class Grid1, class Grid2>
struct GetPeriodicRules<IdxRange<Grid1, Grid2>>
{
    using type
            = std::tuple<ddc::PeriodicExtrapolationRule<typename Grid2::continuous_dimension_type>>;
};

template <class Grid1, class Grid2, class Grid3>
struct GetPeriodicRules<IdxRange<Grid1, Grid2, Grid3>>
{
    using type = std::tuple<
            ddc::PeriodicExtrapolationRule<typename Grid2::continuous_dimension_type>,
            ddc::PeriodicExtrapolationRule<typename Grid3::continuous_dimension_type>>;
};

} // namespace detail

template <
        class ExecSpace,
        class IdxRangeBSplines,
        class IdxRangeGrids,
        class DerivativeMethod,
        ddc::SplineBuilderClosure SplineTor1ClosureCentral,
        class ExtrapRuleTor1,
        std::size_t LagrangeDegree = 3>
class PolarSplineInterpolator
{
    static_assert(
            ddc::type_seq_size_v<ddc::to_type_seq_t<
                    IdxRangeBSplines>> == ddc::type_seq_size_v<ddc::to_type_seq_t<IdxRangeGrids>>);

    using BSplinesTor1 = ddc::type_seq_element_t<0, ddc::to_type_seq_t<IdxRangeBSplines>>;
    using InterpGridTor1 = ddc::type_seq_element_t<0, ddc::to_type_seq_t<IdxRangeGrids>>;

    using ExtrapolationRuleTor1
            = extrapolation_rule_t<ExtrapRuleTor1, double, BSplinesTor1, IdxRange<InterpGridTor1>>;

    using MinExtrapolationRuleTor1 = ddc::type_seq_element_t<0, ExtrapolationRuleTor1>;
    using MaxExtrapolationRuleTor1 = ddc::type_seq_element_t<1, ExtrapolationRuleTor1>;

public:
    using BuilderType = PolarSplineBuilder<
            ExecSpace,
            IdxRangeBSplines,
            IdxRangeGrids,
            ddc::SplineSolver::LAPACK,
            DerivativeMethod,
            SplineTor1ClosureCentral,
            LagrangeDegree>;

    using EvaluatorType = typename detail::SplineEvaluatorSelector<
            ExecSpace,
            IdxRangeBSplines,
            IdxRangeGrids,
            MinExtrapolationRuleTor1,
            MaxExtrapolationRuleTor1>::type;

    /// @brief The number of interpolation dimensions.
    static constexpr std::size_t rank()
    {
        return InterpolationBuilderTraits<BuilderType>::rank();
    }

private:
    using PeriodicExtrapolationRules = typename detail::GetPeriodicRules<IdxRangeGrids>::type;

private:
    MinExtrapolationRuleTor1 m_min_extrapolation1;
    MaxExtrapolationRuleTor1 m_max_extrapolation1;
    PeriodicExtrapolationRules m_periodic_extrapolation;
    BuilderType m_builder;
    EvaluatorType m_evaluator;

public:
    explicit PolarSplineInterpolator(IdxRangeGrids idx_range) requires(
            (is_extrapolation_rule_auto_constructible_v<MinExtrapolationRuleTor1, InterpGridTor1, double, BSplinesTor1>)&&(
                    is_extrapolation_rule_auto_constructible_v<
                            MaxExtrapolationRuleTor1,
                            InterpGridTor1,
                            double,
                            BSplinesTor1>))
        : m_min_extrapolation1(get_extrapolation<
                               MinExtrapolationRuleTor1,
                               double,
                               Tor1,
                               IdxRangeGrids,
                               IdxRangeBSplines>(Extremity::FRONT))
        , m_max_extrapolation1(get_extrapolation<
                               MaxExtrapolationRuleTor1,
                               double,
                               Tor1,
                               IdxRangeGrids,
                               IdxRangeBSplines>(Extremity::BACK))
        , m_builder("PolarSplineInterpolator", idx_range)
        , m_evaluator(build_evaluator(m_min_extrapolation1, m_max_extrapolation1))
    {
    }

    explicit PolarSplineInterpolator(
            IdxRangeGrids idx_range,
            MinExtrapolationRuleTor1 const& min_extrapolation_rule1,
            MaxExtrapolationRuleTor1 const& max_extrapolation_rule1)
        : m_min_extrapolation1(min_extrapolation_rule1)
        , m_max_extrapolation1(max_extrapolation_rule1)
        , m_builder("PolarSplineInterpolator", idx_range)
        , m_evaluator(build_evaluator(m_min_extrapolation1, m_max_extrapolation1))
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

private:
    inline EvaluatorType build_evaluator(
            MinExtrapolationRuleTor1 const& min_extrapolation_rule1,
            MaxExtrapolationRuleTor1 const& max_extrapolation_rule1)
    {
        if constexpr (rank() == 2) {
            return EvaluatorType(
                    m_min_extrapolation1,
                    m_max_extrapolation1,
                    std::get<0>(m_periodic_extrapolation),
                    std::get<0>(m_periodic_extrapolation));
        } else {
            return EvaluatorType(
                    m_min_extrapolation1,
                    m_max_extrapolation1,
                    std::get<0>(m_periodic_extrapolation),
                    std::get<0>(m_periodic_extrapolation),
                    std::get<1>(m_periodic_extrapolation),
                    std::get<1>(m_periodic_extrapolation));
        }
    }
};
