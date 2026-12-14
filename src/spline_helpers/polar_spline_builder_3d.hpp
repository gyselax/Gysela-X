#pragma once
#include <ddc/kernels/splines.hpp>

#include "central_fdm_partial_derivatives.hpp"
#include "ddc_aliases.hpp"
#include "lagrange_basis_non_uniform.hpp"
#include "lagrange_basis_uniform.hpp"
#include "lagrange_evaluator.hpp"

/**
 * @brief Wrapper class around ddc::SplineBuilder3D to handle the boundary conditions.
 *
 * A class which wraps ddc::SplineBuilder3D for a polar domain. It uses periodic
 * boundary conditions in the poloidal direction, and Hermite boundary conditions at
 * r=r_min. The derivatives at r=r_min are calculated using the provided derivative
 * method, using values from both sides of the O-point.
 *
 * @tparam ExecSpace The space (CPU/GPU) where the calculations are carried out.
 * @tparam MemorySpace The memory space (CPU/GPU).
 * @tparam BSpline1 The basis spline in the first dimension.
 * @tparam BSpline2 The basis spline in the second dimension.
 * @tparam BSpline3 The basis spline in the third dimension.
 * @tparam GridTor1 The grid dimension in the first dimension.
 * @tparam GridTor2 The grid dimension in the second dimension.
 * @tparam GridTor3 The grid dimension in the third dimension.
 * @tparam Solver The SplineSolver giving the backend used to perform the spline approximation.
 * @tparam DerivativeMethod The class used to approximate the derivative at rmin using a centred method.
 * @tparam SplineTor1ClosureCentral The spline closure applied at r=rmin.
 * @tparam LagrangeDegree The degree of the Lagrange interpolation used to approximate the derivative at rmax.
 */
template <
        class ExecSpace,
        class MemorySpace,
        class BSpline1,
        class BSpline2,
        class BSpline3,
        class GridTor1,
        class GridTor2,
        class GridTor3,
        ddc::SplineSolver Solver,
        class DerivativeMethod,
        ddc::SplineBuilderClosure SplineTor1ClosureCentral,
        std::size_t LagrangeDegree = 3>
class PolarSplineBuilder3D
{
    static_assert(ddc::is_uniform_point_sampling_v<GridTor2>);
    static_assert(BSpline1::degree() == 3);
    static_assert(BSpline2::continuous_dimension_type::PERIODIC);
    static_assert(BSpline3::continuous_dimension_type::PERIODIC);
    using InternalSplineBuilder3D = ddc::SplineBuilder3D<
            ExecSpace,
            MemorySpace,
            BSpline1,
            BSpline2,
            BSpline3,
            GridTor1,
            GridTor2,
            GridTor3,
            SplineTor1ClosureCentral,
            ddc::SplineBuilderClosure::HERMITE,
            ddc::SplineBuilderClosure::PERIODIC,
            ddc::SplineBuilderClosure::PERIODIC,
            ddc::SplineBuilderClosure::PERIODIC,
            ddc::SplineBuilderClosure::PERIODIC,
            Solver>;

    using Tor1 = typename GridTor1::continuous_dimension_type;

public:
    /// A structure for the Lagrange basis for the outer region. This should be private but can't be due to cuda restrictions.
    struct RMaxLagrange
        : std::conditional_t<
                  ddc::is_uniform_point_sampling_v<GridTor1>,
                  UniformLagrangeBasis<Tor1, LagrangeDegree, double>,
                  NonUniformLagrangeBasis<Tor1, LagrangeDegree, double>>
    {
    };

public:
    /// The type of the domain for the interpolation mesh in the 3D dimension.
    using IdxRangeTor3D = typename InternalSplineBuilder3D::interpolation_domain_type;

    /// The execution space (CPU/GPU).
    using exec_space = ExecSpace;

    /// The memory space (CPU/GPU).
    using memory_space = MemorySpace;

    /// The index range of the grid on which the interpolation points are defined.
    using interpolation_domain_type = IdxRangeTor3D;

    /// The bspline in the radial direction.
    using bsplines_type1 = BSpline1;

    /// The bspline in the poloidal direction.
    using bsplines_type2 = BSpline2;

    /// The bspline in the toroidal direction.
    using bsplines_type3 = BSpline3;

    /**
     * @brief The type of the whole spline domain (cartesian product of 3D spline domain
     * and batch domain) preserving the order of dimensions.
     *
     * @tparam The batched discrete domain on which the interpolation points are defined.
     *
     * Example: For batched_interpolation_domain_type = DiscreteDomain<X,Y,Z> and dimensions of interest X and Y
     * (associated to B-splines tags BSplinesX and BSplinesY), this is DiscreteDomain<BSplinesX, BSplinesY, Z>
     */
    template <ddc::concepts::discrete_domain BatchedInterpolationDDom>
    using batched_spline_domain_type =
            typename InternalSplineBuilder3D::template batched_spline_domain_type<
                    BatchedInterpolationDDom>;

    /**
     * @brief The type of the whole Derivs domain (cartesian product of the 1D Deriv domain
     * and the associated batch domain) in the first dimension, preserving the order of dimensions.
     *
     * @tparam The batched discrete domain on which the interpolation points are defined.
     *
     * Example: For batched_interpolation_domain_type = DiscreteDomain<X,Y,Z> and dimensions of interest X and Y,
     * this is DiscreteDomain<Deriv<X>, Y, Z>.
     */
    template <ddc::concepts::discrete_domain BatchedInterpolationDDom>
    using batched_derivs_domain_type1
            = InternalSplineBuilder3D::template batched_derivs_domain_type1<
                    BatchedInterpolationDDom>;

    /**
     * @brief The type of the whole Derivs domain (cartesian product of the 1D Deriv domain
     * and the associated batch domain) in the second dimension, preserving the order of dimensions.
     *
     * @tparam The batched discrete domain on which the interpolation points are defined.
     *
     * Example: For batched_interpolation_domain_type = DiscreteDomain<X,Y,Z> and dimensions of interest X and Y,
     * this is DiscreteDomain<Deriv<X>, Y, Z>.
     */
    template <ddc::concepts::discrete_domain BatchedInterpolationDDom>
    using batched_derivs_domain_type2
            = InternalSplineBuilder3D::template batched_derivs_domain_type2<
                    BatchedInterpolationDDom>;

    /**
     * @brief The type of the whole Derivs domain (cartesian product of the 1D Deriv domain
     * and the associated batch domain) in the second dimension, preserving the order of dimensions.
     *
     * @tparam The batched discrete domain on which the interpolation points are defined.
     *
     * Example: For batched_interpolation_domain_type = DiscreteDomain<X,Y,Z> and dimensions of interest X and Y,
     * this is DiscreteDomain<Deriv<X>, Y, Z>.
     */
    template <ddc::concepts::discrete_domain BatchedInterpolationDDom>
    using batched_derivs_domain_type3
            = InternalSplineBuilder3D::template batched_derivs_domain_type3<
                    BatchedInterpolationDDom>;


private:
    InternalSplineBuilder3D m_builder;

public:
    /**
     * @brief Construct an instance of PolarSplineBuilder3D.
     *
     * @param[in] interpolation_domain
     *              The index range of the grid on which the interpolation points are defined.
     */
    PolarSplineBuilder3D(std::string const& label, IdxRangeTor3D const& interpolation_domain)
        : m_builder(label, interpolation_domain)
    {
        IdxRange<GridTor1> idx_range_tor1(interpolation_domain);
        IdxRange<GridTor1> lagrange_idx_range_tor1(
                idx_range_tor1.take_last(IdxStep<GridTor1>(LagrangeDegree + 1)));
        if (!ddc::is_discrete_space_initialized<RMaxLagrange>()) {
            ddc::init_discrete_space<RMaxLagrange>(lagrange_idx_range_tor1);
        } else {
            // Check that the class has not been used twice with incompatible interpolation domains.
            for (int i(0); i < lagrange_idx_range_tor1.size(); ++i) {
                Coord<Tor1> expected_grid_point(
                        ddc::coordinate(lagrange_idx_range_tor1.front() + i));
                Coord<Tor1> initialised_grid_point(ddc::coordinate(
                        ddc::discrete_space<RMaxLagrange>().break_point_domain().front() + i));
                assert(expected_grid_point == initialised_grid_point);
            }
        }
    }

    /**
     * @brief Get the domain for the 3D interpolation mesh used by this class.
     *
     * This is 3D because it is defined along the dimensions of interest.
     *
     * @return The 3D domain for the interpolation mesh.
     */
    interpolation_domain_type interpolation_domain() const noexcept
    {
        return m_builder.interpolation_domain();
    }


    /**
     * @brief Get the 3D domain on which spline coefficients are defined.
     *
     * The 3D spline domain corresponding to the dimensions of interest.
     *
     * @return The 3D domain for the spline coefficients.
     */
    IdxRange<BSpline1, BSpline2, BSpline3> spline_domain() const noexcept
    {
        return m_builder.spline_domain();
    }

    /**
     * @brief Get the whole domain on which spline coefficients are defined.
     *      
     * Spline approximations (spline-transformed functions) are computed on this domain.
     *
     * @param batched_interpolation_domain The whole domain on which the interpolation points are defined.
     *
     * @return The domain for the spline coefficients.
     */
    template <ddc::concepts::discrete_domain BatchedInterpolationDDom>
    batched_spline_domain_type<BatchedInterpolationDDom> batched_spline_domain(
            BatchedInterpolationDDom const& batched_interpolation_domain) const noexcept
    {
        return m_builder.batched_spline_domain(batched_interpolation_domain);
    }

    /**
     * @brief Compute a 3D spline approximation of a function.
     *
     * Use the values of a function (defined on
     * SplineBuilder3D::batched_interpolation_domain) and the derivatives of the
     * function at the boundaries (in the case of SplineBuilderClosure::HERMITE only)
     * to calculate a 3D spline approximation of this function.
     *
     * The spline approximation is stored as a ChunkSpan of coefficients
     * associated with B-splines.
     *
     * @param[out] spline
     *      The coefficients of the spline computed by this SplineBuilder.
     * @param[in] vals
     *      The values of the function at the interpolation mesh.
     * @param[in] derivs_max1
     *      The values of the derivatives at the upper boundary in the first dimension.
     */
    template <class Layout, class IdxRangeBatched>
    void operator()(
            DField<typename InternalSplineBuilder3D::template batched_spline_domain_type<
                           IdxRangeBatched>,
                   MemorySpace,
                   Layout> spline,
            DConstField<IdxRangeBatched, MemorySpace, Layout> vals) const
    {
        using IdxRangeDRBatch = batched_derivs_domain_type1<IdxRangeBatched>;
        using IdxRangeBatchBuilder
                = InternalSplineBuilder3D::template batch_domain_type<IdxRangeBatched>;
        using IdxRangeBatch = ddc::combine_t<IdxRangeBatchBuilder, IdxRange<GridTor3>>;
        using IdxRangeRBatch = ddc::remove_dims_of_t<IdxRangeBatched, GridTor1>;
        using IdxBatch = typename IdxRangeBatch::discrete_element_type;
        using IdxRBatch = typename IdxRangeRBatch::discrete_element_type;

        IdxRangeBatch idx_range_batch(get_idx_range(vals));
        IdxRange<GridTor1> idx_range_tor1(get_idx_range(vals));
        IdxRange<GridTor2> idx_range_tor2(get_idx_range(vals));
        Idx<ddc::Deriv<Tor1>> dr(1);
        IdxRange<ddc::Deriv<Tor1>> idx_range_dr(dr, IdxStep<ddc::Deriv<Tor1>> {1});
        IdxRangeDRBatch idx_range_batched_dr(idx_range_batch, idx_range_tor2, idx_range_dr);

        // Define the radial derivatives of the function at r=r_min
        DFieldMem<IdxRangeDRBatch, MemorySpace> derivs_rmin_alloc;
        std::optional<DConstField<IdxRangeDRBatch, MemorySpace>> derivs_rmin_optional
                = std::nullopt;

        const std::source_location location = std::source_location::current();
        if constexpr (SplineTor1ClosureCentral == ddc::SplineBuilderClosure::HERMITE) {
            derivs_rmin_alloc = DFieldMem<IdxRangeDRBatch, MemorySpace>(idx_range_batched_dr);
            DField<IdxRangeDRBatch, MemorySpace> derivs_rmin(derivs_rmin_alloc);
            derivs_rmin_optional = get_const_field(derivs_rmin);

            IdxStep<GridTor2> idx_theta_offset(idx_range_tor2.extents() / 2);
            ddc::parallel_for_each(
                    location.function_name(),
                    ExecSpace(),
                    idx_range_batched_dr,
                    KOKKOS_LAMBDA(typename IdxRangeDRBatch::discrete_element_type const idx) {
                        IdxBatch batch_idx(idx);
                        Idx<GridTor2> theta_idx(idx);
                        Idx<GridTor2> symmetric_theta_idx(
                                theta_idx >= idx_range_tor2.front() + idx_theta_offset
                                        ? theta_idx - idx_theta_offset
                                        : theta_idx + idx_theta_offset);

                        constexpr int n_local_points = DerivativeMethod::n_local_points();
                        std::array<Coord<Tor1>, n_local_points> field_positions;
                        std::array<double, n_local_points> field_elements;
                        int centre_pt = n_local_points / 2;
                        // Central point is found at r_min
                        field_positions[centre_pt] = ddc::coordinate(idx_range_tor1.front());
                        field_elements[centre_pt]
                                = vals(batch_idx, theta_idx, idx_range_tor1.front());
                        for (int i(0); i < n_local_points / 2; ++i) {
                            // Previous points are found at -r_min, -r_2, etc
                            field_positions[centre_pt - 1]
                                    = -ddc::coordinate(idx_range_tor1.front() + i);
                            // Subsequent points are found at r_2, r_3, etc
                            field_positions[centre_pt + 1]
                                    = ddc::coordinate(idx_range_tor1.front() + i + 1);
                            // The values at -r_min, -r_2, etc are the values at (r_min, theta+pi), (r_2, theta+pi), etc
                            field_elements[centre_pt - 1]
                                    = vals(batch_idx,
                                           symmetric_theta_idx,
                                           idx_range_tor1.front() + i);
                            field_elements[centre_pt + 1]
                                    = vals(batch_idx, theta_idx, idx_range_tor1.front() + i + 1);
                        }
                        // Calculate the derivative from the provided points and values
                        derivs_rmin(idx)
                                = DerivativeMethod::get_derivative(field_positions, field_elements);
                    });
        }

        // Define the radial derivatives of the function at r=r_max
        DFieldMem<IdxRangeDRBatch, MemorySpace> derivs_rmax_alloc(idx_range_batched_dr);
        DField<IdxRangeDRBatch, MemorySpace> derivs_rmax(derivs_rmax_alloc);

        IdxRange<GridTor1> lagrange_idx_range_tor1(
                idx_range_tor1.take_last(IdxStep<GridTor1>(LagrangeDegree + 1)));

        ddc::NullExtrapolationRule extrapol_rule;
        using LagrangeEval = LagrangeEvaluator<
                Kokkos::DefaultExecutionSpace,
                Kokkos::DefaultExecutionSpace::memory_space,
                double,
                RMaxLagrange,
                GridTor1,
                ddc::NullExtrapolationRule,
                ddc::NullExtrapolationRule>;
        LagrangeEval lagrange(extrapol_rule, extrapol_rule);

        Coord<Tor1> r_max(ddc::coordinate(idx_range_tor1.back()));

        ddc::parallel_for_each(
                location.function_name(),
                ExecSpace(),
                idx_range_batched_dr,
                KOKKOS_LAMBDA(typename IdxRangeDRBatch::discrete_element_type const idx) {
                    IdxRBatch batch_idx(idx);
                    std::array<double, (LagrangeDegree + 1) * 2> derivs_ptr;
                    Kokkos::mdspan<
                            double,
                            Kokkos::extents<std::size_t, LagrangeDegree + 1, 2>> const
                            derivs(derivs_ptr.data());

                    ddc::discrete_space<RMaxLagrange>().eval_basis_and_n_derivs(
                            derivs,
                            r_max,
                            ddc::discrete_space<RMaxLagrange>().full_domain().front(),
                            1);

                    derivs_rmax(idx) = 0;
                    ddc::device_for_each(lagrange_idx_range_tor1, [&](Idx<GridTor1> idx_r) {
                        derivs_rmax(idx)
                                += vals(batch_idx, idx_r)
                                   * derivs((idx_r - lagrange_idx_range_tor1.front()).value(), 1);
                    });
                });

        m_builder(spline, vals, derivs_rmin_optional, std::optional(get_const_field(derivs_rmax)));
    }
};

/// A specialisation of InterpolationBuilderTraits for PolarSplineBuilder3D
template <
        class ExecSpace,
        class MemorySpace,
        class BSpline1,
        class BSpline2,
        class BSpline3,
        class GridTor1,
        class GridTor2,
        class GridTor3,
        ddc::SplineSolver Solver,
        class DerivativeMethod,
        ddc::SplineBuilderClosure SplineTor1ClosureCentral,
        std::size_t LagrangeDegree>
struct InterpolationBuilderTraits<PolarSplineBuilder3D<
        ExecSpace,
        MemorySpace,
        BSpline1,
        BSpline2,
        BSpline3,
        GridTor1,
        GridTor2,
        GridTor3,
        Solver,
        DerivativeMethod,
        SplineTor1ClosureCentral,
        LagrangeDegree>>
{
private:
    using Builder = PolarSplineBuilder3D<
            ExecSpace,
            MemorySpace,
            BSpline1,
            BSpline2,
            BSpline3,
            GridTor1,
            GridTor2,
            GridTor3,
            Solver,
            DerivativeMethod,
            SplineTor1ClosureCentral,
            LagrangeDegree>;

public:
    /// @brief The data type that the data is saved on.
    using data_type = double;

    /// @brief The 1D index range for the interpolation mesh.
    using interpolation_idx_range_type = IdxRange<GridTor1, GridTor2, GridTor3>;

    /// @brief The discrete dimension for the B-spline coefficients.
    using coeff_idx_range_type = IdxRange<BSpline1, BSpline2, BSpline3>;

    /// @brief The number of interpolation dimensions (always 1 for SplineBuilder).
    static constexpr std::size_t rank()
    {
        return 3;
    }

    /// @brief Batched domain with InterpolationDDim replaced by BSplines.
    template <class IdxRangeBatchedInterpolation>
    using batched_basis_idx_range_type =
            typename Builder::template batched_spline_domain_type<IdxRangeBatchedInterpolation>;

    /// @brief Batched domain with InterpolationDDim replaced by deriv_type.
    template <class IdxRangeBatchedInterpolation>
    using batched_derivs_idx_range_type = IdxRange<>;

    /// @brief The type of the field containing the values to be interpolated.
    template <class IdxRangeType>
    using FieldMemInterpolation = FieldMem<data_type, IdxRangeType, MemorySpace>;

    /// @brief The type of the field where the interpolation coefficients are saved.
    template <class IdxRangeType>
    using FieldMemCoeff
            = FieldMem<data_type, batched_basis_idx_range_type<IdxRangeType>, MemorySpace>;

    /// @brief The type of the field containing the derivatives at a boundary of the interpolation mesh.
    template <class IdxRangeType>
    using FieldMemDerivInterpolation
            = FieldMem<data_type, batched_derivs_idx_range_type<IdxRangeType>, MemorySpace>;
};
