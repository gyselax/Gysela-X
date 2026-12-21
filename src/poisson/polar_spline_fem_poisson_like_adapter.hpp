#pragma once
#include <ddc/kernels/splines.hpp>

#include "discrete_poloidal_cs_spline_mapping.hpp"
#include "geometry_torus.hpp"
#include "ipolar_poisson_like_solver.hpp"
#include "polar_spline_fem_poisson_like_solver.hpp"
#include "spline_interpolation.hpp"

/**
 * @brief A class to encapsulate the objects necessary for polar splines.
 *
 * The PolarSplineFEMPoissonLikeSolver uses polar splines which require radial splines which
 * begin at r=0. This choice is not ideal for the rest of the code. This class therefore
 * exists to handle any necessary interpolations between the simulation grid and the interpolation
 * grid relevant for the polar splines.
 */
template <
        class BSplinesTor1,
        class BSplinesTor2,
        class SplineTor2DInterpolatorType,
        class IdxRangeFull = IdxRangeTor12>
class PolarSplineFEMAdapter : public IPolarPoissonLikeSolver<IdxRangeTor12, IdxRangeFull>
{
    static_assert(std::is_same_v<typename BSplinesTor1::continuous_dimension_type, Tor1>);
    static_assert(std::is_same_v<typename BSplinesTor2::continuous_dimension_type, Tor2>);

public:
    /// The radial component of the polar bsplines.
    struct PolarBSplinesTor1 : ddc::NonUniformBSplines<Tor1, BSplinesTor1::degree(), Tor1::PERIODIC>
    {
    };

    /// The polar bsplines.
    struct PolarBSplinesTor1Tor2 : PolarBSplines<PolarBSplinesTor1, BSplinesTor2, 1>
    {
    };

    /// The interpolation points used to build a spline on the PolarBSplinesTor1 basis.
    struct PolarGridTor1 : NonUniformGridBase<Tor1>
    {
    };

private:
    using IdxRangeBatch = ddc::remove_dims_of_t<IdxRangeFull, GridTor1, GridTor2>;
    using PolarSplineTor2DInterpolator = SplineInterpolator<
            Kokkos::DefaultExecutionSpace,
            IdxRange<PolarBSplinesTor1, BSplinesTor2>,
            IdxRange<PolarGridTor1, GridTor2>,
            ddc::TypeSeq<
                    ddc::NullExtrapolationRule, // boundary at rho=rhomin
                    ddc::ConstantExtrapolationRule<Tor1>>, // boundary at rho=rhomax
            ExtrapolationRule::Periodic,
            SplineBoundaryClosure::Greville_Greville, // boundaries at rho=rhomin, rhomax
            SplineBoundaryClosures<
                    ddc::SplineBuilderClosure::PERIODIC,
                    ddc::SplineBuilderClosure::PERIODIC>>;
    using PolarSplineTor2DBuilder = typename PolarSplineTor2DInterpolator::BuilderType;
    using PolarSplineTor2DEvaluator = typename PolarSplineTor2DInterpolator::EvaluatorType;
    using PolarCurvilinear2DToRZ
            = DiscretePoloidalCSSplineMapping<R, Z, PolarSplineTor2DEvaluator, Tor1, Tor2>;
    using PoissonSolver = PolarSplineFEMPoissonLikeSolver<
            PolarGridTor1,
            GridTor2,
            PolarBSplinesTor1Tor2,
            PolarSplineTor2DInterpolator,
            PolarCurvilinear2DToRZ,
            MetricTensorEvaluator<PolarCurvilinear2DToRZ>,
            ddc::combine_t<IdxRangeBatch, IdxRange<PolarGridTor1, GridTor2>>>;

    using PolarSplineEval = PolarSplineEvaluator<
            Kokkos::DefaultExecutionSpace,
            Kokkos::DefaultExecutionSpace::memory_space,
            PolarBSplinesTor1Tor2,
            ddc::NullExtrapolationRule>;

    using IdxRangePolar = IdxRange<PolarGridTor1, GridTor2>;
    using IdxRangeBatchedPolar = ddc::combine_t<IdxRangeBatch, IdxRangePolar>;
    using IdxRangeBSTor12 = IdxRange<BSplinesTor1, BSplinesTor2>;
    using ConstSplineTor12 = DConstField<IdxRangeBSTor12>;

private:
    ddc::NullExtrapolationRule m_centre_bound;
    typename SplineTor2DInterpolatorType::BuilderType const& m_spline_builder_tor2d;
    typename SplineTor2DInterpolatorType::EvaluatorType const& m_spline_evaluator_tor2d;
    PolarSplineEval m_polar_spline_evaluator;
    std::unique_ptr<PolarSplineTor2DInterpolator> m_polar_spline_interpolator_tor2d;
    IdxRangeBatchedPolar m_idx_range_batched_interpolation_grid;
    IdxRangeBatchedPolar m_idxrange_glob_singular_point;
    std::unique_ptr<PoissonSolver> m_poisson_solver;
    DVectorFieldMem<IdxRange<PolarBSplinesTor1, BSplinesTor2>, VectorIndexSet<R, Z>>
            m_RZ_spline_coord_alloc;


public:
    /**
     * @brief Build the PolarSplineFEMAdapter.
     *
     * @param[in] mapping
     *      The mapping from tor1/tor2 to R/Z.
     * @param[in] spline_interpolator_tor2d
     *      A spline interpolator on the simulation grid.
     * @param[in] max_iter
     *      The maximum number of iterations possible for the batched CSR solver.
     * @param[in] res_tol
     *      The residual tolerance for the batched CSR solver. Be careful! the relative residual
     *      provided here, will be used as "implicit residual" in ginkgo solver.
     * @param[in] batch_solver_logger
     *      Indicates whether log information such as the residual and the number of iterations
     *      should be monitored.
     * @param[in] preconditioner_max_block_size
     *      The maximum size of the Jacobi preconditioner used by the batched CSR solver.
     */
    PolarSplineFEMAdapter(
            Curvilinear2DToRZ const& mapping,
            SplineTor2DInterpolatorType const& spline_interpolator_tor2d,
            IdxRangeFull idx_range,
            std::optional<int> max_iter = std::nullopt,
            std::optional<double> res_tol = std::nullopt,
            std::optional<bool> batch_solver_logger = std::nullopt,
            std::optional<int> preconditioner_max_block_size = std::nullopt,
            std::optional<GkoMatrixResidualNorm> residual_norm = std::nullopt);

    /**
     * @brief Update the coefficients @f$ alpha @f$ and @f$ beta @f$ that define the equation.
     * @param[in] alpha
     *      The @f$ \alpha @f$ function in the definition of the Poisson-like equation defined
     *      at the grid points.
     * @param[in] beta
     *      The @f$ \beta @f$ function in the definition of the Poisson-like equation defined
     *      at the grid points.
     */
    void update_coefficients(DConstField<IdxRangeFull> alpha, DConstField<IdxRangeFull> beta);

    /**
     * @brief Solve the Poisson-like equation.
     *
     * This operator uses the other operator () and returns the values on
     * the grid of the solution @f$\phi@f$.
     *
     * @param[inout] phi
     *      The values of the solution @f$\phi@f$ on the grid.
     * @param[in] rhs
     *      The rhs @f$ \rho@f$ of the Poisson-like equation on the grid.
     */
    void operator()(DField<IdxRangeFull> phi, DConstField<IdxRangeFull> rhs) const;

    /**
     * @brief Private method to get R and Z on the extended grid used for the polar splines.
     *
     * @param[in] mapping
     *      The mapping describing R and Z.
     * @param[out] coords
     *      The values of R and Z on the extended grid used for the polar splines.
     */
    void get_RZ_on_polar_grid(
            Curvilinear2DToRZ const& mapping,
            DVectorField<IdxRange<PolarGridTor1, GridTor2>, VectorIndexSet<R, Z>> coords) const;
};


template <
        class BSplinesTor1,
        class BSplinesTor2,
        class SplineTor2DInterpolatorType,
        class IdxRangeFull>
PolarSplineFEMAdapter<BSplinesTor1, BSplinesTor2, SplineTor2DInterpolatorType, IdxRangeFull>::
        PolarSplineFEMAdapter(
                Curvilinear2DToRZ const& mapping,
                SplineTor2DInterpolatorType const& spline_interpolator_tor2d,
                IdxRangeFull idx_range,
                std::optional<int> max_iter,
                std::optional<double> res_tol,
                std::optional<bool> batch_solver_logger,
                std::optional<int> preconditioner_max_block_size,
                std::optional<GkoMatrixResidualNorm> residual_norm)
    : m_spline_builder_tor2d(spline_interpolator_tor2d.get_builder())
    , m_spline_evaluator_tor2d(spline_interpolator_tor2d.get_evaluator())
    , m_polar_spline_evaluator(m_centre_bound)
{
    // Calculate the break points for the radial component of the polar splines.
    // These are equal to the break points of the radial splines used in the rest
    // of the code, plus an extra point at r=0
    std::vector<CoordTor1> tor1_break_points;
    tor1_break_points.push_back(CoordTor1(0));
    for (Idx<ddc::knot_discrete_dimension_t<BSplinesTor1>> itor1 :
         ddc::discrete_space<BSplinesTor1>().break_point_domain()) {
        tor1_break_points.push_back(ddc::coordinate(itor1));
    }
    assert(tor1_break_points[1] != tor1_break_points[0]);
    // Initialise the radial component of the polar splines.
    ddc::init_discrete_space<PolarBSplinesTor1>(tor1_break_points);

    double outer_greville_point(
            (tor1_break_points.back() * 2 + *(tor1_break_points.end() - 2)) / 3.0);
    tor1_break_points.clear();
    // Calculate the interpolation points for the radial component of the polar splines.
    // These are equal to the interpolation points of the radial splines used in the rest
    // of the code, plus an extra point at r=0.
    // BEWARE: This avoids a call to the builder when updating alpha/beta but the points
    // near the centre are not close to the Greville abcissae.
    tor1_break_points.push_back(CoordTor1(0));
    IdxRangeTor12 original_interpolation_idx_range = m_spline_builder_tor2d.interpolation_domain();
    IdxRangeTor1 original_idx_range_tor1(original_interpolation_idx_range);
    IdxRangeTor2 idx_range_tor2(original_interpolation_idx_range);
    tor1_break_points.push_back(CoordTor1(ddc::coordinate(original_idx_range_tor1.front()) / 3.0));
    for (IdxTor1 itor1 : original_idx_range_tor1) {
        tor1_break_points.push_back(ddc::coordinate(itor1));
    }
    tor1_break_points.insert(tor1_break_points.end() - 1, CoordTor1(outer_greville_point));
    // Initialise the interpolation points of the radial component of the polar splines.
    ddc::init_discrete_space<PolarGridTor1>(tor1_break_points);

    IdxRangeBatch idx_range_batch(idx_range);

    // Find the index range for the interpolation for the polar splines
    IdxRange<PolarGridTor1> idx_range_interpolation_grid_r(
            Idx<PolarGridTor1> {0},
            IdxStep<PolarGridTor1> {tor1_break_points.size()});
    m_idx_range_batched_interpolation_grid
            = IdxRangeBatchedPolar(idx_range_batch, idx_range_interpolation_grid_r, idx_range_tor2);
    m_idxrange_glob_singular_point = IdxRangeBatchedPolar(
            ddc::select<PolarGridTor1>(m_idx_range_batched_interpolation_grid)
                    .take_first(IdxStep<PolarGridTor1> {1}),
            ddc::remove_dims_of<PolarGridTor1>(m_idx_range_batched_interpolation_grid));

    m_polar_spline_interpolator_tor2d = std::make_unique<PolarSplineTor2DInterpolator>(
            IdxRangePolar {m_idx_range_batched_interpolation_grid},
            m_centre_bound,
            m_spline_evaluator_tor2d.template upper_extrapolation_rule<0>(),
            m_spline_evaluator_tor2d.template lower_extrapolation_rule<1>(),
            m_spline_evaluator_tor2d.template upper_extrapolation_rule<1>());

    // Find R/Z at the interpolation points that are relevant for the polar splines
    DVectorFieldMem<IdxRangePolar, VectorIndexSet<R, Z>> coord_alloc(
            IdxRangePolar {m_idx_range_batched_interpolation_grid});
    get_RZ_on_polar_grid(mapping, get_field(coord_alloc));

    // Calculate the 2D spline representation of R/Z for the definition of the mapping.
    IdxRange<PolarBSplinesTor1, BSplinesTor2> spline_idx_range(
            ddc::discrete_space<PolarBSplinesTor1>().full_domain(),
            ddc::discrete_space<BSplinesTor2>().full_domain());
    m_RZ_spline_coord_alloc
            = DVectorFieldMem<IdxRange<PolarBSplinesTor1, BSplinesTor2>, VectorIndexSet<R, Z>>(
                    spline_idx_range);
    m_polar_spline_interpolator_tor2d->get_builder()(
            ddcHelper::get<R>(m_RZ_spline_coord_alloc),
            get_const_field(ddcHelper::get<R>(coord_alloc)));
    m_polar_spline_interpolator_tor2d->get_builder()(
            ddcHelper::get<Z>(m_RZ_spline_coord_alloc),
            get_const_field(ddcHelper::get<Z>(coord_alloc)));

    // Define a mapping whose domain goes from r=0 to r=r_max (this allows derivatives to be evaluated).
    PolarCurvilinear2DToRZ to_centre_mapping_tor2d_to_RZ(
            get_const_field(ddcHelper::get<R>(m_RZ_spline_coord_alloc)),
            get_const_field(ddcHelper::get<Z>(m_RZ_spline_coord_alloc)),
            m_polar_spline_interpolator_tor2d->get_evaluator(),
            IdxRangePolar {m_idxrange_glob_singular_point});

    // Initialise the polar bsplines
    ddc::init_discrete_space<PolarBSplinesTor1Tor2>(to_centre_mapping_tor2d_to_RZ);

    MetricTensorEvaluator<PolarCurvilinear2DToRZ> get_metric_tensor(to_centre_mapping_tor2d_to_RZ);

    if (m_idx_range_batched_interpolation_grid.size() > 0) {
        // Create the Poisson solver based on the polar bsplines
        m_poisson_solver = std::make_unique<PoissonSolver>(
                to_centre_mapping_tor2d_to_RZ,
                get_metric_tensor,
                *m_polar_spline_interpolator_tor2d,
                m_idx_range_batched_interpolation_grid,
                max_iter,
                res_tol,
                batch_solver_logger,
                preconditioner_max_block_size,
                residual_norm);
    } else {
        m_poisson_solver = nullptr;
    }
}

template <
        class BSplinesTor1,
        class BSplinesTor2,
        class SplineTor2DInterpolatorType,
        class IdxRangeFull>
void PolarSplineFEMAdapter<BSplinesTor1, BSplinesTor2, SplineTor2DInterpolatorType, IdxRangeFull>::
        update_coefficients(DConstField<IdxRangeFull> alpha, DConstField<IdxRangeFull> beta)
{
    if (m_poisson_solver == nullptr)
        return;

    using IdxBatch = typename IdxRangeBatch::discrete_element_type;
    using IdxBatchedTor2 = ddc::combine_t<IdxBatch, Idx<GridTor2>>;

    IdxRangeFull idx_range_alpha = get_idx_range(alpha);
    IdxRangeBatch idx_range_batch(m_idx_range_batched_interpolation_grid);

    assert(idx_range_batch == IdxRangeBatch(idx_range_alpha));

    IdxRangePolar idx_range_interp_grid(m_idx_range_batched_interpolation_grid);

    DFieldMem<IdxRangeBatchedPolar> alpha_extended_alloc(m_idx_range_batched_interpolation_grid);
    DFieldMem<IdxRangeBatchedPolar> beta_extended_alloc(m_idx_range_batched_interpolation_grid);
    DField<IdxRangeBatchedPolar> alpha_extended(alpha_extended_alloc);
    DField<IdxRangeBatchedPolar> beta_extended(beta_extended_alloc);
    IdxRangeBatchedPolar duplicate_zone_idx_range_extended(
            idx_range_batch,
            idx_range_interp_grid
                    .remove(IdxStep<PolarGridTor1, GridTor2>(2, 0),
                            IdxStep<PolarGridTor1, GridTor2>(2, 0)));
    IdxRangeFull duplicate_zone_idx_range(
            idx_range_batch,
            IdxRangeTor12(idx_range_alpha).remove_last(IdxStep<GridTor1, GridTor2>(1, 0)));

    // The interpolation points coincide outside r=0 so the data is copied
    Kokkos::deep_copy(
            alpha_extended[duplicate_zone_idx_range_extended].allocation_kokkos_view(),
            alpha[duplicate_zone_idx_range].allocation_kokkos_view());
    Kokkos::deep_copy(
            beta_extended[duplicate_zone_idx_range_extended].allocation_kokkos_view(),
            beta[duplicate_zone_idx_range].allocation_kokkos_view());

    // alpha/beta at r=0 is the average of all alpha/beta at r_min
    Idx<PolarGridTor1> o_point(m_idxrange_glob_singular_point.front());
    Idx<GridTor1> around_o_point(get_idx_range<GridTor1>(alpha).front());
    Idx<PolarGridTor1> greville_point_inner(o_point + IdxStep<PolarGridTor1>(1));
    Idx<PolarGridTor1> idx_rmax(
            IdxRange<PolarGridTor1>(m_idx_range_batched_interpolation_grid).back());
    Idx<PolarGridTor1> greville_point_outer(idx_rmax - IdxStep<PolarGridTor1>(1));
    IdxRange<GridTor2> interpolation_idx_range_theta(m_idx_range_batched_interpolation_grid);
    const std::source_location location = std::source_location::current();
    double alpha_centre
            = ddc::parallel_transform_reduce(
                      location.function_name(),
                      Kokkos::DefaultExecutionSpace(),
                      ddc::remove_dims_of<PolarGridTor1>(m_idx_range_batched_interpolation_grid),
                      0.0,
                      ddc::reducer::sum<double>(),
                      KOKKOS_LAMBDA(IdxBatchedTor2 const idx) {
                          return alpha(around_o_point, idx);
                      })
              / interpolation_idx_range_theta.size();
    double beta_centre
            = ddc::parallel_transform_reduce(
                      location.function_name(),
                      Kokkos::DefaultExecutionSpace(),
                      ddc::remove_dims_of<PolarGridTor1>(m_idx_range_batched_interpolation_grid),
                      0.0,
                      ddc::reducer::sum<double>(),
                      KOKKOS_LAMBDA(IdxBatchedTor2 const idx) { return beta(around_o_point, idx); })
              / interpolation_idx_range_theta.size();

    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            ddc::remove_dims_of<PolarGridTor1>(m_idx_range_batched_interpolation_grid),
            KOKKOS_LAMBDA(IdxBatchedTor2 const idx) {
                alpha_extended(o_point, idx) = alpha_centre;
                beta_extended(o_point, idx) = beta_centre;
            });

    // alpha at the second interpolation point and the outer interpolation points
    // can be found with spline interpolation.
    // The second interpolation point is an additional interpolation point around r=r_min/3
    // due to the use of Greville boundary conditions.
    using IdxRangeBatchedBSTor2D = ddc::combine_t<IdxRangeBatch, IdxRangeBSTor12>;
    DFieldMem<IdxRangeBatchedBSTor2D> coef_alloc(
            batched_basis_idx_range(m_spline_builder_tor2d, idx_range_alpha));
    DConstField<IdxRangeBatchedBSTor2D> coef(coef_alloc);
    m_spline_builder_tor2d(get_field(coef_alloc), alpha);

    typename SplineTor2DInterpolatorType::EvaluatorType const& spline_evaluator_tor2d(
            m_spline_evaluator_tor2d);
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            ddc::remove_dims_of<PolarGridTor1>(m_idx_range_batched_interpolation_grid),
            KOKKOS_LAMBDA(IdxBatchedTor2 const idx) {
                IdxBatch idx_batch(idx);
                ConstSplineTor12 coef_batch = coef[idx_batch];
                CoordTor2D coord(ddc::coordinate(greville_point_inner), ddc::coordinate(idx));
                alpha_extended(greville_point_inner, idx)
                        = spline_evaluator_tor2d(coord, coef_batch);
                coord = CoordTor2D(ddc::coordinate(greville_point_outer), ddc::coordinate(idx));
                alpha_extended(greville_point_outer, idx)
                        = spline_evaluator_tor2d(coord, coef_batch);
                coord = CoordTor2D(ddc::coordinate(idx_rmax), ddc::coordinate(idx));
                alpha_extended(idx_rmax, idx) = spline_evaluator_tor2d(coord, coef_batch);
            });

    // beta at the second interpolation point can be found with spline interpolation
    m_spline_builder_tor2d(get_field(coef_alloc), beta);

    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            ddc::remove_dims_of<PolarGridTor1>(m_idx_range_batched_interpolation_grid),
            KOKKOS_LAMBDA(IdxBatchedTor2 const idx) {
                IdxBatch idx_batch(idx);
                ConstSplineTor12 coef_batch = coef[idx_batch];
                CoordTor2D coord(ddc::coordinate(greville_point_inner), ddc::coordinate(idx));
                beta_extended(greville_point_inner, idx)
                        = spline_evaluator_tor2d(coord, coef_batch);
                coord = CoordTor2D(ddc::coordinate(greville_point_outer), ddc::coordinate(idx));
                beta_extended(greville_point_outer, idx)
                        = spline_evaluator_tor2d(coord, coef_batch);
                coord = CoordTor2D(ddc::coordinate(idx_rmax), ddc::coordinate(idx));
                beta_extended(idx_rmax, idx) = spline_evaluator_tor2d(coord, coef_batch);
            });



    // Update the coefficients in the Poisson solver
    m_poisson_solver
            ->update_coefficients(get_const_field(alpha_extended), get_const_field(beta_extended));
}

template <
        class BSplinesTor1,
        class BSplinesTor2,
        class SplineTor2DInterpolatorType,
        class IdxRangeFull>
void PolarSplineFEMAdapter<BSplinesTor1, BSplinesTor2, SplineTor2DInterpolatorType, IdxRangeFull>::
operator()(DField<IdxRangeFull> phi, DConstField<IdxRangeFull> rhs) const
{
    if (m_poisson_solver == nullptr)
        return;

    // Get a spline representation of the rhs using the extrapolation to allow values to be
    // calculated at r<r_min
    using IdxRangeBatchedBSTor2D = ddc::combine_t<IdxRangeBatch, IdxRangeBSTor12>;
    DFieldMem<IdxRangeBatchedBSTor2D> rhs_alloc(
            batched_basis_idx_range(m_spline_builder_tor2d, get_idx_range(phi)));
    m_spline_builder_tor2d(get_field(rhs_alloc), rhs);

    using CoeffEvaluator = typename PoissonSolver::template CoeffEvaluator<
            typename SplineTor2DInterpolatorType::EvaluatorType,
            DConstField<IdxRangeBatchedBSTor2D>>;
    CoeffEvaluator rhs_func(m_spline_evaluator_tor2d, get_const_field(rhs_alloc));

    // Allocate a spline representation of phi to be able to call the most appropriate operator()
    using IdxRangeBatchedPolarBSTor2D
            = ddc::combine_t<IdxRangeBatch, IdxRange<PolarBSplinesTor1Tor2>>;
    IdxRangeBatch idx_range_batch(get_idx_range(phi));
    IdxRangeBatchedPolarBSTor2D idx_range_batched_phi_spline(
            idx_range_batch,
            ddc::discrete_space<PolarBSplinesTor1Tor2>().full_domain());
    DFieldMem<IdxRangeBatchedPolarBSTor2D>
            phi_spline_coef_alloc("phi_spline_coef", idx_range_batched_phi_spline);

    // Call the Poisson solver to get the spline representation of phi.
    // This operator is used as all others rely on values on the alternative "polar" grid.
    (*m_poisson_solver)(get_field(phi_spline_coef_alloc), rhs_func);

    // The spline evaluator is used to get the values at the simulation grid points
    m_polar_spline_evaluator(phi, get_const_field(phi_spline_coef_alloc));
}

template <
        class BSplinesTor1,
        class BSplinesTor2,
        class SplineTor2DInterpolatorType,
        class IdxRangeFull>
void PolarSplineFEMAdapter<BSplinesTor1, BSplinesTor2, SplineTor2DInterpolatorType, IdxRangeFull>::
        get_RZ_on_polar_grid(
                Curvilinear2DToRZ const& mapping,
                DVectorField<IdxRange<PolarGridTor1, GridTor2>, VectorIndexSet<R, Z>> coords) const
{
    const std::source_location location = std::source_location::current();
    IdxRange<GridTor2> interpolation_idx_range_theta(m_idx_range_batched_interpolation_grid);
    IdxRange<PolarGridTor1> non_singular_idx_range_r
            = ddc::select<PolarGridTor1>(m_idx_range_batched_interpolation_grid)
                      .remove_first(
                              ddc::select<PolarGridTor1>(m_idxrange_glob_singular_point).extents());
    IdxRange<PolarGridTor1, GridTor2>
            non_singular_idx_range(non_singular_idx_range_r, interpolation_idx_range_theta);
    // R/Z outside r=0 can be deduced from the mapping using the mapping extrapolation.
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            non_singular_idx_range,
            KOKKOS_LAMBDA(Idx<PolarGridTor1, GridTor2> const idx) {
                Coord<R, Z> coord = mapping(ddc::coordinate(idx));
                ddcHelper::get<R>(coords)(idx) = ddc::get<R>(coord);
                ddcHelper::get<Z>(coords)(idx) = ddc::get<Z>(coord);
            });

    // R/Z at r=0 is the average of the values from the extrapolation to ensure continuity
    Idx<PolarGridTor1> o_point(m_idxrange_glob_singular_point.front());
    double R_centre = ddc::parallel_transform_reduce(
                              location.function_name(),
                              Kokkos::DefaultExecutionSpace(),
                              interpolation_idx_range_theta,
                              0.0,
                              ddc::reducer::sum<double>(),
                              KOKKOS_LAMBDA(Idx<GridTor2> const idx) {
                                  return ddc::get<R>(mapping(ddc::coordinate(
                                          Idx<PolarGridTor1, GridTor2>(o_point, idx))));
                              })
                      / interpolation_idx_range_theta.size();
    double Z_centre = ddc::parallel_transform_reduce(
                              location.function_name(),
                              Kokkos::DefaultExecutionSpace(),
                              interpolation_idx_range_theta,
                              0.0,
                              ddc::reducer::sum<double>(),
                              KOKKOS_LAMBDA(Idx<GridTor2> const idx) {
                                  return ddc::get<Z>(mapping(ddc::coordinate(
                                          Idx<PolarGridTor1, GridTor2>(o_point, idx))));
                              })
                      / interpolation_idx_range_theta.size();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            interpolation_idx_range_theta,
            KOKKOS_LAMBDA(Idx<GridTor2> const idx) {
                ddcHelper::get<R>(coords)(o_point, idx) = R_centre;
                ddcHelper::get<Z>(coords)(o_point, idx) = Z_centre;
            });
}
