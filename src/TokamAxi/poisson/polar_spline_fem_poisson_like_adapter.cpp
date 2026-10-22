#include "polar_spline_fem_poisson_like_adapter.hpp"

PolarSplineFEMAdapter::PolarSplineFEMAdapter(
        Curvilinear2DToRZ const& mapping,
        SplineTor2DInterpolator const& spline_interpolator_tor2d,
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
    IdxRangeTor2D original_interpolation_idx_range = m_spline_builder_tor2d.interpolation_domain();
    IdxRangeTor1 original_idx_range_tor1(original_interpolation_idx_range);
    IdxRangeTor2 idx_range_tor2(original_interpolation_idx_range);
    tor1_break_points.push_back(CoordTor1(ddc::coordinate(original_idx_range_tor1.front()) / 3.0));
    for (IdxTor1 itor1 : original_idx_range_tor1) {
        tor1_break_points.push_back(ddc::coordinate(itor1));
    }
    tor1_break_points.insert(tor1_break_points.end() - 1, CoordTor1(outer_greville_point));
    // Initialise the interpolation points of the radial component of the polar splines.
    ddc::init_discrete_space<PolarGridTor1>(tor1_break_points);

    // Find the index range for the interpolation for the polar splines
    IdxRange<PolarGridTor1> idx_range_interpolation_grid_r(
            Idx<PolarGridTor1> {0},
            IdxStep<PolarGridTor1> {tor1_break_points.size()});
    m_idx_range_interpolation_grid
            = IdxRange<PolarGridTor1, GridTor2>(idx_range_interpolation_grid_r, idx_range_tor2);
    m_idxrange_glob_singular_point = IdxRange<PolarGridTor1, GridTor2>(
            ddc::select<PolarGridTor1>(m_idx_range_interpolation_grid)
                    .take_first(IdxStep<PolarGridTor1> {1}),
            ddc::select<GridTor2>(m_idx_range_interpolation_grid));

    m_polar_spline_interpolator_tor2d = std::make_unique<PolarSplineTor2DInterpolator>(
            m_idx_range_interpolation_grid,
            m_centre_bound,
            m_spline_evaluator_tor2d.template upper_extrapolation_rule<0>(),
            m_spline_evaluator_tor2d.template lower_extrapolation_rule<1>(),
            m_spline_evaluator_tor2d.template upper_extrapolation_rule<1>());

    // Find R/Z at the interpolation points that are relevant for the polar splines
    DVectorFieldMem<IdxRange<PolarGridTor1, GridTor2>, VectorIndexSet<R, Z>> coord_alloc(
            m_idx_range_interpolation_grid);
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
            m_idxrange_glob_singular_point);

    // Initialise the polar bsplines
    ddc::init_discrete_space<PolarBSplinesTor1Tor2>(to_centre_mapping_tor2d_to_RZ);

    // Get a metric tensor that can be evaluated up to r=0
    MetricTensorEvaluator<PolarCurvilinear2DToRZ> get_metric_tensor(to_centre_mapping_tor2d_to_RZ);

    // Create the Poisson solver based on the polar bsplines
    m_poisson_solver = std::make_unique<PoissonSolver>(
            to_centre_mapping_tor2d_to_RZ,
            get_metric_tensor,
            *m_polar_spline_interpolator_tor2d,
            m_idx_range_interpolation_grid,
            max_iter,
            res_tol,
            batch_solver_logger,
            preconditioner_max_block_size,
            residual_norm);
}

void PolarSplineFEMAdapter::update_coefficients(
        DConstField<IdxRangeTor2D> alpha,
        DConstField<IdxRangeTor2D> beta)
{
    DFieldMem<IdxRange<PolarGridTor1, GridTor2>> alpha_extended_alloc(
            m_idx_range_interpolation_grid);
    DFieldMem<IdxRange<PolarGridTor1, GridTor2>> beta_extended_alloc(
            m_idx_range_interpolation_grid);
    DField<IdxRange<PolarGridTor1, GridTor2>> alpha_extended(alpha_extended_alloc);
    DField<IdxRange<PolarGridTor1, GridTor2>> beta_extended(beta_extended_alloc);
    IdxRange<PolarGridTor1, GridTor2> duplicate_zone_idx_range_extended
            = m_idx_range_interpolation_grid
                      .remove(IdxStep<PolarGridTor1, GridTor2>(2, 0),
                              IdxStep<PolarGridTor1, GridTor2>(2, 0));
    IdxRange<GridTor1, GridTor2> duplicate_zone_idx_range
            = get_idx_range(alpha).remove_last(IdxStep<GridTor1, GridTor2>(1, 0));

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
    Idx<PolarGridTor1> idx_rmax(IdxRange<PolarGridTor1>(m_idx_range_interpolation_grid).back());
    Idx<PolarGridTor1> greville_point_outer(idx_rmax - IdxStep<PolarGridTor1>(1));
    IdxRange<GridTor2> interpolation_idx_range_theta(m_idx_range_interpolation_grid);
    const std::source_location location = std::source_location::current();
    double alpha_centre
            = ddc::parallel_transform_reduce(
                      location.function_name(),
                      Kokkos::DefaultExecutionSpace(),
                      ddc::select<GridTor2>(m_idx_range_interpolation_grid),
                      0.0,
                      ddc::reducer::sum<double>(),
                      KOKKOS_LAMBDA(Idx<GridTor2> const idx) { return alpha(around_o_point, idx); })
              / interpolation_idx_range_theta.size();
    double beta_centre
            = ddc::parallel_transform_reduce(
                      location.function_name(),
                      Kokkos::DefaultExecutionSpace(),
                      ddc::select<GridTor2>(m_idx_range_interpolation_grid),
                      0.0,
                      ddc::reducer::sum<double>(),
                      KOKKOS_LAMBDA(Idx<GridTor2> const idx) { return beta(around_o_point, idx); })
              / interpolation_idx_range_theta.size();

    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            ddc::select<GridTor2>(m_idx_range_interpolation_grid),
            KOKKOS_LAMBDA(Idx<GridTor2> const idx) {
                alpha_extended(o_point, idx) = alpha_centre;
                beta_extended(o_point, idx) = beta_centre;
            });

    // alpha at the second interpolation point and the outer interpolation points
    // can be found with spline interpolation.
    // The second interpolation point is an additional interpolation point around r=r_min/3
    // due to the use of Greville boundary conditions.
    SplineTor2DMem coef_alloc(get_spline_idx_range(m_spline_builder_tor2d));
    ConstSplineTor2D coef(coef_alloc);
    m_spline_builder_tor2d(get_field(coef_alloc), alpha);

    SplineTor2DEvaluator const& spline_evaluator_tor2d(m_spline_evaluator_tor2d);
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            ddc::select<GridTor2>(m_idx_range_interpolation_grid),
            KOKKOS_LAMBDA(Idx<GridTor2> const idx) {
                CoordTor2D coord(ddc::coordinate(greville_point_inner), ddc::coordinate(idx));
                alpha_extended(greville_point_inner, idx) = spline_evaluator_tor2d(coord, coef);
                coord = CoordTor2D(ddc::coordinate(greville_point_outer), ddc::coordinate(idx));
                alpha_extended(greville_point_outer, idx) = spline_evaluator_tor2d(coord, coef);
                coord = CoordTor2D(ddc::coordinate(idx_rmax), ddc::coordinate(idx));
                alpha_extended(idx_rmax, idx) = spline_evaluator_tor2d(coord, coef);
            });

    // beta at the second interpolation point can be found with spline interpolation
    m_spline_builder_tor2d(get_field(coef_alloc), beta);

    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            ddc::select<GridTor2>(m_idx_range_interpolation_grid),
            KOKKOS_LAMBDA(Idx<GridTor2> const idx) {
                CoordTor2D coord(ddc::coordinate(greville_point_inner), ddc::coordinate(idx));
                beta_extended(greville_point_inner, idx) = spline_evaluator_tor2d(coord, coef);
                coord = CoordTor2D(ddc::coordinate(greville_point_outer), ddc::coordinate(idx));
                beta_extended(greville_point_outer, idx) = spline_evaluator_tor2d(coord, coef);
                coord = CoordTor2D(ddc::coordinate(idx_rmax), ddc::coordinate(idx));
                beta_extended(idx_rmax, idx) = spline_evaluator_tor2d(coord, coef);
            });



    // Update the coefficients in the Poisson solver
    m_poisson_solver
            ->update_coefficients(get_const_field(alpha_extended), get_const_field(beta_extended));
}

void PolarSplineFEMAdapter::operator()(DFieldTor2D phi, DConstFieldTor2D rhs) const
{
    // Get a spline representation of the rhs using the extrapolation to allow values to be
    // calculated at r<r_min
    SplineTor2DMem rhs_alloc(get_spline_idx_range(m_spline_builder_tor2d));
    m_spline_builder_tor2d(get_field(rhs_alloc), rhs);
    PoissonSolver::CoeffEvaluator<SplineTor2DEvaluator, ConstSplineTor2D>
            rhs_func(m_spline_evaluator_tor2d, get_const_field(rhs_alloc));

    // Allocate a spline representation of phi to be able to call the most appropriate operator()
    DFieldMem<IdxRange<PolarBSplinesTor1Tor2>> phi_spline_coef_alloc(
            "phi_spline_coef",
            ddc::discrete_space<PolarBSplinesTor1Tor2>().full_domain());

    // Call the Poisson solver to get the spline representation of phi.
    // This operator is used as all others rely on values on the alternative "polar" grid.
    (*m_poisson_solver)(get_field(phi_spline_coef_alloc), rhs_func);

    // The spline evaluator is used to get the values at the simulation grid points
    m_polar_spline_evaluator(phi, get_const_field(phi_spline_coef_alloc));
}

void PolarSplineFEMAdapter::get_RZ_on_polar_grid(
        Curvilinear2DToRZ const& mapping,
        DVectorField<IdxRange<PolarGridTor1, GridTor2>, VectorIndexSet<R, Z>> coords) const
{
    const std::source_location location = std::source_location::current();
    IdxRange<GridTor2> interpolation_idx_range_theta(m_idx_range_interpolation_grid);
    IdxRange<PolarGridTor1> non_singular_idx_range_r
            = ddc::select<PolarGridTor1>(m_idx_range_interpolation_grid)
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
