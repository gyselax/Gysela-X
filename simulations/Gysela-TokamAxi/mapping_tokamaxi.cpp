// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>
#include <sstream>

#include <ddc/ddc.hpp>

#include "io_helpers.hpp"
#include "mapping_tokamaxi.hpp"

using std::cerr;
using std::cout;
using std::endl;

MappingData initialise_mapping_and_metric(
        SplineTor2DBuilder const& spline_builder_tor2d,
        SplineTor2DEvaluator const& spline_evaluator_tor2d,
        DConstFieldTor2D_host const& R_coord_alloc_host,
        DConstFieldTor2D_host const& Z_coord_alloc_host)
{
    SplineTor2DMem spline_R_alloc(get_spline_idx_range(spline_builder_tor2d));
    SplineTor2DMem spline_Z_alloc(get_spline_idx_range(spline_builder_tor2d));

    auto R_coord = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(R_coord_alloc_host));
    auto Z_coord = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(Z_coord_alloc_host));
    IdxRangeTor2D idxrange_RZ_tor2d = get_idx_range(R_coord);
    IdxRangeTor1 idxrange_RZ_tor1(idxrange_RZ_tor2d);
    IdxRangeTor2 idxrange_RZ_tor2(idxrange_RZ_tor2d);

    SplineTor2D spline_R = get_field(spline_R_alloc);
    SplineTor2D spline_Z = get_field(spline_Z_alloc);
    spline_builder_tor2d(spline_R, get_const_field(R_coord));
    spline_builder_tor2d(spline_Z, get_const_field(Z_coord));
    IdxRangeTor1 idxrange_tor1_centre(idxrange_RZ_tor1.front(), IdxStepTor1(1));
    IdxRangeTor2D idxrange_glob_singular_point(idxrange_tor1_centre, idxrange_RZ_tor2);

    const Curvilinear2DToRZ mapping_tor2d_to_RZ(
            get_const_field(spline_R_alloc),
            get_const_field(spline_Z_alloc),
            spline_evaluator_tor2d,
            idxrange_glob_singular_point);

    ddc::init_discrete_space<PolarBSplinesTor1Tor2>(mapping_tor2d_to_RZ);

    ToroidalAxiToCartesianMapping mapping_tor3d_to_cartesian(mapping_tor2d_to_RZ);
    ToroidalToCartesianMetricTensorEvaluator get_metric_tor3d_to_cartesian(
            mapping_tor3d_to_cartesian);

    //VG//baoter
    FieldMem<CoordTor2D, IdxRangeTor2D> coord_tor2d_centre_field_alloc(
            idxrange_glob_singular_point);
    Field<CoordTor2D, IdxRangeTor2D> coord_tor2d_centre_field
            = get_field(coord_tor2d_centre_field_alloc);
    FieldMem<Coord<R, Z>, IdxRangeTor2D> coord_RZ_centre_field_alloc(idxrange_glob_singular_point);
    Field<Coord<R, Z>, IdxRangeTor2D> coord_RZ_centre_field
            = get_field(coord_RZ_centre_field_alloc);
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_glob_singular_point,
            KOKKOS_LAMBDA(IdxTor2D const idx_singular_point) {
                CoordTor2D coord_ij = ddc::coordinate(idx_singular_point);
                coord_tor2d_centre_field(idx_singular_point) = coord_ij;
                coord_RZ_centre_field(idx_singular_point) = mapping_tor2d_to_RZ(coord_ij);
            });
    //std::cout << "coord_singular (rho,theta) = " << coord_tor2d_centre_field << std::endl;
    //std::cout << "coord_singular (R,Z) = " << coord_RZ_centre_field << std::endl;
    //VG//eaoter

    return {std::move(spline_R_alloc),
            std::move(spline_Z_alloc),
            std::move(idxrange_RZ_tor2d),
            std::move(mapping_tor2d_to_RZ),
            std::move(mapping_tor3d_to_cartesian),
            std::move(get_metric_tor3d_to_cartesian)};
}


void io_mapping(MappingData const& mapping_data)
{
    DFieldMemTor2D Jacobian_determinant_alloc(mapping_data.idxrange_RZ_tor2D);
    DFieldTor2D Jacobian_determinant(get_field(Jacobian_determinant_alloc));

    ToroidalAxiToCartesianMapping mapping_tor3d_to_cartesian_proxy
            = mapping_data.mapping_tor3d_to_cartesian;
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            mapping_data.idxrange_RZ_tor2D,
            KOKKOS_LAMBDA(IdxTor2D const idx_RZ_tor2D) {
                CoordTor2D coord_ij = ddc::coordinate(idx_RZ_tor2D);
                double const jacobian_det = mapping_tor3d_to_cartesian_proxy.jacobian(coord_ij);
                Jacobian_determinant(idx_RZ_tor2D) = jacobian_det;
            });
    PDI_PlotCS(Jacobian_determinant, "Jacobian_determinant");
}
