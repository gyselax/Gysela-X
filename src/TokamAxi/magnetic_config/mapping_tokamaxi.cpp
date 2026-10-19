// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>

#include <ddc/ddc.hpp>

#include "ddc_aliases_tokamaxi.hpp"
#include "io_helpers.hpp"
#include "mapping_tokamaxi.hpp"


MappingData initialise_mapping(
        IdxRangeTor2D const& idxrange_glob_tor2d,
        SplineTor2DInterpolator const& spline_interpolator_tor2d,
        ToroidalToCartesianMetricTensorEvaluator::StorageMemType& precomputed_metric_alloc)
{
    DFieldMemTor2D_host R_coord_alloc_host("R_coord_host", idxrange_glob_tor2d);
    DFieldMemTor2D_host Z_coord_alloc_host("Z_coord_host", idxrange_glob_tor2d);

    ddc::PdiEvent("read_mapping")
            .with("R_coord", R_coord_alloc_host)
            .with("Z_coord", Z_coord_alloc_host);

    auto R_coord = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(R_coord_alloc_host));
    auto Z_coord = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(Z_coord_alloc_host));

    IdxRangeTor2D idxrange_RZ_tor2d = get_idx_range(R_coord);
    IdxRangeTor1 idxrange_RZ_tor1(idxrange_RZ_tor2d);
    IdxRangeTor2 idxrange_RZ_tor2(idxrange_RZ_tor2d);

    VectorSplineTor2DMem<R, Z> spline_RZ_alloc(
            get_spline_idx_range(spline_interpolator_tor2d.get_builder()));
    VectorSplineTor2D<R, Z> spline_RZ = get_field(spline_RZ_alloc);
    spline_interpolator_tor2d.get_builder()(ddcHelper::get<R>(spline_RZ), get_const_field(R_coord));
    spline_interpolator_tor2d.get_builder()(ddcHelper::get<Z>(spline_RZ), get_const_field(Z_coord));
    IdxRangeTor1 idxrange_tor1_centre(idxrange_RZ_tor1.front(), IdxStepTor1(0));
    IdxRangeTor2D idxrange_glob_singular_point(idxrange_tor1_centre, idxrange_RZ_tor2);

    const Curvilinear2DToRZ
            mapping_tor2d_to_RZ(spline_RZ, spline_interpolator_tor2d.get_evaluator());

    ToroidalAxiToCartesianMapping mapping_tor3d_to_cartesian(mapping_tor2d_to_RZ);
    ToroidalToCartesianMetricTensorEvaluator
            get_metric_tor3d_to_cartesian(mapping_tor3d_to_cartesian, precomputed_metric_alloc);

    // Pre-computed Jacobian
    DFieldMemTor2D jacobian_alloc("jacobian", idxrange_glob_tor2d);
    DFieldTor2D jacobian = get_field(jacobian_alloc);
    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idxrange_glob_tor2d,
            KOKKOS_LAMBDA(IdxTor2D const idx_B) {
                auto const coord_point = ddc::coordinate(idx_B);
                jacobian(idx_B) = mapping_tor3d_to_cartesian.jacobian(coord_point);
            });

    return {std::move(spline_RZ_alloc),
            std::move(idxrange_RZ_tor2d),
            std::move(mapping_tor2d_to_RZ),
            std::move(mapping_tor3d_to_cartesian),
            std::move(get_metric_tor3d_to_cartesian),
            std::move(jacobian_alloc),
            std::move(jacobian)};
}


void PDIplot_mapping(MappingData const& mapping_data)
{
    DFieldMemTor2D Jacobian_determinant_alloc(mapping_data.idxrange_RZ_tor2D);
    DFieldTor2D Jacobian_determinant(get_field(Jacobian_determinant_alloc));

    DFieldMemTor2D CovariantMetricTensor_11_alloc(
            "CovariantMetricTensor_11",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D CovariantMetricTensor_12_alloc(
            "CovariantMetricTensor_12",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D CovariantMetricTensor_13_alloc(
            "CovariantMetricTensor_13",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D CovariantMetricTensor_21_alloc(
            "CovariantMetricTensor_21",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D CovariantMetricTensor_22_alloc(
            "CovariantMetricTensor_22",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D CovariantMetricTensor_23_alloc(
            "CovariantMetricTensor_23",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D CovariantMetricTensor_31_alloc(
            "CovariantMetricTensor_31",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D CovariantMetricTensor_32_alloc(
            "CovariantMetricTensor_32",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D CovariantMetricTensor_33_alloc(
            "CovariantMetricTensor_33",
            mapping_data.idxrange_RZ_tor2D);

    DFieldTor2D CovariantMetricTensor_11(CovariantMetricTensor_11_alloc);
    DFieldTor2D CovariantMetricTensor_12(CovariantMetricTensor_12_alloc);
    DFieldTor2D CovariantMetricTensor_13(CovariantMetricTensor_13_alloc);
    DFieldTor2D CovariantMetricTensor_21(CovariantMetricTensor_21_alloc);
    DFieldTor2D CovariantMetricTensor_22(CovariantMetricTensor_22_alloc);
    DFieldTor2D CovariantMetricTensor_23(CovariantMetricTensor_23_alloc);
    DFieldTor2D CovariantMetricTensor_31(CovariantMetricTensor_31_alloc);
    DFieldTor2D CovariantMetricTensor_32(CovariantMetricTensor_32_alloc);
    DFieldTor2D CovariantMetricTensor_33(CovariantMetricTensor_33_alloc);

    DFieldMemTor2D ContravariantMetricTensor_11_alloc(
            "ContravariantMetricTensor_11",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D ContravariantMetricTensor_12_alloc(
            "ContravariantMetricTensor_12",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D ContravariantMetricTensor_13_alloc(
            "ContravariantMetricTensor_13",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D ContravariantMetricTensor_21_alloc(
            "ContravariantMetricTensor_21",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D ContravariantMetricTensor_22_alloc(
            "ContravariantMetricTensor_22",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D ContravariantMetricTensor_23_alloc(
            "ContravariantMetricTensor_23",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D ContravariantMetricTensor_31_alloc(
            "ContravariantMetricTensor_31",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D ContravariantMetricTensor_32_alloc(
            "ContravariantMetricTensor_32",
            mapping_data.idxrange_RZ_tor2D);
    DFieldMemTor2D ContravariantMetricTensor_33_alloc(
            "ContravariantMetricTensor_33",
            mapping_data.idxrange_RZ_tor2D);

    DFieldTor2D ContravariantMetricTensor_11(ContravariantMetricTensor_11_alloc);
    DFieldTor2D ContravariantMetricTensor_12(ContravariantMetricTensor_12_alloc);
    DFieldTor2D ContravariantMetricTensor_13(ContravariantMetricTensor_13_alloc);
    DFieldTor2D ContravariantMetricTensor_21(ContravariantMetricTensor_21_alloc);
    DFieldTor2D ContravariantMetricTensor_22(ContravariantMetricTensor_22_alloc);
    DFieldTor2D ContravariantMetricTensor_23(ContravariantMetricTensor_23_alloc);
    DFieldTor2D ContravariantMetricTensor_31(ContravariantMetricTensor_31_alloc);
    DFieldTor2D ContravariantMetricTensor_32(ContravariantMetricTensor_32_alloc);
    DFieldTor2D ContravariantMetricTensor_33(ContravariantMetricTensor_33_alloc);

    ToroidalAxiToCartesianMapping const& mapping_tor3d_to_cartesian_proxy
            = mapping_data.mapping_tor3d_to_cartesian;
    ToroidalToCartesianMetricTensorEvaluator const& get_metric
            = mapping_data.get_metric_tor3d_to_cartesian;

    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            mapping_data.idxrange_RZ_tor2D,
            KOKKOS_LAMBDA(IdxTor2D const idx_RZ_tor2D) {
                CoordTor2D coord_ij = ddc::coordinate(idx_RZ_tor2D);
                double const jacobian_det = mapping_tor3d_to_cartesian_proxy.jacobian(coord_ij);
                Jacobian_determinant(idx_RZ_tor2D) = jacobian_det;

                Tensor metric = get_metric(coord_ij);
                CovariantMetricTensor_11(idx_RZ_tor2D) = ddcHelper::get<Tor1_cov, Tor1_cov>(metric);
                CovariantMetricTensor_12(idx_RZ_tor2D) = ddcHelper::get<Tor1_cov, Tor2_cov>(metric);
                CovariantMetricTensor_13(idx_RZ_tor2D) = ddcHelper::get<Tor1_cov, Tor3_cov>(metric);
                CovariantMetricTensor_21(idx_RZ_tor2D) = ddcHelper::get<Tor2_cov, Tor1_cov>(metric);
                CovariantMetricTensor_22(idx_RZ_tor2D) = ddcHelper::get<Tor2_cov, Tor2_cov>(metric);
                CovariantMetricTensor_23(idx_RZ_tor2D) = ddcHelper::get<Tor2_cov, Tor3_cov>(metric);
                CovariantMetricTensor_31(idx_RZ_tor2D) = ddcHelper::get<Tor3_cov, Tor1_cov>(metric);
                CovariantMetricTensor_32(idx_RZ_tor2D) = ddcHelper::get<Tor3_cov, Tor2_cov>(metric);
                CovariantMetricTensor_33(idx_RZ_tor2D) = ddcHelper::get<Tor3_cov, Tor3_cov>(metric);

                Tensor inv_metric = get_metric.inverse(coord_ij);
                ContravariantMetricTensor_11(idx_RZ_tor2D) = ddcHelper::get<Tor1, Tor1>(inv_metric);
                ContravariantMetricTensor_12(idx_RZ_tor2D) = ddcHelper::get<Tor1, Tor2>(inv_metric);
                ContravariantMetricTensor_13(idx_RZ_tor2D) = ddcHelper::get<Tor1, Tor3>(inv_metric);
                ContravariantMetricTensor_21(idx_RZ_tor2D) = ddcHelper::get<Tor2, Tor1>(inv_metric);
                ContravariantMetricTensor_22(idx_RZ_tor2D) = ddcHelper::get<Tor2, Tor2>(inv_metric);
                ContravariantMetricTensor_23(idx_RZ_tor2D) = ddcHelper::get<Tor2, Tor3>(inv_metric);
                ContravariantMetricTensor_31(idx_RZ_tor2D) = ddcHelper::get<Tor3, Tor1>(inv_metric);
                ContravariantMetricTensor_32(idx_RZ_tor2D) = ddcHelper::get<Tor3, Tor2>(inv_metric);
                ContravariantMetricTensor_33(idx_RZ_tor2D) = ddcHelper::get<Tor3, Tor3>(inv_metric);
            });

    PDI_PlotCS(Jacobian_determinant, "Jacobian_determinant");

    PDI_PlotCS(CovariantMetricTensor_11, "CovariantMetricTensor_11");
    PDI_PlotCS(CovariantMetricTensor_12, "CovariantMetricTensor_12");
    PDI_PlotCS(CovariantMetricTensor_13, "CovariantMetricTensor_13");
    PDI_PlotCS(CovariantMetricTensor_21, "CovariantMetricTensor_21");
    PDI_PlotCS(CovariantMetricTensor_22, "CovariantMetricTensor_22");
    PDI_PlotCS(CovariantMetricTensor_23, "CovariantMetricTensor_23");
    PDI_PlotCS(CovariantMetricTensor_31, "CovariantMetricTensor_31");
    PDI_PlotCS(CovariantMetricTensor_32, "CovariantMetricTensor_32");
    PDI_PlotCS(CovariantMetricTensor_33, "CovariantMetricTensor_33");

    PDI_PlotCS(ContravariantMetricTensor_11, "ContravariantMetricTensor_11");
    PDI_PlotCS(ContravariantMetricTensor_12, "ContravariantMetricTensor_12");
    PDI_PlotCS(ContravariantMetricTensor_13, "ContravariantMetricTensor_13");
    PDI_PlotCS(ContravariantMetricTensor_21, "ContravariantMetricTensor_21");
    PDI_PlotCS(ContravariantMetricTensor_22, "ContravariantMetricTensor_22");
    PDI_PlotCS(ContravariantMetricTensor_23, "ContravariantMetricTensor_23");
    PDI_PlotCS(ContravariantMetricTensor_31, "ContravariantMetricTensor_31");
    PDI_PlotCS(ContravariantMetricTensor_32, "ContravariantMetricTensor_32");
    PDI_PlotCS(ContravariantMetricTensor_33, "ContravariantMetricTensor_33");
}
