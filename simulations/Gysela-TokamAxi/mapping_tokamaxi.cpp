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
        DConstFieldTor2D_host const& Z_coord_alloc_host,
        ToroidalToCartesianMetricTensorEvaluator::StorageMemType& precomputed_metric_alloc)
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
    IdxRangeTor1 idxrange_tor1_centre(idxrange_RZ_tor1.front(), IdxStepTor1(0));
    IdxRangeTor2D idxrange_glob_singular_point(idxrange_tor1_centre, idxrange_RZ_tor2);

    const Curvilinear2DToRZ mapping_tor2d_to_RZ(
            get_const_field(spline_R_alloc),
            get_const_field(spline_Z_alloc),
            spline_evaluator_tor2d,
            idxrange_glob_singular_point);

    ToroidalAxiToCartesianMapping mapping_tor3d_to_cartesian(mapping_tor2d_to_RZ);
    ToroidalToCartesianMetricTensorEvaluator
            get_metric_tor3d_to_cartesian(mapping_tor3d_to_cartesian, precomputed_metric_alloc);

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
