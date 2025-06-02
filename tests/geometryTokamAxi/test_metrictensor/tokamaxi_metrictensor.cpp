// SPDX-License-Identifier: MIT
#include <mpi.h>

#include <cmath>
#include <iostream>

#include <ddc/ddc.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <paraconf.h>
#include <pdi.h>

#include "ddc_alias_inline_functions.hpp"
#include "discrete_to_cartesian.hpp"
#include "geometry.hpp"
#include "input.hpp"
#include "output.hpp"
#include "paraconfpp.hpp"
#include "pdi_helper.hpp"
#include "pdi_magnetconfig.yml.hpp"
#include "toroidal_metric_tensor_evaluator.hpp"
#include "toroidal_to_cartesian.hpp"

using std::chrono::steady_clock;

int main(int argc, char** argv)
{
    ::Kokkos::ScopeGuard kokkos_scope(argc, argv);
    ::ddc::ScopeGuard ddc_scope(argc, argv);
    MPI_Init(&argc, &argv);
    PC_tree_t conf_gyselax = PC_parse_string(PDI_CFG);

    PDI_init(conf_gyselax);

    std::string read_input_filename = "GyselaX_TokamAxi_00000.h5";
    std::string write_output_filename = "GyselaX_TokamAxi_magnetconfig.h5";
    int64_t read_input_filename_size = read_input_filename.size();
    int64_t write_output_filename_size = write_output_filename.size();

    std::cout << " Read " << read_input_filename << std::endl;

    PDI_multi_expose(
            "ReadFileNames",
            "read_input_filename_size",
            &read_input_filename_size,
            PDI_OUT,
            "read_input_filename",
            read_input_filename.c_str(),
            PDI_OUT,
            "write_output_filename_size",
            &write_output_filename_size,
            PDI_OUT,
            "write_output_filename",
            write_output_filename.c_str(),
            PDI_OUT,
            NULL);

    //----------------------------------------------
    // Read information from the HDF5 file read_input_filename
    //----------------------------------------------
    steady_clock::time_point const start_read = steady_clock::now();

    //----------------------------------------------
    // Initialisation of the IdxRange
    //----------------------------------------------
    // -- Read breakpoints and grid via PDI and deduce the IdxRange of each directions
    IdxRangeTor1 const idxrange_glob_tor1 = init_spline_dependent_idx_range<
            GridTor1,
            BSplinesTor1,
            SplineInterpPointsR>(conf_gyselax, "tor1");
    IdxRangeTor2 const idxrange_glob_tor2 = init_spline_dependent_idx_range<
            GridTor2,
            BSplinesTor2,
            SplineInterpPointsTor2>(conf_gyselax, "tor2");

    // -- Deduction of the useful global IdxRange
    IdxRangeTor2D const idxrange_glob_tor2d(idxrange_glob_tor1, idxrange_glob_tor2);

    //----------------------------------------------------
    // - Read magnetic configuration
    // -- Read R_coord and Z_coord
    // -- Read B_contra the contravariant components of B
    // -- Read B_norm
    //-----------------------------------------------------
    double R0;
    DFieldMemTor2D_host R_coord_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host Z_coord_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host B_norm_host(idxrange_glob_tor2d);
    DFieldMemTor1_host safety_factor_tor1_host(idxrange_glob_tor1);
    DVectorFieldMemTor2D_host<Rho, Theta, Phi> B_contra_host(idxrange_glob_tor2d);
    ddc::PdiEvent("read_magnetic_config")
            .with("R0", R0)
            .with("R_coord", R_coord_host)
            .with("Z_coord", Z_coord_host)
            .with("B_tor1_contra", ddcHelper::get<Rho>(B_contra_host))
            .with("B_tor2_contra", ddcHelper::get<Theta>(B_contra_host))
            .with("B_tor3_contra", ddcHelper::get<Phi>(B_contra_host))
            .with("B_norm", B_norm_host)
            .with("safety_factor_tor1", safety_factor_tor1_host);
    auto R_coord = ddc::
            create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(R_coord_host));
    auto Z_coord = ddc::
            create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(Z_coord_host));
    auto B_contra_alloc = ddcHelper::
            create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(B_contra_host));
    DVectorFieldTor2D<Rho, Theta, Phi> B_contra = get_field(B_contra_alloc);

    //----------------------------------------------
    // - Read metric tensor
    //----------------------------------------------
    DFieldMemTor2D_host MetricTensor_11_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host MetricTensor_12_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host MetricTensor_21_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host MetricTensor_22_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host MetricTensor_33_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host InverseMetricTensor_11_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host InverseMetricTensor_12_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host InverseMetricTensor_21_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host InverseMetricTensor_22_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host InverseMetricTensor_33_host(idxrange_glob_tor2d);
    ddc::PdiEvent("read_metric_tensor")
            .with("CovariantMetricTensor_11", MetricTensor_11_host)
            .with("CovariantMetricTensor_12", MetricTensor_12_host)
            .with("CovariantMetricTensor_21", MetricTensor_21_host)
            .with("CovariantMetricTensor_22", MetricTensor_22_host)
            .with("CovariantMetricTensor_33", MetricTensor_33_host)
            .with("ContravariantMetricTensor_11", InverseMetricTensor_11_host)
            .with("ContravariantMetricTensor_12", InverseMetricTensor_12_host)
            .with("ContravariantMetricTensor_21", InverseMetricTensor_21_host)
            .with("ContravariantMetricTensor_22", InverseMetricTensor_22_host)
            .with("ContravariantMetricTensor_33", InverseMetricTensor_33_host);

    //-------------------------------------------------------------------
    // Definition of the 3D mapping and the metric tensor evaluator
    // for the transformation coordinates (rho, theta, phi) to (x, y, z)
    //-------------------------------------------------------------------
    // Create splines operators in (rho,theta) direction for metric tensor construction
    // --> Create extrapolation rules
    ddc::ConstantExtrapolationRule<Tor1, Tor2> extrapolation_tor1_min(
            ddc::coordinate(idxrange_glob_tor1.front()));
    ddc::ConstantExtrapolationRule<Tor1, Tor2> extrapolation_tor1_max(
            ddc::coordinate(idxrange_glob_tor1.back()));
    ddc::PeriodicExtrapolationRule<Tor2> extrapolation_tor2;
    // --> Create builder and evaluator
    SplineTor2DBuilder const spline_builder_tor2d(idxrange_glob_tor2d);
    SplineTor2DEvaluator spline_evaluator_tor2d(
            extrapolation_tor1_min,
            extrapolation_tor1_max,
            extrapolation_tor2,
            extrapolation_tor2);

    using Curvilinear2DToRZ = DiscreteToCartesian<R, Z, SplineTor2DEvaluator, Tor1, Tor2>;
    SplineTor2DMem spline_R_alloc(get_spline_idx_range(spline_builder_tor2d));
    SplineTor2DMem spline_Z_alloc(get_spline_idx_range(spline_builder_tor2d));
    SplineTor2D spline_R = get_field(spline_R_alloc);
    SplineTor2D spline_Z = get_field(spline_Z_alloc);
    spline_builder_tor2d(spline_R, get_const_field(R_coord));
    spline_builder_tor2d(spline_Z, get_const_field(Z_coord));
    IdxRangeTor1 idx_range_tor1_centre(idxrange_glob_tor1.front(), IdxStepTor1(1));
    IdxRangeTor2D idx_range_glob_singular_point(idx_range_tor1_centre, idxrange_glob_tor2);
    const Curvilinear2DToRZ mapping_2d(
            get_const_field(spline_R_alloc),
            get_const_field(spline_Z_alloc),
            spline_evaluator_tor2d,
            idx_range_glob_singular_point);
    using ToroidalToCartesianMapping = ToroidalToCartesian<Curvilinear2DToRZ, Phi, X, Y>;
    ToroidalToCartesianMapping mapping(mapping_2d);
    MetricTensorEvaluator<ToroidalToCartesianMapping, Coord<Rho, Theta>> get_metric(mapping);

    //----------------------------------------------
    // Check computation of the magnetic field
    //----------------------------------------------
    auto B_norm_alloc = ddc::
            create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(B_norm_host));
    DFieldTor2D B_norm_tmp = get_field(B_norm_alloc);
    DFieldMemTor2D B_norm_comp_alloc(idxrange_glob_tor2d);
    DFieldTor2D B_norm_comp = get_field(B_norm_comp_alloc);
    norm(Kokkos::DefaultExecutionSpace(), B_norm_comp, get_metric, get_const_field(B_contra));
    double max_error = ddc::parallel_transform_reduce(
            idxrange_glob_tor2d,
            0.0,
            ddc::reducer::max<double>(),
            KOKKOS_LAMBDA(IdxTor2D const itor2d) {
                return Kokkos::fabs(B_norm_tmp(itor2d) - B_norm_comp(itor2d));
            });
    std::cout << "max_error = " << max_error << std::endl;

    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_glob_tor2d,
            KOKKOS_LAMBDA(IdxTor2D const itor2d) {
                double const error = Kokkos::fabs(B_norm_tmp(itor2d) - B_norm_comp(itor2d));
                if (error > 1.e-5) {
                    Kokkos::
                            printf("B_norm = %e - B_norm_comp = %e - diff = %e\n",
                                   B_norm_tmp(itor2d),
                                   B_norm_comp(itor2d),
                                   error);
                }
            });
    DFieldMemTor2D_host B_norm_comp_alloc_host(idxrange_glob_tor2d);
    DFieldTor2D_host B_norm_comp_host = get_field(B_norm_comp_alloc_host);
    ddc::parallel_deepcopy(B_norm_comp_host, B_norm_comp);
    ddc::expose_to_pdi("B_norm", B_norm_comp_host);

    //----------------------------------------------
    // Mesh saving (grid and breakpoints in all directions)
    //----------------------------------------------
    expose_mesh_to_pdi(
            "breakpoints_tor1",
            ddc::discrete_space<BSplinesTor1>().break_point_domain());
    expose_mesh_to_pdi("grid_tor1", idxrange_glob_tor1);
    expose_mesh_to_pdi(
            "breakpoints_tor2",
            ddc::discrete_space<BSplinesTor2>().break_point_domain());
    expose_mesh_to_pdi("grid_tor2", idxrange_glob_tor2);

    ddc::PdiEvent("write_fixed_quantities");

    std::cout << " Write " << write_output_filename << std::endl;

    PDI_finalize();
    MPI_Finalize();
}
