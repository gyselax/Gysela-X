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
#include "geometry.hpp"
#include "input.hpp"
#include "output.hpp"
#include "paraconfpp.hpp"
#include "pdi_helper.hpp"
#include "pdi_magnetconfig.yml.hpp"
#include "toroidal_to_pseudocylindrical.hpp"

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
    IdxRangeTor2D const idxrange_glob_tor2D(idxrange_glob_tor1, idxrange_glob_tor2);

    //----------------------------------------------
    // - Read magnetic configuration
    // -- Read R_coord and Z_coord
    // -- Read B_norm
    //----------------------------------------------
    double R0;
    DFieldMemTor2D_host R_coord_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host Z_coord_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host B_norm_host(idxrange_glob_tor2D);
    DFieldMemTor1_host safety_factor_tor1_host(idxrange_glob_tor1);
    DFieldMemTor1_host dPsidr_tor1_host(idxrange_glob_tor1);
    DFieldMemTor1_host current_tor1_host(idxrange_glob_tor1);
    ddc::PdiEvent("read_magnetic_config")
            .with("R0", R0)
            .with("R_coord", R_coord_host)
            .with("Z_coord", Z_coord_host)
            .with("B_norm", B_norm_host)
            .with("safety_factor_tor1", safety_factor_tor1_host)
            .with("dPsidr_tor1", dPsidr_tor1_host)
            .with("current_tor1", current_tor1_host);

    //----------------------------------------------
    // - Read metric tensor
    //----------------------------------------------
    DFieldMemTor2D_host MetricTensor_11_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host MetricTensor_12_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host MetricTensor_21_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host MetricTensor_22_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host MetricTensor_33_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host InverseMetricTensor_11_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host InverseMetricTensor_12_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host InverseMetricTensor_21_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host InverseMetricTensor_22_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host InverseMetricTensor_33_host(idxrange_glob_tor2D);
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

    //VG////------------------------------------------------------
    //VG//// Definition of the 3D mapping for the transformation coordinates (R, Z, phi) from (X,)
    //VG////------------------------------------------------------
    //VG//using Mapping2D = DiscreteToCartesian<R, Z, SplineTor2DEvaluator, Tor1, Tor2>;

    //VG//auto R_coord = ddc::
    //VG//        create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(R_coord_host));
    //VG//auto Z_coord = ddc::
    //VG//        create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(Z_coord_host));
    //VG//SplineTor2DMem spline_R_alloc(get_spline_idx_range(spline_builder_tor2d));
    //VG//SplineTor2DMem spline_Z_alloc(get_spline_idx_range(spline_builder_tor2d));
    //VG//spline_builder_tor2d(get_field(spline_R_alloc), get_const_field(R_coord));
    //VG//spline_builder_tor2d(get_field(spline_Z_alloc), get_const_field(Z_coord));
    //VG//IdxRangeTor1 idx_range_tor1_centre(idxrange_glob_tor1.front(), IdxStepTor1(1));
    //VG//IdxRangeTor2D idx_range_glob_singular_point(idx_range_tor1_centre, idxrange_glob_tor2);
    //VG//const Mapping2D
    //VG//        mapping_2d(get_const_field(spline_R_alloc),
    //VG//                get_const_field(spline_Z_alloc),
    //VG//                spline_evaluator_tor2d,
    //VG//                idx_range_glob_singular_point);
    //VG//ToroidalToPseudoCylindrical<Mapping2D, Phi> mapping(mapping_2d);

    //----------------------------------------------
    // Check computation of the magnetic field
    //----------------------------------------------
    DFieldMemTor2D_host Bnorm_computed_alloc_host(idxrange_glob_tor2D);
    DFieldTor2D_host Bnorm_computed_host(Bnorm_computed_alloc_host);
    ddc::for_each(idxrange_glob_tor2D, [&](IdxTor2D const idx_tor2d) {
        IdxTor1 const idx_tor1(idx_tor2d);
        //[TODO] Write the true formula for B
        Bnorm_computed_host(idx_tor2d) = B_norm_host(idx_tor2d);
    });
    ddc::expose_to_pdi("B_norm", Bnorm_computed_host);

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
