// SPDX-License-Identifier: MIT
#include <mpi.h>

#include <cmath>
#include <iostream>
#include <ostream>

#include <ddc/ddc.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "batched_curl.hpp"
#include "central_fdm_partial_derivatives.hpp"
#include "constant_partial_derivatives.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases_tokamaxi.hpp"
#include "divergence_tokamaxi.hpp"
#include "geometry_tokamaxi.hpp"
#include "io_helpers.hpp"
#include "l_norm_tools.hpp"
#include "magnetconfig_tokamaxi.hpp"
#include "mapping_tokamaxi.hpp"
#include "mesh_tokamaxi.hpp"
#include "mpi_scope_guard.hpp"
#include "output.hpp"
#include "pdi_magnetconfig.yml.hpp"
#include "spline_definitions_tokamaxi.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp"

using std::chrono::steady_clock;

void compare_mu0J_curlB(
        DVectorConstFieldTor2D<Rho, Theta, Phi> const curlB_contra,
        double threshold = 1.e-6,
        bool logical_PDIplot_CS = false)
{
    DVectorFieldMemTor2D<Rho, Theta, Phi>
            mu0J_contra_alloc("mu0J_contra", get_idx_range(curlB_contra));
    DVectorFieldTor2D<Rho, Theta, Phi> mu0J_contra(get_field(mu0J_contra_alloc));

    auto mu0J_contra_alloc_host = ddcHelper::create_mirror_view_and_copy(
            Kokkos::DefaultHostExecutionSpace(),
            get_field(mu0J_contra_alloc));

    ddc::PdiEvent("read_mu0J_contra")
            .with("mu0J_tor1_contra", ddcHelper::get<Rho>(mu0J_contra_alloc_host))
            .with("mu0J_tor2_contra", ddcHelper::get<Theta>(mu0J_contra_alloc_host))
            .with("mu0J_tor3_contra", ddcHelper::get<Phi>(mu0J_contra_alloc_host));

    ddcHelper::deepcopy(get_field(mu0J_contra_alloc), get_const_field(mu0J_contra_alloc_host));

    if (logical_PDIplot_CS) {
        PDI_PlotCS(ddcHelper::get<Rho>(get_field(mu0J_contra_alloc)), "mu0J_contra_rho");
        PDI_PlotCS(ddcHelper::get<Theta>(get_field(mu0J_contra_alloc)), "mu0J_contra_theta");
        PDI_PlotCS(ddcHelper::get<Phi>(get_field(mu0J_contra_alloc)), "mu0J_contra_phi");
        PDI_SaveCS(ddcHelper::get<Rho>(get_field(mu0J_contra_alloc)), "mu0J_contra_rho");
        PDI_SaveCS(ddcHelper::get<Theta>(get_field(mu0J_contra_alloc)), "mu0J_contra_theta");
        PDI_SaveCS(ddcHelper::get<Phi>(get_field(mu0J_contra_alloc)), "mu0J_contra_phi");
    }

    double max_diff_rho = error_norm_inf(
            Kokkos::DefaultExecutionSpace(),
            ddcHelper::get<Rho>(get_const_field(mu0J_contra)),
            ddcHelper::get<Rho>(curlB_contra));
    double max_diff_theta = error_norm_inf(
            Kokkos::DefaultExecutionSpace(),
            ddcHelper::get<Theta>(get_const_field(mu0J_contra)),
            ddcHelper::get<Theta>(curlB_contra));
    double max_diff_phi = error_norm_inf(
            Kokkos::DefaultExecutionSpace(),
            ddcHelper::get<Phi>(get_const_field(mu0J_contra)),
            ddcHelper::get<Phi>(curlB_contra));

    // Print results
    std::cout << "Comparison mu0J vs curlB:" << std::endl;
    std::cout << "  Max |mu0J^rho - curlB^rho| = " << max_diff_rho << std::endl;
    std::cout << "  Max |mu0J^theta - curlB^theta| = " << max_diff_theta << std::endl;
    std::cout << "  Max |mu0J^phi - curlB^phi| = " << max_diff_phi << std::endl;

    // Check and warn if any component exceeds threshold
    if (max_diff_rho > threshold || max_diff_theta > threshold || max_diff_phi > threshold) {
        std::cerr << "WARNING: Maximum difference between mu0J and curlB exceeds threshold ("
                  << threshold << ")" << std::endl;
    }
}


//------------------------------------------------------------
// MAIN
//------------------------------------------------------------
int main(int argc, char** argv)
{
    MpiScopeGuard mpi_scope(argc, argv);
    ::Kokkos::ScopeGuard kokkos_scope(argc, argv);
    ::ddc::ScopeGuard ddc_scope(argc, argv);
    PC_tree_t conf_gyselax = PC_parse_string(PDI_CFG);

    PDI_init(conf_gyselax);

    std::string read_input_filename = "GyselaX_initconfig.h5";
    std::string write_output_filename = "GyselaX_TokamAxi_magnetconfig.h5";
    int64_t read_input_filename_size = read_input_filename.size();
    int64_t write_output_filename_size = write_output_filename.size();

    std::cout << " Read " << read_input_filename << std::endl;

    PDI_multi_expose(
            "ReadFileNames",
            "initconfig_filename_size",
            &read_input_filename_size,
            PDI_OUT,
            "initconfig_filename",
            read_input_filename.c_str(),
            PDI_OUT,
            "write_output_filename_size",
            &write_output_filename_size,
            PDI_OUT,
            "write_output_filename",
            write_output_filename.c_str(),
            PDI_OUT,
            NULL);

    bool logical_PDI_plotCS = false;

    //----------------------------------------------
    // Read information from the HDF5 file read_input_filename
    //----------------------------------------------
    steady_clock::time_point const start_test = steady_clock::now();

    //---------------------------------------------------------------------
    // Initialisation of the mesh, i.e the IdxRange in all directions
    //---------------------------------------------------------------------
    IdxRangeTor2D const idxrange_glob_tor2d = read_initialise_mesh_tor2d(conf_gyselax);
    IdxRangeTor1 idxrange_glob_tor1(idxrange_glob_tor2d);
    IdxRangeTor2 idxrange_glob_tor2(idxrange_glob_tor2d);

    //----------------------------------------------------------
    // Create splines interpolators in (rho,theta) direction
    //----------------------------------------------------------
    SplineTor2DInterpolator const spline_interpolator_tor2d(idxrange_glob_tor2d);

    //----------------------------------------------
    // Initialisation of the maths operators
    //----------------------------------------------
    CentralFDMPartialDerivativeCreator<IdxRangeTor2D, Rho> const creator_partial_derivative_rho;
    CentralFDMPartialDerivativeCreator<IdxRangeTor2D, Theta> const creator_partial_derivative_theta;
    ConstantPartialDerivativeCreator<IdxRangeTor2D, Phi> const creator_partial_derivative_phi(0.0);
    GradientCreator<IdxRangeTor2D, Rho, Theta, Phi> gradient_cov(
            creator_partial_derivative_rho,
            creator_partial_derivative_theta,
            creator_partial_derivative_phi);

    //----------------------------------------------
    // Read (R,Z) coordinates and initialise
    // the 3D mapping and the metric tensor evaluator
    // for the transformation coordinates (rho, theta, phi) to (x, y, z)
    //-------------------------------------------------------------------
    ToroidalToCartesianMetricTensorEvaluator::StorageMemType
            metric_precomp_alloc("metric_precomp", idxrange_glob_tor2d);

    MappingData mapping_data = initialise_mapping(
            idxrange_glob_tor2d,
            spline_interpolator_tor2d,
            metric_precomp_alloc);
    if (logical_PDI_plotCS) {
        PDIplot_mapping(mapping_data);
    }

    //----------------------------------------------
    // - Read magnetic configuration and initial equilibrium profiles
    // -- B contravariant components
    //----------------------------------------------
    DVectorFieldMemTor2D<Rho, Theta, Phi> B_contra_alloc;
    read_B_contra(B_contra_alloc, idxrange_glob_tor2d, logical_PDI_plotCS);
    DVectorFieldTor2D<Rho, Theta, Phi> B_contra = get_field(B_contra_alloc);

    //-------------------------------------------------------------------
    // Read norm of B
    //-------------------------------------------------------------------
    DFieldMemTor2D_host B_norm_host_alloc("B_norm_host", idxrange_glob_tor2d);
    DFieldTor2D_host B_norm_host = get_field(B_norm_host_alloc);
    ddc::PdiEvent("read_B_norm").with("B_norm", B_norm_host);
    auto B_norm = ddc::
            create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(B_norm_host));

    //-------------------------------------------------------------------
    // Computation of norm of B from B contravariant components
    //-------------------------------------------------------------------
    DFieldMemTor2D B_norm_computed_alloc("B_norm_computed", idxrange_glob_tor2d);
    DFieldTor2D B_norm_computed = get_field(B_norm_computed_alloc);
    norm(Kokkos::DefaultExecutionSpace(),
         B_norm_computed,
         mapping_data.get_metric_tor3d_to_cartesian,
         get_const_field(B_contra));
    if (logical_PDI_plotCS) {
        PDI_PlotCS(B_norm_computed, "B_norm");
    }
    ddc::expose_to_pdi("B_norm_computed", B_norm_computed);

    double max_diff_Bnorm = error_norm_inf(
            Kokkos::DefaultExecutionSpace(),
            get_const_field(B_norm),
            get_const_field(B_norm_computed));

    std::cout << "Comparison B_norm computed with B_norm: Linf_norm = " << max_diff_Bnorm
              << std::endl;

    //-------------------------------------------------------------------
    // Computation of divergence of B
    //-------------------------------------------------------------------
    DivergenceContravariantTokamAxi divergence_contra(
            creator_partial_derivative_rho,
            creator_partial_derivative_theta,
            get_const_field(mapping_data.jacobian));

    DFieldMemTor2D divB_alloc("divB", idxrange_glob_tor2d);
    DFieldTor2D divB = get_field(divB_alloc);
    divergence_contra(divB, get_const_field(B_contra));
    if (logical_PDI_plotCS) {
        PDI_PlotCS(divB, "divB");
        PDI_SaveCS(divB, "divB");
    }
    check_divB(get_const_field(divB));

    //-------------------------------------------------------------------
    // Computation of contravariant components of curlB (curl of B)
    //-------------------------------------------------------------------
    BatchedCurl op_curl_contra(
            creator_partial_derivative_rho,
            creator_partial_derivative_theta,
            creator_partial_derivative_phi,
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian);
    DVectorFieldMemTor2D<Rho, Theta, Phi> curlB_contra_alloc("curlB_contra", idxrange_glob_tor2d);
    DVectorFieldTor2D<Rho, Theta, Phi> curlB_contra = get_field(curlB_contra_alloc);
    op_curl_contra(curlB_contra, get_const_field(B_contra));
    if (logical_PDI_plotCS) {
        PDI_PlotCS(ddcHelper::get<Rho>(curlB_contra), "curlB_contra_rho");
        PDI_PlotCS(ddcHelper::get<Theta>(curlB_contra), "curlB_contra_theta");
        PDI_PlotCS(ddcHelper::get<Phi>(curlB_contra), "curlB_contra_phi");
        PDI_SaveCS(ddcHelper::get<Rho>(curlB_contra), "curlB_contra_rho");
        PDI_SaveCS(ddcHelper::get<Theta>(curlB_contra), "curlB_contra_theta");
        PDI_SaveCS(ddcHelper::get<Phi>(curlB_contra), "curlB_contra_phi");
    }
    compare_mu0J_curlB(get_const_field(curlB_contra), 1.e-6, logical_PDI_plotCS);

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
    ddc::PdiEvent("write_mesh");
    ddc::PdiEvent("write_magnetic_config");
    ddc::PdiEvent("write_computed_values").with("B_norm_computed", B_norm_computed);

    std::cout << " Write " << write_output_filename << std::endl;

    steady_clock::time_point const end_test = steady_clock::now();
    double const time_test = std::chrono::duration<double>(end_test - start_test).count();
    std::cout << " - Elapsed time : " << time_test << "s\n";

    PDI_finalize();
}
