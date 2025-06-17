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
#include "pdi_out.yml.hpp"
#include "species_init.hpp"

using std::chrono::steady_clock;

int main(int argc, char** argv)
{
    ::Kokkos::ScopeGuard kokkos_scope(argc, argv);
    ::ddc::ScopeGuard ddc_scope(argc, argv);
    MPI_Init(&argc, &argv);
    PC_tree_t conf_gyselax = PC_parse_string(PDI_CFG);

    PDI_init(conf_gyselax);

    std::string read_input_filename = "GyselaX_TokamAxi_00000.h5";
    std::string write_output_filename = "GyselaX_TokamAxi_00001.h5";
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
    steady_clock::time_point const start_test = steady_clock::now();
    // - Read species info
    IdxRangeSp idxrange_glob_kinsp = init_kinetic_species();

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
    IdxRangeVpar const idxrange_glob_vpar = init_spline_dependent_idx_range<
            GridVpar,
            BSplinesVpar,
            SplineInterpPointsVpar>(conf_gyselax, "vpar");
    IdxRangeMu const idxrange_glob_mu = init_spline_dependent_idx_range<
            GridMu,
            BSplinesMu,
            SplineInterpPointsMu>(conf_gyselax, "mu");

    // -- Deduction of the useful global IdxRange
    IdxRangeTor2D const idxrange_glob_tor2D(idxrange_glob_tor1, idxrange_glob_tor2);

    //----------------------------------------------
    // - Read magnetic configuration
    // -- Read R_coord and Z_coord
    // -- Read B_norm
    //----------------------------------------------
    DFieldMemTor2D_host R_coord_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host Z_coord_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host B_norm_host(idxrange_glob_tor2D);
    DFieldMemTor1_host safety_factor_tor1_host(idxrange_glob_tor1);
    DFieldMemTor1_host dPsidr_tor1_host(idxrange_glob_tor1);
    DFieldMemTor1_host current_tor1_host(idxrange_glob_tor1);
    ddc::PdiEvent("read_magnetic_config")
            .with("R_coord", R_coord_host)
            .with("Z_coord", Z_coord_host)
            .with("B_norm", B_norm_host)
            .with("safety_factor_tor1", safety_factor_tor1_host)
            .with("dPsidr_tor1", dPsidr_tor1_host)
            .with("current_tor1", current_tor1_host);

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
    expose_mesh_to_pdi(
            "breakpoints_vpar",
            ddc::discrete_space<BSplinesVpar>().break_point_domain());
    expose_mesh_to_pdi("grid_vpar", idxrange_glob_vpar);
    expose_mesh_to_pdi("breakpoints_mu", ddc::discrete_space<BSplinesMu>().break_point_domain());
    expose_mesh_to_pdi("grid_mu", idxrange_glob_mu);

    ddc::PdiEvent("write_fixed_quantities");

    std::cout << " Write " << write_output_filename << std::endl;

    steady_clock::time_point const end_test = steady_clock::now();
    double const time_test = std::chrono::duration<double>(end_test - start_test).count();
    std::cout << " - Elapsed time : " << time_test << "s\n";

    PDI_finalize();
    MPI_Finalize();
}
