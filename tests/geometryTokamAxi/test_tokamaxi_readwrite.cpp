// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>

#include <ddc/ddc.hpp>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <mpi.h>
#include <paraconf.h>
#include <pdi.h>

#include "ddc_alias_inline_functions.hpp"
#include "input.hpp"
#include "geometry.hpp"
#include "output.hpp"
#include "paraconfpp.hpp"
#include "pdi_helper.hpp"
#include "pdi_out.yml.hpp"
#include "species_init.hpp"

using std::chrono::steady_clock;

TEST(ReadWriteTokamAxi, DistributionFunction)
{
    int argc;
    char** argv;
    PC_tree_t conf_gyselax = PC_parse_string(PDI_CFG);
    
    MPI_Init(&argc, &argv);
    PDI_init(conf_gyselax);

    //VG//std::string readRestartFileName = "/home/vg160296/Codes/Gysela-X_dev_git/processing/initialisation/GyselaX_TokamAxi_culham_00000.nc";
    std::string readRestartFileName = "/home/vg160296/Codes/gyselalibxx_gitlab/wk/GyselaX_twospecies16x32x128x64_00000.h5";
    std::string writeRestartFileName = "/home/vg160296/Codes/Gysela-X_dev_git/processing/initialisation/GyselaX_TokamAxi_culham_00001.h5";
    int64_t read_restart_filename_size = readRestartFileName.size();
    int64_t write_restart_filename_size = writeRestartFileName.size();

    std::cout << " Read " << readRestartFileName << std::endl;

    PDI_multi_expose(
            "restartFile",
            "read_restart_filename_size",
            &read_restart_filename_size,
            PDI_OUT,
            "read_restart_filename",
            readRestartFileName.c_str(),
            PDI_OUT,
            "write_restart_filename_size",
            &write_restart_filename_size,
            PDI_OUT,
            "write_restart_filename",
            writeRestartFileName.c_str(),
            PDI_OUT,
            NULL);

    //----------------------------------------------
    // Read information from the HDF5 file read_restart_filename
    //----------------------------------------------
    steady_clock::time_point const start_read = steady_clock::now();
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
    //VG//IdxRangeTor2 const idxrange_glob_tor2 = init_spline_dependent_idx_range<
    //VG//        GridTor2,
    //VG//        BSplinesTor2,
    //VG//        SplineInterpPointsTor2>(conf_gyselax, "tor2");
    //VG//IdxRangeVpar const idxrange_glob_vpar = init_spline_dependent_idx_range<
    //VG//        GridVpar,
    //VG//        BSplinesVpar,
    //VG//        SplineInterpPointsVpar>(conf_gyselax, "vpar");
    //VG//IdxRangeMu const idxrange_glob_mu = init_spline_dependent_idx_range<
    //VG//        GridMu,
    //VG//        BSplinesMu,
    //VG//        SplineInterpPointsMu>(conf_gyselax, "mu");


   PDI_finalize();     
   MPI_Finalize();
}
