// SPDX-License-Identifier: MIT
#include <mpi.h>

#include <iostream>

#include <ddc/ddc.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "ddc_alias_inline_functions.hpp"
#include "geometry_tokamaxi.hpp"
#include "input.hpp"
#include "io_helpers.hpp"
#include "mpi_scope_guard.hpp"
#include "output.hpp"
#include "paraconfpp.hpp"
#include "pdi_helper.hpp"
#include "spline_definitions_tokamaxi.hpp"

int main(int argc, char** argv)
{
    MpiScopeGuard mpi_scope(argc, argv);
    ::Kokkos::ScopeGuard kokkos_scope(argc, argv);
    ::ddc::ScopeGuard ddc_scope(argc, argv);
    PC_tree_t conf_RZ = PC_parse_path(argv[1]);

    PDI_init(conf_RZ);

    std::string readFileName = "coordinatesRZ_00000.nc";
    std::string writeFileName = "coordinatesRZ_00001.nc";
    int64_t read_filename_size = readFileName.size();
    int64_t write_filename_size = writeFileName.size();

    std::cout << " Read " << readFileName << std::endl;

    PDI_multi_expose(
            "restartFile",
            "read_filename_size",
            &read_filename_size,
            PDI_OUT,
            "read_filename",
            readFileName.c_str(),
            PDI_OUT,
            "write_filename_size",
            &write_filename_size,
            PDI_OUT,
            "write_filename",
            writeFileName.c_str(),
            PDI_OUT,
            NULL);

    //----------------------------------------------
    // Initialisation of the IdxRange
    //----------------------------------------------
    // -- Read grid via PDI and deduce the IdxRange of each directions
    IdxRangeTor1 const idxrange_glob_tor1
            = init_bsplines_and_mesh<GridTor1, BSplinesTor1, SplineInterpPointsTor1>(conf_RZ, "tor1");
    IdxRangeTor2 const idxrange_glob_tor2 = init_bsplines_and_mesh<
            GridTor2,
            BSplinesTor2,
            SplineInterpPointsTor2>(conf_RZ, "tor2");

    // -- Deduction of the useful global IdxRange
    IdxRangeTor2D const idxrange_glob_tor2D(idxrange_glob_tor1, idxrange_glob_tor2);

    //----------------------------------------------
    // - Read magnetic configuration
    // -- Read R_coord and Z_coord
    // -- Read B_norm
    //----------------------------------------------
    DFieldMemTor2D_host R_coord_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host Z_coord_host(idxrange_glob_tor2D);
    ddc::PdiEvent("read_RZ").with("R_coord", R_coord_host).with("Z_coord", Z_coord_host);

    //----------------------------------------------
    // Mesh saving (grid and breakpoints in all directions)
    //----------------------------------------------
    expose_mesh_to_pdi(
            "breakpoints_tor1",
            ddc::discrete_space<BSplinesTor1>().break_point_domain());
    expose_mesh_to_pdi(
            "breakpoints_tor2",
            ddc::discrete_space<BSplinesTor2>().break_point_domain());
    expose_mesh_to_pdi("grid_tor1", idxrange_glob_tor1);
    expose_mesh_to_pdi("grid_tor2", idxrange_glob_tor2);
    expose_mesh_to_pdi("tor1", idxrange_glob_tor1);
    expose_mesh_to_pdi("tor2", idxrange_glob_tor2);
    ddc::PdiEvent("write_mesh");

    std::cout << " Write " << writeFileName << std::endl;

    PDI_finalize();
}
