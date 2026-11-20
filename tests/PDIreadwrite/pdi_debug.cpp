// SPDX-License-Identifier: MIT
#include <mpi.h>

#include <cmath>
#include <iostream>
#include <sstream>

#include <ddc/ddc.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "ddc_alias_inline_functions.hpp"
#include "geometry_tokamaxi.hpp"
#include "input.hpp"
#include "io_helpers.hpp"
#include "maxwellianequilibrium.hpp"
#include "mpi_layout_tokamaxi.hpp"
#include "mpi_scope_guard.hpp"
#include "mpitransposealltoall.hpp"
#include "paraconfpp.hpp"
#include "pdi_helper.hpp"
#include "species_init.hpp"
#include "spline_definitions_tokamaxi.hpp"

int main(int argc, char** argv)
{
    PC_tree_t conf_gyselax = PC_parse_path(argv[1]);
    PC_tree_t conf_pdi = PC_parse_path(argv[2]);
    PC_errhandler(PC_NULL_HANDLER);

    MpiScopeGuard mpi_scope(argc, argv);
    Kokkos::ScopeGuard kokkos_scope(argc, argv);
    ddc::ScopeGuard ddc_scope(argc, argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    PDI_init(conf_pdi);

    //----------------------------------------------
    // Extract information from the YAML file
    //----------------------------------------------
    std::string initconfig_filename(PCpp_string(conf_gyselax, ".Input.initconfig_filename"));
    std::string fdistribu_filename(PCpp_string(conf_gyselax, ".Input.fdistribu_filename"));
    int64_t initconfig_filename_size = initconfig_filename.size();
    int64_t fdistribu_filename_size = fdistribu_filename.size();
    PDI_multi_expose(
            "ReadFileNames",
            "initconfig_filename_size",
            &initconfig_filename_size,
            PDI_OUT,
            "initconfig_filename",
            initconfig_filename.c_str(),
            PDI_INOUT,
            "fdistribu_filename_size",
            &fdistribu_filename_size,
            PDI_OUT,
            "fdistribu_filename",
            fdistribu_filename.c_str(),
            PDI_INOUT,
            NULL);

    //----------------------------------------------
    // Initialisation of the IdxRanges
    //----------------------------------------------
    IdxRangeSp idxrange_glob_kinsp = init_kinetic_species();
    IdxRangeTor1 const idxrange_glob_tor1 = init_bsplines_and_mesh<
            GridTor1,
            BSplinesTor1,
            SplineInterpPointsTor1>(conf_gyselax, "tor1");
    IdxRangeTor2 const idxrange_glob_tor2 = init_bsplines_and_mesh<
            GridTor2,
            BSplinesTor2,
            SplineInterpPointsTor2>(conf_gyselax, "tor2");
    IdxRangeVpar const idxrange_glob_vpar = init_bsplines_and_mesh<
            GridVpar,
            BSplinesVpar,
            SplineInterpPointsVpar>(conf_gyselax, "vpar");
    IdxRangeMu const idxrange_glob_mu = init_mesh_idx_range<GridMu>(conf_gyselax, "mu");

    IdxRangeSpTor2DV2D const idxrange_glob_sptor2Dv2D(
            idxrange_glob_kinsp,
            idxrange_glob_tor1,
            idxrange_glob_tor2,
            idxrange_glob_vpar,
            idxrange_glob_mu);
    IdxRangeTor2D const idxrange_glob_tor2d(idxrange_glob_tor1, idxrange_glob_tor2);
    IdxRangeSpTor2D const
            idxrange_glob_sptor2d(idxrange_glob_kinsp, idxrange_glob_tor1, idxrange_glob_tor2);
    IdxRangeV2D const idxrange_glob_v2d(idxrange_glob_vpar, idxrange_glob_mu);

    MPITransposeAllToAll<Tor2DSplit, V2DSplit> transpose(idxrange_glob_sptor2Dv2D, MPI_COMM_WORLD);
    IdxRangeSpTor2DV2D idxrange_sptor2Dv2D_tor2Dsplit(transpose.get_local_idx_range<Tor2DSplit>());
    DFieldMemSpTor2DV2D_host fdistribu_sptor2Dv2D_tor2Dsplit_host(
            "fdistribu_sptor2Dv2D_tor2Dsplit",
            idxrange_sptor2Dv2D_tor2Dsplit);
    auto fdistribu_tn_sptor2Dv2D_tor2Dsplit_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(fdistribu_sptor2Dv2D_tor2Dsplit_host));
    DFieldSpTor2DV2D fdistribu_tn_sptor2Dv2D_tor2Dsplit
            = get_field(fdistribu_tn_sptor2Dv2D_tor2Dsplit_alloc);

    // -------------------------------------------------------------------
    // Initialisation of the Maxwellian Equilibrium
    // -------------------------------------------------------------------
    IdxRangeSpTor2D local_idxrange_sptor2d(idxrange_sptor2Dv2D_tor2Dsplit);
    IdxRangeTor2D local_idxrange_tor2d(idxrange_sptor2Dv2D_tor2Dsplit);

    DFieldMemSpTor2D_host density_eq_host("density_eq", local_idxrange_sptor2d);
    DFieldMemSpTor2D_host temperature_eq_host("temp_eq", local_idxrange_sptor2d);
    DFieldMemSpTor2D_host velocity_eq_host("vel_eq", local_idxrange_sptor2d);
    DFieldMemTor2D_host bfield_eq_host("bfield_eq", local_idxrange_tor2d);

    ddc::parallel_fill(density_eq_host, 1.0); // n = 1.0
    ddc::parallel_fill(temperature_eq_host, 1.0); // T = 1.0
    ddc::parallel_fill(velocity_eq_host, 0.0); // Upar = 0.0
    ddc::parallel_fill(bfield_eq_host, 1.0); // B = 1.0

    MaxwellianEquilibrium maxwellian_eq(
            get_field(density_eq_host),
            get_field(temperature_eq_host),
            get_field(velocity_eq_host),
            get_field(bfield_eq_host));

    IdxRangeSpV2DTor2D idxrange_eq(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldMemSpV2DTor2D_host f_eq_host_alloc("f_eq_host", idxrange_eq);
    auto f_eq_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(f_eq_host_alloc));
    DFieldSpV2DTor2D f_eq = get_field(f_eq_alloc);

    maxwellian_eq(f_eq);
    ddc::parallel_for_each(
            "transpose_maxwellian_copy",
            Kokkos::DefaultExecutionSpace(),
            get_idx_range(fdistribu_tn_sptor2Dv2D_tor2Dsplit),
            KOKKOS_LAMBDA(IdxSpTor2DV2D const idx) {
                IdxSpV2DTor2D const idx_src(idx);
                fdistribu_tn_sptor2Dv2D_tor2Dsplit(idx) = f_eq(idx_src);
            });

    DFieldMemTor2D_host R_coord_host("R_coord", local_idxrange_tor2d);
    DFieldMemTor2D_host Z_coord_host("Z_coord", local_idxrange_tor2d);
    ddc::PdiEvent("read_RZ").with("R_coord", R_coord_host).with("Z_coord", Z_coord_host);

    // %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    // PDI DEBUG EXAMPLE
    // %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    // -------------------------------------------------------------------
    // Mirror and copy the distributed device array
    // -------------------------------------------------------------------
    auto fdistribu_debug_host_alloc = ddc::create_mirror_view(fdistribu_tn_sptor2Dv2D_tor2Dsplit);
    DFieldSpTor2DV2D_host fdistribu_debug_host(fdistribu_debug_host_alloc);
    ddc::parallel_deepcopy(fdistribu_debug_host, fdistribu_tn_sptor2Dv2D_tor2Dsplit);

    // -------------------------------------------------------------------
    // Get the idxrange (i.e domain in DDC language)
    // -------------------------------------------------------------------
    IdxRangeSpTor2DV2D idxrange_fdistribu = get_idx_range(fdistribu_debug_host);

    // -------------------------------------------------------------------
    // Extract specific indices to slice at
    // -------------------------------------------------------------------
    IdxSp idx_sp = IdxRangeSp(idxrange_fdistribu).front();
    IdxVpar idx_vpar = IdxRangeVpar(idxrange_fdistribu).front() + 6; // 7th element
    IdxRangeMu idxrange_mu(idxrange_fdistribu);
    IdxMu idx_mu = idxrange_mu.front() + (idxrange_mu.size() / 2); // Middle element

    // -------------------------------------------------------------------
    // Create the 2D Poloidal slice
    // -------------------------------------------------------------------
    auto fdistribu_2D_slice = fdistribu_debug_host[idx_sp][idx_vpar][idx_mu];

    // -------------------------------------------------------------------
    // Print the information associated to a field
    // -------------------------------------------------------------------
    ddc::print_type_info(
            std::cout << "fdistribu_debug_host type = " << std::scientific,
            get_const_field(fdistribu_debug_host));
    ddc::print_type_info(
            std::cout << "fdistribu_2D_slice = " << std::scientific,
            get_const_field(fdistribu_2D_slice));

    // -------------------------------------------------------------------
    // Print a single specific number (.uid() strips the parentheses)
    // -------------------------------------------------------------------
    IdxTor1 idx_tor1 = IdxRangeTor1(idxrange_fdistribu).front() + 10; // 11th element
    IdxTor2 idx_tor2 = IdxRangeTor2(idxrange_fdistribu).front() + 5; // 6th element

    std::cout << "fdistribu_2D_slice(" << idx_tor1.uid() << ", " << idx_tor2.uid()
              << ") = " << fdistribu_2D_slice(idx_tor1, idx_tor2) << std::endl;

    IdxSpTor2DV2D idx_fdistribu(idx_sp, idx_tor1, idx_tor2, idx_vpar, idx_mu);
    std::cout << "fdistribu" << idx_fdistribu << " = " << fdistribu_debug_host(idx_fdistribu)
              << std::endl;

    // -------------------------------------------------------------------
    // Print a specific range of numbers
    // -------------------------------------------------------------------
    std::cout << "Values for the first 5 elements along Tor1 at a fixed Tor2:" << std::endl;
    IdxRangeTor1 idxrange_loc_tor1(IdxRangeTor1(idxrange_fdistribu).front(), IdxStep<GridTor1>(5));
    for (auto irho : idxrange_loc_tor1) {
        std::cout << "fdistribu_2D_slice(" << irho.uid() << ", " << idx_tor2.uid()
                  << ") = " << fdistribu_2D_slice(irho, idx_tor2) << std::endl;
    }

    // -------------------------------------------------------------------
    // Plot the CrossSection
    // -------------------------------------------------------------------
    // Allocate a contiguous 2D field on the device
    // -------------------------------------------------------------------
    auto fdistribu_2D_slice_device = fdistribu_tn_sptor2Dv2D_tor2Dsplit[idx_sp][idx_vpar][idx_mu];
    std::cout << "fdistribu_2D_slice_device type = " << std::scientific;
    ddc::print_type_info(std::cout, get_const_field(fdistribu_2D_slice_device));

    DFieldMemTor2D
            fdistribu_2D_contiguous_alloc("fdist_contig", get_idx_range(fdistribu_2D_slice_device));
    DFieldTor2D fdistribu_2D_contiguous(fdistribu_2D_contiguous_alloc);

    // -------------------------------------------------------------------
    // Copy the strided data into the buffer
    // -------------------------------------------------------------------
    ddc::parallel_deepcopy(fdistribu_2D_contiguous, get_const_field(fdistribu_2D_slice_device));

    // -------------------------------------------------------------------
    // Pass the view to PDI
    // -------------------------------------------------------------------
    PDI_PlotCS(fdistribu_2D_contiguous, "fdistribu");

    PDI_finalize();
    return 0;
}
