// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>
#include <sstream>

#include <ddc/ddc.hpp>
#include <ddc/pdi.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "RZ_metric_tensor_evaluator.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "discrete_to_cartesian.hpp"
#include "geometry_tokamaxi.hpp"
#include "input.hpp"
#include "mpitransposealltoall.hpp"
#include "output.hpp"
#include "paraconfpp.hpp"

using std::cerr;
using std::cout;
using std::endl;
using std::chrono::steady_clock;

int main(int argc, char** argv)
{
    PC_tree_t conf_gyselax = PC_parse_path(argv[1]);
    PC_tree_t conf_pdi = PC_parse_path(argv[2]);
    PC_errhandler(PC_NULL_HANDLER);

    Kokkos::ScopeGuard kokkos_scope(argc, argv);
    ddc::ScopeGuard ddc_scope(argc, argv);
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    PDI_init(conf_pdi);

    //----------------------------------------------
    // Extract information from the YAML file
    //----------------------------------------------
    //  - Input file names info
    std::string initconfig_filename(PCpp_string(conf_gyselax, ".Input.initconfig_filename"));
    std::string diags_filename(PCpp_string(conf_gyselax, ".Input.diags_filename"));
    std::string fdistribu_filename(PCpp_string(conf_gyselax, ".Input.fdistribu_filename"));
    std::string xpoint_filename(PCpp_string(conf_gyselax, ".Input.xpoint_filename"));
    int const max_restart = static_cast<int>(PCpp_int(conf_gyselax, ".Input.max_restart"));
    if (rank == 0) {
        cout << "Input configuration file name: " << initconfig_filename << endl;
        cout << "Input diagnostics file name: " << diags_filename << endl;
        cout << "Input fdistribu file name: " << fdistribu_filename << endl;
        cout << "Input xpoint file name: " << xpoint_filename << endl;
    }
    int64_t initconfig_filename_size = initconfig_filename.size();
    int64_t diags_filename_size = diags_filename.size();
    int64_t fdistribu_filename_size = fdistribu_filename.size();
    int64_t xpoint_filename_size = xpoint_filename.size();
    PDI_multi_expose(
            "ReadFileNames",
            "initconfig_filename_size",
            &initconfig_filename_size,
            PDI_OUT,
            "initconfig_filename",
            initconfig_filename.c_str(),
            PDI_OUT,
            "diags_filename_size",
            &diags_filename_size,
            PDI_OUT,
            "diags_filename",
            diags_filename.c_str(),
            PDI_OUT,
            "fdistribu_filename_size",
            &fdistribu_filename_size,
            PDI_OUT,
            "fdistribu_filename",
            fdistribu_filename.c_str(),
            PDI_OUT,
            "xpoint_filename_size",
            &xpoint_filename_size,
            PDI_OUT,
            "xpoint_filename",
            xpoint_filename.c_str(),
            PDI_OUT,
            NULL);

    //VG////----------------------------------------------
    //VG//// Read information from the HDF5 file read_input_filename
    //VG////----------------------------------------------
    //VG//steady_clock::time_point const start_magnetconf = steady_clock::now();

    //VG//// - Read species info
    //VG//IdxRangeSp idxrange_glob_kinsp = init_kinetic_species();

    //VG////----------------------------------------------
    //VG//// Initialisation of the IdxRange
    //VG////----------------------------------------------
    //VG//// -- Read breakpoints and grid via PDI and deduce the IdxRange of each directions
    //VG//IdxRangeTor1 const idxrange_glob_tor1 = init_spline_dependent_idx_range<
    //VG//        GridTor1,
    //VG//        BSplinesTor1,
    //VG//        SplineInterpPointsR>(conf_gyselax, "tor1");
    //VG//IdxRangeTor2 const idxrange_glob_tor2 = init_spline_dependent_idx_range<
    //VG//        GridTor2,
    //VG//        BSplinesTor2,
    //VG//        SplineInterpPointsTor2>(conf_gyselax, "tor2");

    //VG//// -- Deduction of the useful global IdxRange
    //VG//IdxRangeTor2D const idxrange_glob_tor2d(idxrange_glob_tor1, idxrange_glob_tor2);

    int n_patches = 0;
    ddc::PdiEvent("read_number_of_patches").with("patch_count", n_patches);

    int max_global_psi = 0;
    int max_global_theta = 0;
    size_t p_size_psi = 0;
    size_t p_size_theta = 0;

    for (int p_id = 1; p_id <= n_patches; p_id++) {
        // Fetch sizes
        ddc::PdiEvent("read_patch_size")
            .with("patch_index", p_id)
            .with("current_patch_size_psi", p_size_psi)
            .with("current_patch_size_theta", p_size_theta);

        // Define temporary domains
        IdxRangeTor1 tmp_range_psi{IdxTor1(0), IdxStep<GridTor1>(p_size_psi)};
        IdxRangeTor2 tmp_range_theta{IdxTor2(0), IdxStep<GridTor2>(p_size_theta)};

        // Buffers
        ddc::Chunk<int, IdxRangeTor1, ddc::HostAllocator<int>> local_idx_psi(tmp_range_psi);
        ddc::Chunk<int, IdxRangeTor2, ddc::HostAllocator<int>> local_idx_theta(tmp_range_theta);

        ddc::PdiEvent("read_patch_indices")
            .with("patch_index", p_id)
            .with("current_patch_size_psi", p_size_psi)
            .with("current_patch_size_theta", p_size_theta)
            .with("idx_psi_buffer", local_idx_psi)
            .with("idx_theta_buffer", local_idx_theta);

        int first_idx_psi = local_idx_psi(tmp_range_psi.front());
        int first_idx_theta = local_idx_theta(tmp_range_theta.front());

        size_t offset_psi   = (first_idx_psi > 0) ? (first_idx_psi - 1) : 0;
        size_t offset_theta = (first_idx_theta > 0) ? (first_idx_theta - 1) : 0;

        max_global_psi   = std::max<int>(max_global_psi, offset_psi + p_size_psi);
        max_global_theta = std::max<int>(max_global_theta, offset_theta + p_size_theta);
    }

    if (rank == 0) {
        std::cout << "Dynamic Mesh Discovery: Global Psi=" << max_global_psi 
                  << ", Global Theta=" << max_global_theta << std::endl;
    }

    IdxRangeTor1 const idxrange_glob_tor1{IdxTor1(0), IdxStep<GridTor1>(max_global_psi)};
    IdxRangeTor2 const idxrange_glob_tor2{IdxTor2(0), IdxStep<GridTor2>(max_global_theta)};
    IdxRangeTor2D const idxrange_glob_tor2d{idxrange_glob_tor1, idxrange_glob_tor2};

    //VG////----------------------------------------------
    //VG//// Initialisation of the splines operators
    //VG////----------------------------------------------
    //VG//// Create splines operators in (rho,theta) direction for metric tensor construction
    //VG//// --> Create extrapolation rules
    //VG//AcrossTheOriginExtrapolationRule<BSplinesTor1, BSplinesTor2> extrapolation_tor1_min(
    //VG//        ddc::coordinate(idxrange_glob_tor1.front()));
    //VG//ddc::ConstantExtrapolationRule<Tor1, Tor2> extrapolation_tor1_max(
    //VG//        ddc::coordinate(idxrange_glob_tor1.back()));
    //VG//ddc::PeriodicExtrapolationRule<Tor2> extrapolation_tor2;
    //VG//// --> Create builder and evaluator
    //VG//SplineTor2DBuilder const spline_builder_tor2d(idxrange_glob_tor2d);
    //VG//SplineTor2DEvaluator spline_evaluator_tor2d(
    //VG//        extrapolation_tor1_min,
    //VG//        extrapolation_tor1_max,
    //VG//        extrapolation_tor2,
    //VG//        extrapolation_tor2);
    //VG//SplineTor2DEvaluator_host spline_evaluator_tor2d_host(
    //VG//        extrapolation_tor1_min,
    //VG//        extrapolation_tor1_max,
    //VG//        extrapolation_tor2,
    //VG//        extrapolation_tor2);

    //VG////----------------------------------------------
    //VG//// Mesh saving (grid and breakpoints in all directions)
    //VG////----------------------------------------------
    //VG//expose_mesh_to_pdi(
    //VG//        "breakpoints_tor1",
    //VG//        ddc::discrete_space<BSplinesTor1>().break_point_domain());
    //VG//expose_mesh_to_pdi("grid_tor1", idxrange_glob_tor1);
    //VG//expose_mesh_to_pdi(
    //VG//        "breakpoints_tor2",
    //VG//        ddc::discrete_space<BSplinesTor2>().break_point_domain());
    //VG//expose_mesh_to_pdi("grid_tor2", idxrange_glob_tor2);

    //VG////----------------------------------------------
    //VG//// - Read magnetic configuration
    //VG//// -- Read R_coord and Z_coord
    //VG//// -- Read B contravariant component
    //VG////----------------------------------------------
    //VG//DFieldMemTor2D_host R_coord_alloc_host(idxrange_glob_tor2d);
    //VG//DFieldMemTor2D_host Z_coord_alloc_host(idxrange_glob_tor2d);
    //VG//DFieldMemTor2D_host B_norm_alloc_host(idxrange_glob_tor2d);
    //VG//DFieldMemTor1_host safety_factor_tor1_alloc_host(idxrange_glob_tor1);
    //VG//DVectorFieldMemTor2D_host<Rho, Theta, Phi> B_contra_alloc_host(idxrange_glob_tor2d);
    //VG//ddc::PdiEvent("read_magnetic_config")
    //VG//        .with("R_coord", R_coord_alloc_host)
    //VG//        .with("Z_coord", Z_coord_alloc_host)
    //VG//        .with("B_tor1_contra", ddcHelper::get<Rho>(B_contra_alloc_host))
    //VG//        .with("B_tor2_contra", ddcHelper::get<Theta>(B_contra_alloc_host))
    //VG//        .with("B_tor3_contra", ddcHelper::get<Phi>(B_contra_alloc_host))
    //VG//        .with("B_norm", B_norm_alloc_host) //[TODO]: Must be deleted
    //VG//        .with("safety_factor_tor1", safety_factor_tor1_alloc_host);
    //VG//auto R_coord_alloc = ddc::create_mirror_view_and_copy(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        get_field(R_coord_alloc_host));
    //VG//auto Z_coord_alloc = ddc::create_mirror_view_and_copy(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        get_field(Z_coord_alloc_host));
    //VG//auto B_contra_alloc = ddcHelper::create_mirror_view_and_copy(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        get_field(B_contra_alloc_host));
    //VG//DVectorFieldTor2D<Rho, Theta, Phi> B_contra(get_field(B_contra_alloc));

    // Allocate the global host fields
    DFieldMemTor2D_host R_coord_alloc_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host Z_coord_alloc_host(idxrange_glob_tor2d);

    if (rank == 0) std::cout << "Found " << n_patches << " patches." << std::endl;

    for (int patch_id = 1; patch_id <= n_patches; patch_id++) {
        size_t p_size_psi = 0;
        size_t p_size_theta = 0;

        ddc::PdiEvent("read_patch_size")
            .with("patch_index", patch_id)
            .with("current_patch_size_psi", p_size_psi)
            .with("current_patch_size_theta", p_size_theta);

        // Define local ranges
        IdxRangeTor1 domain_psi{IdxTor1(0), IdxStep<GridTor1>(p_size_psi)};
        IdxRangeTor2 domain_theta{IdxTor2(0), IdxStep<GridTor2>(p_size_theta)};
        IdxRangeTor2D local_domain{domain_psi, domain_theta};

        // Buffers for coordinates
        DFieldMemTor2D_host local_R_buffer(local_domain);
        DFieldMemTor2D_host local_Z_buffer(local_domain);

        // Buffers for global indices
        ddc::Chunk<int, IdxRangeTor1, ddc::HostAllocator<int>> local_idx_psi(domain_psi);
        ddc::Chunk<int, IdxRangeTor2, ddc::HostAllocator<int>> local_idx_theta(domain_theta);

        ddc::PdiEvent("read_patch")
            .with("patch_index", patch_id)
            .with("current_patch_size_psi", p_size_psi)
            .with("current_patch_size_theta", p_size_theta)
            .with("R_coord_buffer", local_R_buffer)
            .with("Z_coord_buffer", local_Z_buffer)
            .with("idx_psi_buffer", local_idx_psi)
            .with("idx_theta_buffer", local_idx_theta);

        ddc::PdiEvent("write_patch")
            .with("patch_index", patch_id)
            .with("current_patch_size_psi", p_size_psi)
            .with("current_patch_size_theta", p_size_theta)
            .with("R_coord_buffer", local_R_buffer)
            .with("Z_coord_buffer", local_Z_buffer);

        // Calculate global offsets
        int first_idx_psi = local_idx_psi(local_idx_psi.domain().front());
        int first_idx_theta = local_idx_theta(local_idx_theta.domain().front());

        size_t offset_psi   = (first_idx_psi > 0) ? (first_idx_psi - 1) : 0;
        size_t offset_theta = (first_idx_theta > 0) ? (first_idx_theta - 1) : 0;

        // Define where this patch goes in the global canvas
        IdxRangeTor1 global_psi_slice{IdxTor1(offset_psi), IdxStep<GridTor1>(p_size_psi)};
        IdxRangeTor2 global_theta_slice{IdxTor2(offset_theta), IdxStep<GridTor2>(p_size_theta)};
        IdxRangeTor2D global_patch_slice{global_psi_slice, global_theta_slice};

        // Copy into the global array
        ddc::parallel_deepcopy(R_coord_alloc_host[global_patch_slice], local_R_buffer);
        ddc::parallel_deepcopy(Z_coord_alloc_host[global_patch_slice], local_Z_buffer);
    }

    auto R_coord_alloc = ddc::create_mirror_view_and_copy(
        Kokkos::DefaultExecutionSpace(), get_field(R_coord_alloc_host));
    auto Z_coord_alloc = ddc::create_mirror_view_and_copy(
        Kokkos::DefaultExecutionSpace(), get_field(Z_coord_alloc_host));

    //VG////-------------------------------------------------------------------
    //VG//// Definition of the 3D mapping and the metric tensor evaluator
    //VG//// for the transformation coordinates (rho, theta, phi) to (x, y, z)
    //VG////-------------------------------------------------------------------
    //VG//SplineTor2DMem spline_R_alloc(get_spline_idx_range(spline_builder_tor2d));
    //VG//SplineTor2DMem spline_Z_alloc(get_spline_idx_range(spline_builder_tor2d));
    //VG//SplineTor2D spline_R = get_field(spline_R_alloc);
    //VG//SplineTor2D spline_Z = get_field(spline_Z_alloc);
    //VG//spline_builder_tor2d(spline_R, get_const_field(R_coord_alloc));
    //VG//spline_builder_tor2d(spline_Z, get_const_field(Z_coord_alloc));
    //VG//IdxRangeTor1 idx_range_tor1_centre(idxrange_glob_tor1.front(), IdxStepTor1(1));
    //VG//IdxRangeTor2D idx_range_glob_singular_point(idx_range_tor1_centre, idxrange_glob_tor2);
    //VG//const Curvilinear2DToRZ mapping_2d(
    //VG//        get_const_field(spline_R_alloc),
    //VG//        get_const_field(spline_Z_alloc),
    //VG//        spline_evaluator_tor2d,
    //VG//        idx_range_glob_singular_point);

    //VG//ddc::init_discrete_space<PolarBSplinesTor1Tor2>(mapping_2d);

    //VG//using ToroidalToCartesianMapping = ToroidalToCartesian<Curvilinear2DToRZ, Phi, X, Y>;
    //VG//ToroidalToCartesianMapping mapping(mapping_2d);
    //VG//using ToroidalToCartesianMetricTensorEvaluator
    //VG//        = MetricTensorEvaluator<ToroidalToCartesianMapping, Coord<Rho, Theta>>;
    //VG//ToroidalToCartesianMetricTensorEvaluator get_metric(mapping);

    //VG////-------------------------------------------------------------------
    //VG//// Computation of norm of B
    //VG////-------------------------------------------------------------------
    //VG//DFieldMemTor2D B_norm_alloc(idxrange_glob_tor2d);
    //VG//DFieldTor2D B_norm = get_field(B_norm_alloc);
    //VG//norm(Kokkos::DefaultExecutionSpace(), B_norm, get_metric, get_const_field(B_contra));

    //VG////-------------------------------------------------------------
    //VG//// Computation of Bstar contravariant components
    //VG////-------------------------------------------------------------
    //VG//IdxRangeSpTor2DVpar idxrange_glob_Bstar(idxrange_glob_sptor2Dv2D);
    //VG//DVectorFieldMemSpTor2DVpar<Rho, Theta, Phi> Bstar_contra_alloc(idxrange_glob_Bstar);
    //VG//DVectorFieldSpTor2DVpar<Rho, Theta, Phi> Bstar_contra(get_field(Bstar_contra_alloc));
    //VG////[TODO] Replace by the computation of Bstar contravariant components in a more general case
    //VG//ddc::parallel_for_each(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        idxrange_glob_Bstar,
    //VG//        KOKKOS_LAMBDA(IdxSpTor2DVpar const idx_Bstar) {
    //VG//            IdxTor2D idx_B(idx_Bstar);
    //VG//            ddcHelper::get<Rho>(Bstar_contra)(idx_Bstar) = ddcHelper::get<Rho>(B_contra)(idx_B);
    //VG//            ddcHelper::get<Theta>(Bstar_contra)(idx_Bstar)
    //VG//                    = ddcHelper::get<Theta>(B_contra)(idx_B);
    //VG//            ddcHelper::get<Phi>(Bstar_contra)(idx_Bstar) = ddcHelper::get<Phi>(B_contra)(idx_B);
    //VG//        });

    //VG//steady_clock::time_point const end_magnetconf = steady_clock::now();
    //VG//double const time_init_magnetconf
    //VG//        = std::chrono::duration<double>(end_magnetconf - start_magnetconf).count();


    //VG////----------------------------------------------
    //VG//// - Read the distribution function (sp, tor1, tor2, vpar, mu)
    //VG//// [TODO] Add the checking of the size of all dimensions in pdi_out.yml.hpp)
    //VG////----------------------------------------------
    //VG//steady_clock::time_point const start_init_fdistribu = steady_clock::now();

    //VG//int64_t iter_globsimu;
    //VG//double time_globsimu;
    //VG//int32_t nb_restart;
    //VG//int64_t iter_fdistribu;
    //VG//DFieldMemSpTor2DV2D_host fdistribu_sptor2Dv2D_tor2Dsplit_host(idxrange_sptor2Dv2D_tor2Dsplit);
    //VG//PDI_expose_idx_range(idxrange_sptor2Dv2D_tor2Dsplit, "local_fdistribu");
    //VG//std::ostringstream fd_name;
    //VG//ddc::PdiEvent("read_fdistribu")
    //VG//        .with("nb_restart", nb_restart)
    //VG//        .with("iter_glob", iter_globsimu)
    //VG//        .with("time_fdistribu", time_globsimu)
    //VG//        .with("iter_fdistribu", iter_fdistribu)
    //VG//        .with("fdistribu", fdistribu_sptor2Dv2D_tor2Dsplit_host);
    //VG//nb_restart = nb_restart + 1;

    //VG////------------------------------------------------------
    //VG//// Initialisation of the distribution function layouts
    //VG////------------------------------------------------------
    //VG//// fdistribu at time tn on the Tor2DDistributed layout
    //VG//auto fdistribu_tn_sptor2Dv2D_tor2Dsplit_alloc = ddc::create_mirror_view_and_copy(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        get_field(fdistribu_sptor2Dv2D_tor2Dsplit_host));
    //VG//DFieldSpTor2DV2D fdistribu_tn_sptor2Dv2D_tor2Dsplit
    //VG//        = get_field(fdistribu_tn_sptor2Dv2D_tor2Dsplit_alloc);

    //VG////----------------------------------------------
    //VG//// - Read poloidal cross-section of the density
    //VG//// (required for Poisson solver)
    //VG////----------------------------------------------
    //VG//int64_t iter_diags;
    //VG//DFieldMemSpTor2D_host density_sptor2D_host(idxrange_glob_sptor2d);
    //VG//ddc::PdiEvent("read_density")
    //VG//        .with("iter_diags", iter_diags)
    //VG//        .with("density", density_sptor2D_host);

    //VG//auto density_sptor2D_alloc = ddc::create_mirror_view_and_copy(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        get_field(density_sptor2D_host));
    //VG//DFieldSpTor2D density_sptor2D(get_field(density_sptor2D_alloc));

    //VG//steady_clock::time_point const end_init_fdistribu = steady_clock::now();
    //VG//double const time_init_fdistribu
    //VG//        = std::chrono::duration<double>(end_init_fdistribu - start_init_fdistribu).count();

    PC_tree_destroy(&conf_pdi);

    PC_tree_destroy(&conf_gyselax);

    PDI_finalize();

    MPI_Finalize();

    return EXIT_SUCCESS;
}
