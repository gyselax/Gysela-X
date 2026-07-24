// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>
#include <sstream>
#include <unordered_map>

#include <ddc/ddc.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "BstarTokamAxi.hpp"
#include "advection_field_tor2d.hpp"
#include "advection_field_vpar.hpp"
#include "central_fdm_partial_derivatives.hpp"
#include "charge_density_calculator.hpp"
#include "collision_configuration.hpp"
#include "collision_operator.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "discrete_poloidal_cs_spline_mapping.hpp"
#include "fke_qnsolver.hpp"
#include "fluid_moments.hpp"
#include "geometry_tokamaxi.hpp"
#include "gradient_tokamaxi.hpp"
#include "io_helpers.hpp"
#include "io_run_info.hpp"
#include "lie_poisson_bracket.hpp"
#include "mapping_tokamaxi.hpp"
#include "mpitransposealltoall.hpp"
#include "neumann_spline_quadrature.hpp"
#include "non_uniform_interpolation_points.hpp"
#include "output.hpp"
#include "paraconfpp.hpp"
#include "polar_foot_finder.hpp"
#include "polar_spline_fem_poisson_like_adapter.hpp"
#include "pred_corr.hpp"
#include "rk2.hpp"
#include "simpson_quadrature.hpp"
#include "species_info.hpp"
#include "species_init.hpp"
#include "static_tensors.hpp"
#include "tensor.hpp"
#include "toroidal_axi_to_cartesian.hpp"
#include "transpose.hpp"
#include "vpartor2dvpar_vlasovsolver.hpp"

using std::cerr;
using std::cout;
using std::endl;
using std::chrono::steady_clock;
using namespace vlasov_vpar2dvpar;
namespace fs = std::filesystem;

using CollisionConfigurationSpTor2DV2D
        = CollisionConfiguration<Species, GridTor1, GridTor2, GridVpar, GridMu>;

void display_help(std::string const& exe)
{
    std::cerr << "usage: " << exe << " <config_file.yaml> <pdi_config.yaml>" << endl;
    std::exit(EXIT_FAILURE);
}

char const* validate_yaml_path(char const* exe, char const* input_yaml_path)
{
    fs::path yml_path = input_yaml_path;
    if (yml_path.extension() != ".yaml" && yml_path.extension() != ".yml") {
        std::cerr << "Expected a .yaml file. Received : " << yml_path << endl;
        display_help(exe);
    }
    return input_yaml_path;
}

// Pretty-print the timers for a given section (init, timestepper, etc)
void print_timers(
        std::string const& section_name,
        std::unordered_map<std::string, double> const& timers)
{
    // Get the total time for the section
    double total = 0.;
    if (timers.find("TOTAL") != timers.end())
        total = timers.at("TOTAL");
    else {
        // Compute it if not available
        for (auto timer : timers) {
            // Only consider first-level timers (not xxx/yyy)
            if (timer.first.find("/") == std::string::npos)
                total += timer.second;
        }
    }

    std::cout << "Time for " << section_name << " = " << total << " s" << std::endl;
    for (auto timer : timers) {
        // Exclude TOTAL for the section
        if (timer.first.compare("TOTAL") == 0)
            continue;
        // Only count first-level timers (not xxx/yyy)
        if (timer.first.find("/") == std::string::npos) {
            cout << " - " << std::setw(25) << std::left << timer.first << " = " << timer.second
                 << " s" << endl;
            // Look for second-level timers (xxx/yyy) for the current timer
            for (auto subtimer : timers) {
                if (subtimer.first.find(timer.first + "/") == 0) {
                    size_t istart = timer.first.length() + 1;
                    cout << "    | " << std::setw(25) << std::left << subtimer.first.substr(istart)
                         << " = " << subtimer.second << " s" << endl;
                }
            }
        }
    }
}



//%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
//   MAIN
//%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
int main(int argc, char** argv)
{
    std::unordered_map<std::string, double> timers_init;
    std::unordered_map<std::string, double> timers_timestepper;
    std::unordered_map<std::string, double> timers_diagnostics;
    steady_clock::time_point const start_init = steady_clock::now();

    if (argc != 3) {
        display_help(argv[0]);
    }
    PC_tree_t conf_gyselax = PC_parse_path(validate_yaml_path(argv[0], argv[1]));
    PC_tree_t conf_pdi = PC_parse_path(validate_yaml_path(argv[0], argv[2]));
    PC_errhandler(PC_NULL_HANDLER);

    Kokkos::ScopeGuard kokkos_scope(argc, argv);
    ddc::ScopeGuard ddc_scope(argc, argv);
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int nmpi;
    MPI_Comm_size(MPI_COMM_WORLD, &nmpi);
    write_run_info(rank, nmpi);

    PDI_init(conf_pdi);


    //----------------------------------------------
    // Extract information from the YAML file
    //----------------------------------------------
    //  - Input file names info
    std::string initconfig_filename(PCpp_string(conf_gyselax, ".Input.initconfig_filename"));
    std::string fdistribu_filename(PCpp_string(conf_gyselax, ".Input.fdistribu_filename"));
    int const max_runs = static_cast<int>(PCpp_int(conf_gyselax, ".Input.max_runs"));
    if (rank == 0) {
        cout << "Input configuration file name: " << initconfig_filename << endl;
        cout << "Input fdistribu file name: " << fdistribu_filename << endl;
    }
    int64_t initconfig_filename_size = initconfig_filename.size();
    int64_t fdistribu_filename_size = fdistribu_filename.size();
    PDI_multi_expose(
            "ReadFileNames",
            "initconfig_filename_size",
            &initconfig_filename_size,
            PDI_OUT,
            "initconfig_filename",
            initconfig_filename.c_str(),
            PDI_OUT,
            "fdistribu_filename_size",
            &fdistribu_filename_size,
            PDI_OUT,
            "fdistribu_filename",
            fdistribu_filename.c_str(),
            PDI_OUT,
            NULL);

    // - Collisions Info
    int const nbstep_collisions
            = static_cast<int>(PCpp_int(conf_gyselax, ".Collisions.nbstep_coll"));

    // - Algorithm Info
    double const deltat = PCpp_double(conf_gyselax, ".Algorithm.deltat");
    int const nbiter = static_cast<int>(PCpp_int(conf_gyselax, ".Algorithm.nbiter"));
    bool const separated_parallel_advection
            = static_cast<bool>(PCpp_bool(conf_gyselax, ".Algorithm.separated_parallel_advection"));
    std::cout << "Separated parallel advection: "
              << (separated_parallel_advection ? "true" : "false") << std::endl;
    // --> Check if the number of runs has been reached and stop the simulation if it is the case
    if (separated_parallel_advection) {
        if (rank == 0) {
            cout << "\n ERROR: separated_parallel_advection not treated correctly" << endl;
            cout << "There is a numerical crash when the distribution function is fixed at rmax "
                    "that is still not understood"
                 << endl;
            std::exit(EXIT_FAILURE);
        }
    }

    // - Output info
    double const dt_diag = PCpp_double(conf_gyselax, ".Output.dt_diag");
    double const dt_fdistribu = PCpp_double(conf_gyselax, ".Output.dt_fdistribu");

    //----------------------------------------------
    // Read information from the HDF5 file read_input_filename
    //----------------------------------------------
    steady_clock::time_point const start_magnetconf = steady_clock::now();

    // - Read species info
    IdxRangeSp idxrange_glob_kinsp = init_kinetic_species();

    //----------------------------------------------
    // Initialisation of the IdxRange
    //----------------------------------------------
    // -- Read breakpoints and grid via PDI and deduce the IdxRange of each directions
    IdxRangeTor1 const idxrange_glob_tor1 = init_bsplines_and_mesh<
            GridTor1,
            BSplinesTor1,
            SplineInterpPointsR>(conf_gyselax, "tor1");
    IdxRangeTor2 const idxrange_glob_tor2 = init_bsplines_and_mesh<
            GridTor2,
            BSplinesTor2,
            SplineInterpPointsTor2>(conf_gyselax, "tor2");
    IdxRangeVpar const idxrange_glob_vpar = init_bsplines_and_mesh<
            GridVpar,
            BSplinesVpar,
            SplineInterpPointsVpar>(conf_gyselax, "vpar");
    IdxRangeMu const idxrange_glob_mu = init_mesh_idx_range<GridMu>(conf_gyselax, "mu");
    if (ddc::coordinate(idxrange_glob_tor1.front()) < 1e-12) {
        std::cout << "The simulation is assumed to have no grid point at r=0." << std::endl;
        std::cout << "Currently r_min = " << ddc::coordinate(idxrange_glob_tor1.front()) << "."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (nbstep_collisions != -1) {
        int Nvpar(idxrange_glob_vpar.size());
        int Nmu(idxrange_glob_mu.size());
        if ((Nvpar < 128 || Nmu < 48) && (rank == 0)) {
            std::cout << "Nvpar = " << Nvpar << " must be greater than 127." << std::endl;
            std::cout << "Nmu = " << Nmu << " must be greater than 48." << std::endl;
            std::exit(EXIT_FAILURE);
        }
    }

    // -- Deduction of the useful global IdxRange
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
    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit(transpose.get_local_idx_range<V2DSplit>());
    IdxRangeV2D idxrange_loc_v2d(idxrange_spv2Dtor2D_v2Dsplit);

    //----------------------------------------------
    // Initialisation of the splines operators
    //----------------------------------------------
    // Create splines operators in (rho,theta) direction for metric tensor construction
    // --> Create extrapolation rules
    AcrossTheOriginExtrapolationRule<BSplinesTor1, BSplinesTor2> extrapolation_tor1_min;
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
    SplineTor2DEvaluator_host spline_evaluator_tor2d_host(
            extrapolation_tor1_min,
            extrapolation_tor1_max,
            extrapolation_tor2,
            extrapolation_tor2);

    // Create splines operators in vpar direction batched over all other directions
    // --> Create builder and evaluator
    SplineVparInterpolator spline_interpolator_vpar(idxrange_glob_vpar);

    //----------------------------------------------
    // Mesh saving (grid and breakpoints in all directions)
    //----------------------------------------------
    expose_mesh_to_pdi(
            "breakpoints_tor1",
            ddc::discrete_space<BSplinesTor1>().break_point_domain());
    expose_mesh_to_pdi("grid_tor1", idxrange_glob_tor1);
    double coord_tor1_min = ddc::coordinate(idxrange_glob_tor1.front());
    if (coord_tor1_min < 1.e-15) {
        std::cout << "First point in grid_tor1 " << coord_tor1_min
                  << " must be greater than 1.e-15." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    expose_mesh_to_pdi(
            "breakpoints_tor2",
            ddc::discrete_space<BSplinesTor2>().break_point_domain());
    expose_mesh_to_pdi("grid_tor2", idxrange_glob_tor2);
    expose_mesh_to_pdi(
            "breakpoints_vpar",
            ddc::discrete_space<BSplinesVpar>().break_point_domain());
    expose_mesh_to_pdi("grid_vpar", idxrange_glob_vpar);
    expose_mesh_to_pdi("grid_mu", idxrange_glob_mu);

    //----------------------------------------------
    // - Read magnetic and initial configuration
    // -- Read R_coord and Z_coord
    // -- Read B contravariant component
    // -- Read safety factor
    // -- Read density (defined externally)
    // -- Read temperature (defined externally)
    //----------------------------------------------
    DFieldMemTor2D_host R_coord_alloc_host("R_coord", idxrange_glob_tor2d);
    DFieldMemTor2D_host Z_coord_alloc_host("Z_coord", idxrange_glob_tor2d);
    DFieldMemTor1_host safety_factor_tor1_alloc_host("safety_factor_tor1", idxrange_glob_tor1);
    DVectorFieldMemTor2D_host<Rho, Theta, Phi> B_contra_alloc_host("B_contra", idxrange_glob_tor2d);
    DFieldMemSpTor2D_host density_initconfig_sptor2D_alloc_host(
            "density_initconfig_sptor2D",
            idxrange_glob_sptor2d);
    DFieldMemSpTor2D_host temperature_initconfig_sptor2D_alloc_host(
            "temperature_initconfig_sptor2D",
            idxrange_glob_sptor2d);
    ddc::PdiEvent("read_initial_config")
            .with("R_coord", R_coord_alloc_host)
            .with("Z_coord", Z_coord_alloc_host)
            .with("B_tor1_contra", ddcHelper::get<Rho>(B_contra_alloc_host))
            .with("B_tor2_contra", ddcHelper::get<Theta>(B_contra_alloc_host))
            .with("B_tor3_contra", ddcHelper::get<Phi>(B_contra_alloc_host))
            .with("safety_factor_tor1", safety_factor_tor1_alloc_host)
            .with("density", density_initconfig_sptor2D_alloc_host)
            .with("temperature", temperature_initconfig_sptor2D_alloc_host);
    auto B_contra_alloc = ddcHelper::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(B_contra_alloc_host));
    DVectorFieldTor2D<Rho, Theta, Phi> B_contra(get_field(B_contra_alloc));

    //-------------------------------------------------------------------
    // Definition of the 3D mapping and the metric tensor evaluator
    // for the transformation coordinates (rho, theta, phi) to (x, y, z)
    //-------------------------------------------------------------------
    MappingData mapping_data = initialise_mapping_and_metric(
            spline_builder_tor2d,
            spline_evaluator_tor2d,
            get_const_field(R_coord_alloc_host),
            get_const_field(Z_coord_alloc_host));
    io_mapping(mapping_data);

    // Maths operators
    CentralFDMPartialDerivativeCreator<IdxRangeTor2D, Rho> const creator_partial_derivative_rho;
    CentralFDMPartialDerivativeCreator<IdxRangeTor2D, Theta> const creator_partial_derivative_theta;
    GradientCovTokamAxi
            gradient_cov(creator_partial_derivative_rho, creator_partial_derivative_theta);

    //-------------------------------------------------------------------
    // Computation of norm of B
    //-------------------------------------------------------------------
    DFieldMemTor2D B_norm_alloc("B_norm", idxrange_glob_tor2d);
    DFieldTor2D B_norm = get_field(B_norm_alloc);
    norm(Kokkos::DefaultExecutionSpace(),
         B_norm,
         mapping_data.get_metric_tor3d_to_cartesian,
         get_const_field(B_contra));

    //-------------------------------------------------------------------
    // Debug : Plot poloidal CS
    //-------------------------------------------------------------------
    PDI_PlotCS(B_norm, "B_norm");

    //-------------------------------------------------------------------
    // Computation of Grad B
    //-------------------------------------------------------------------
    IdxRangeTor2D idxrange_tor2D(idxrange_glob_sptor2Dv2D);
    DVectorFieldMem<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
            gradB_cov_alloc("gradB_cov", idxrange_tor2D);
    DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradB_cov
            = get_field(gradB_cov_alloc);
    gradient_cov(gradB_cov, get_const_field(B_norm));

    //-------------------------------------------------------------
    // Computation of Bstar contravariant components
    //-------------------------------------------------------------
    IdxRangeSpTor2DVpar idxrange_glob_Bstar(idxrange_glob_sptor2Dv2D);
    DVectorFieldMemSpTor2DVpar<Rho, Theta, Phi>
            Bstar_contra_alloc("gradB_cov", idxrange_glob_Bstar);
    DVectorFieldSpTor2DVpar<Rho, Theta, Phi> Bstar_contra(get_field(Bstar_contra_alloc));
    //[TODO] Replace by the computation of Bstar contravariant components in a more general case
    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idxrange_glob_Bstar,
            KOKKOS_LAMBDA(IdxSpTor2DVpar const idx_Bstar) {
                IdxTor2D idx_B(idx_Bstar);
                ddcHelper::get<Rho>(Bstar_contra)(idx_Bstar) = ddcHelper::get<Rho>(B_contra)(idx_B);
                ddcHelper::get<Theta>(Bstar_contra)(idx_Bstar)
                        = ddcHelper::get<Theta>(B_contra)(idx_B);
                ddcHelper::get<Phi>(Bstar_contra)(idx_Bstar) = ddcHelper::get<Phi>(B_contra)(idx_B);
            });

    timers_init["Magnetic configuration"]
            = std::chrono::duration<double>(steady_clock::now() - start_magnetconf).count();


    //----------------------------------------------
    // - Read the distribution function (sp, tor1, tor2, vpar, mu)
    // [TODO] Add the checking of the size of all dimensions in pdi_out.yml.hpp)
    //----------------------------------------------
    steady_clock::time_point const start_init_fdistribu = steady_clock::now();

    int64_t iter_globsimu;
    double time_globsimu;
    int64_t id_run;
    int64_t id_diag;
    int64_t id_fdistribu;
    DFieldMemSpTor2DV2D_host fdistribu_sptor2Dv2D_tor2Dsplit_host(
            "fdistribu_sptor2Dv2D_tor2Dsplit",
            idxrange_sptor2Dv2D_tor2Dsplit);
    PDI_expose_idx_range(idxrange_sptor2Dv2D_tor2Dsplit, "local_fdistribu");
    std::ostringstream fd_name;
    ddc::PdiEvent("read_fdistribu")
            .with("id_run", id_run)
            .with("id_diag", id_diag)
            .with("id_fdistribu", id_fdistribu)
            .with("iter_glob", iter_globsimu)
            .with("time_fdistribu", time_globsimu)
            .with("fdistribu", fdistribu_sptor2Dv2D_tor2Dsplit_host);

    id_run += 1;

    // --> Check if the number of runs has been reached and stop the simulation if it is the case
    if (id_run > max_runs) {
        if (rank == 0) {
            cout << "\n END OF SIMULATION: The maximum number of runs (" << max_runs
                 << ") has been reached." << endl;
            return EXIT_SUCCESS;
        }
    }

    //------------------------------------------------------
    // Initialisation of the distribution function layouts
    //------------------------------------------------------

    // fdistribu at time tn on the Tor2DDistributed layout
    auto fdistribu_tn_sptor2Dv2D_tor2Dsplit_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(fdistribu_sptor2Dv2D_tor2Dsplit_host));
    DFieldSpTor2DV2D fdistribu_tn_sptor2Dv2D_tor2Dsplit
            = get_field(fdistribu_tn_sptor2Dv2D_tor2Dsplit_alloc);

    // fdistribu at time tn+1 on the Tor2DDistributed layout
    DFieldMemSpTor2DV2D fdistribu_buffer_sptor2Dv2D_tor2Dsplit_alloc(
            "fdistribu_buffer_sptor2Dv2D_tor2Dsplit",
            get_idx_range(fdistribu_tn_sptor2Dv2D_tor2Dsplit));
    DFieldSpTor2DV2D fdistribu_buffer_sptor2Dv2D_tor2Dsplit
            = get_field(fdistribu_buffer_sptor2Dv2D_tor2Dsplit_alloc);

    // temporary fdistribu on the V2DDistributed layout
    DFieldMemSpV2DTor2D fdistribu_buffer_spv2Dtor2D_v2Dsplit_alloc(
            "fdistribu_buffer_spv2Dtor2D_v2Dsplit",
            idxrange_spv2Dtor2D_v2Dsplit);
    DFieldSpV2DTor2D fdistribu_buffer_spv2Dtor2D_v2Dsplit
            = get_field(fdistribu_buffer_spv2Dtor2D_v2Dsplit_alloc);

    timers_init["Distribution functions"]
            = std::chrono::duration<double>(steady_clock::now() - start_init_fdistribu).count();

    //----------------------------------------------
    // - Poloidal cross-section of the density and temperature
    // (required for Poisson solver)
    //----------------------------------------------
    auto density_initconfig_sptor2D_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(density_initconfig_sptor2D_alloc_host));
    DFieldSpTor2D density_initconfig_sptor2D(get_field(density_initconfig_sptor2D_alloc));
    auto temperature_initconfig_sptor2D_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(temperature_initconfig_sptor2D_alloc_host));
    DFieldSpTor2D temperature_initconfig_sptor2D(get_field(temperature_initconfig_sptor2D_alloc));

    //-------------------------------------------------------------------
    // Initialisation of the electrostatic potential
    //-------------------------------------------------------------------
    DFieldMemTor2D electrostatic_potential_alloc("electrostatic_potential", idxrange_glob_tor2d);
    DFieldTor2D electrostatic_potential(get_field(electrostatic_potential_alloc));

    //-------------------------------------------------------------------
    // Initialisation of the Vlasov solver (advection operators)
    //-------------------------------------------------------------------
    steady_clock::time_point const start_init_vlasov = steady_clock::now();

    // Initialisation of the advection field operators
    AdvecFieldVpar advection_field_vpar(
            mapping_data.mapping_tor3d_to_cartesian,
            get_const_field(B_contra),
            get_const_field(Bstar_contra),
            get_const_field(gradB_cov));
    AdvecFieldTor2D advection_field_tor2d(
            mapping_data.mapping_tor3d_to_cartesian,
            get_const_field(B_contra),
            get_const_field(Bstar_contra),
            get_const_field(gradB_cov));

    // Create a timestepper to calculate the foot of the characteristics in the advection
    EulerBuilder characteristic_timestepper_euler;
    RK2Builder characteristic_timestepper_rk2;

    // Create a vpar advection operator
    // --> Create a spline interpolator in vpar direction
    AdvectionVpar advection_vpar(spline_interpolator_vpar, characteristic_timestepper_euler);

    // Create a (tor1,tor2) advection operator
    SplineTor2DFootFinder find_feet(
            characteristic_timestepper_rk2,
            mapping_data.mapping_tor2d_to_RZ,
            spline_builder_tor2d,
            spline_evaluator_tor2d);
    IdxStepSpV2DTor2D strip_r_idx_step(0, 0, 0, 0, 0);
    ddc::get<GridTor1>(strip_r_idx_step) = 1;
    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit_without_tor1max(
            idxrange_spv2Dtor2D_v2Dsplit.remove_last(strip_r_idx_step));
    AdvectionTor2D advection_tor2d(
            spline_builder_tor2d,
            spline_evaluator_tor2d,
            find_feet,
            mapping_data.mapping_tor2d_to_RZ,
            idxrange_spv2Dtor2D_v2Dsplit_without_tor1max);

    // Create the operators to initialise the Vlasov solver with separated parallel advection.
    // These must be declared in the main scope so they don't get deleted before being used.
    // Create a theta advection field and advection operators
    SplineTor2Interpolator spline_interpolator_tor2(idxrange_glob_tor2);
    AdvecFieldParallel advection_field_parallel(
            mapping_data.mapping_tor3d_to_cartesian,
            get_const_field(B_contra));
    AdvectionParallel advection_parallel(spline_interpolator_tor2, characteristic_timestepper_rk2);

    //--> Initialisation of the Vlasov solver
    VparTor2DVparVlasovSolver vlasov_solver(
            advection_field_vpar,
            advection_vpar,
            transpose,
            advection_field_tor2d,
            advection_tor2d,
            advection_field_parallel,
            advection_parallel,
            mapping_data.mapping_tor2d_to_RZ,
            separated_parallel_advection);

    timers_init["Vlasov solver"]
            = std::chrono::duration<double>(steady_clock::now() - start_init_vlasov).count();

    //----------------------------------------------
    // Initialisation of the collision operator
    //----------------------------------------------
    steady_clock::time_point const start_init_collisions = steady_clock::now();
    // Create and initialise a collision operator
    DFieldMemVpar const coeff_intdvpar(
            neumann_spline_quadrature_coefficients<Kokkos::DefaultExecutionSpace>(
                    idxrange_glob_vpar,
                    spline_interpolator_vpar.get_builder()));
    //VG// [QUESTION] Why do we use trapezoid quadrature and not spline here ?
    DFieldMemMu const coeff_intdmu(
            simpson_trapezoid_quadrature_coefficients_1d<
                    Kokkos::DefaultExecutionSpace>(idxrange_glob_mu, Extremity::BACK));

    IdxRangeTor2D idxrange_tor2Dsplit(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldMemTor2D Bnorm_coll_alloc("Bnorm_coll", idxrange_tor2Dsplit);
    ddc::parallel_deepcopy(get_field(Bnorm_coll_alloc), B_norm[idxrange_tor2Dsplit]);
    IdxRangeSpTor2DVpar idxrange_Bstar_coll(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldMemSpTor2DVpar Bstars_coll_alloc("Bstars_coll", idxrange_Bstar_coll);
    DFieldSpTor2DVpar Bstars_coll(get_field(Bstars_coll_alloc));
    BstarTokamAxi Bstars_coll_builder(get_const_field(Bnorm_coll_alloc));
    Bstars_coll_builder(Bstars_coll);

    CollisionConfigurationSpTor2DV2D const collision_configuration(
            conf_gyselax,
            idxrange_sptor2Dv2D_tor2Dsplit,
            get_const_field(coeff_intdmu),
            get_const_field(coeff_intdvpar),
            get_const_field(Bnorm_coll_alloc),
            get_const_field(Bstars_coll_alloc));

    std::unique_ptr<CollisionOperator<CollisionConfigurationSpTor2DV2D>> collision_operator(
            nullptr);
    if (nbstep_collisions != -1) {
        collision_operator = std::make_unique<CollisionOperator<CollisionConfigurationSpTor2DV2D>>(
                collision_configuration);
    }
    timers_init["Collisions"]
            = std::chrono::duration<double>(steady_clock::now() - start_init_collisions).count();

    //----------------------------------------------
    // Initialisation of the poisson solver for kinetic electrons
    //----------------------------------------------
    steady_clock::time_point const start_init_poisson = steady_clock::now();
    //--> Initialisation of the Poisson solver LHS
    steady_clock::time_point const start_init_poisson_lhs = steady_clock::now();
    DFieldMemTor2D coeff_alpha_alloc(idxrange_glob_tor2d);
    DFieldMemTor2D coeff_beta_alloc(idxrange_glob_tor2d);
    FKEQNSolver::compute_alpha_beta(
            get_field(coeff_alpha_alloc),
            get_field(coeff_beta_alloc),
            get_const_field(B_norm),
            get_const_field(density_initconfig_sptor2D));
    //EB//Constructor is currently causing memory issues
    PolarSplineFEMAdapter poisson_solver(
            mapping_data
                    .mapping_tor2d_to_RZ, //VG??: It should be mapping_tor3d_to_cartesian but does not work for the moment
            spline_builder_tor2d,
            spline_evaluator_tor2d);
    poisson_solver.update_coefficients(
            get_const_field(coeff_alpha_alloc),
            get_const_field(coeff_beta_alloc));
    timers_init["QN equation/solver_lhs"]
            = std::chrono::duration<double>(steady_clock::now() - start_init_poisson_lhs).count();

    //--> Initialisation of the Poisson solver RHS
    steady_clock::time_point const start_init_poisson_rhs = steady_clock::now();
    DFieldMemV2D const quadrature_coeffs(
            trapezoid_quadrature_coefficients<Kokkos::DefaultExecutionSpace>(idxrange_glob_v2d));

    BstarTokamAxi Bstars_QNrhs_builder(get_const_field(B_norm));
    ChargeDensityCalculator const
            compute_rhs(MPI_COMM_WORLD, get_const_field(quadrature_coeffs), Bstars_QNrhs_builder);
    timers_init["QN equation/solver_rhs"]
            = std::chrono::duration<double>(steady_clock::now() - start_init_poisson_rhs).count();

    //--> Initialisation of the FKE Poisson solver
    FKEQNSolver qn_solver(poisson_solver, compute_rhs, gradient_cov);
    timers_init["QN equation"]
            = std::chrono::duration<double>(steady_clock::now() - start_init_poisson).count();

    //--> Initialisation of the fluid moments
    Quadrature<IdxRangeV2D, IdxRangeSpTor2DV2D> const integrate_v2d(
            get_const_field(quadrature_coeffs));
    FluidMoments<BstarTokamAxi, IdxRangeSpTor2DV2D>
            fluid_moments_op(integrate_v2d, Bstars_QNrhs_builder);

    timers_init["TOTAL"] = std::chrono::duration<double>(steady_clock::now() - start_init).count();

    //----------------------------------------------
    // Initialisation of the diagnostics
    //----------------------------------------------
    Diagnostics diagnostics(
            fluid_moments_op,
            id_run,
            time_globsimu,
            id_diag,
            dt_diag,
            id_fdistribu,
            dt_fdistribu);

    //---------------------------------------------------------------------
    //-- Global algorithm in time
    //---------------------------------------------------------------------
    PredCorr predictor_corrector(
            collision_operator,
            vlasov_solver,
            qn_solver,
            diagnostics,
            deltat,
            nbstep_collisions);

    predictor_corrector(
            fdistribu_tn_sptor2Dv2D_tor2Dsplit,
            fdistribu_buffer_sptor2Dv2D_tor2Dsplit,
            fdistribu_buffer_spv2Dtor2D_v2Dsplit,
            electrostatic_potential,
            iter_globsimu,
            time_globsimu,
            nbiter,
            timers_timestepper,
            timers_diagnostics);

    if (rank == 0) {
        std::cout << "============================================================" << std::endl;
        print_timers("initialisation", timers_init);
        print_timers("timestepper", timers_timestepper);
        print_timers("diagnostics", timers_diagnostics);
        std::cout << "============================================================" << std::endl;

        write_timers_to_file(
                rank,
                id_run,
                nbiter,
                timers_init,
                timers_timestepper,
                timers_diagnostics);
    }

    PC_tree_destroy(&conf_pdi);

    PC_tree_destroy(&conf_gyselax);

    PDI_finalize();

    MPI_Finalize();

    return EXIT_SUCCESS;
}
