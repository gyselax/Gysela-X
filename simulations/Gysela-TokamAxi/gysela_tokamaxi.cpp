// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>

#include <ddc/ddc.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "Bstar.hpp"
#include "advection_field_tor2d.hpp"
#include "advection_field_vpar.hpp"
#include "central_fdm_partial_derivatives.hpp"
#include "charge_density_calculator.hpp"
#include "collision_configuration.hpp"
#include "collision_operator.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "fke_qnsolver.hpp"
#include "fluid_moments.hpp"
#include "geometry_tokamaxi.hpp"
#include "gmg_polar_poisson_like_solver.hpp"
#include "gradient_tokamaxi.hpp"
#include "io_helpers.hpp"
#include "io_run_info.hpp"
#include "krook_radial_buffer.hpp"
#include "lie_poisson_bracket.hpp"
#include "mapping_tokamaxi.hpp"
#include "mpi_scope_guard.hpp"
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
#include "timers.hpp"
#include "toroidal_axi_to_cartesian.hpp"
#include "transpose.hpp"
#include "vpartor2dvpar_vlasovsolver.hpp"

using std::cerr;
using std::cout;
using std::endl;
using namespace vlasov_vpar2dvpar;
namespace fs = std::filesystem;

using CollisionConfigurationSpTor2DV2D
        = CollisionConfiguration<Species, GridTor1, GridTor2, GridVpar, GridMu>;
using GMGSolver
        = GMGPolarPoissonLikeSolver<Curvilinear2DToRZ, GridTor1, GridTor2, SplineTor2DInterpolator>;

enum class PoissonSolverType { POLAR_SPLINE_FEM, GMGPOLAR };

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

PoissonSolverType to_poisson_solver_type(std::string const& solver)
{
    if (solver == "PolarSplineFEM")
        return PoissonSolverType::POLAR_SPLINE_FEM;
    else if (solver == "GMGPolar")
        return PoissonSolverType::GMGPOLAR;
    else {
        cerr << "ERROR: poisson_solver must be one of :" << endl;
        cerr << " - PolarSplineFEM" << endl;
        cerr << " - GMGPolar" << endl;
        std::exit(EXIT_FAILURE);
    }
}


//%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
//   MAIN
//%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
int main(int argc, char** argv)
{
    Timers timers_init;
    Timers timers_timestepper;
    Timers timers_diagnostics;

    if (argc != 3) {
        display_help(argv[0]);
    }
    PC_tree_t conf_gyselax = PC_parse_path(validate_yaml_path(argv[0], argv[1]));
    PC_tree_t conf_pdi = PC_parse_path(validate_yaml_path(argv[0], argv[2]));
    PC_errhandler(PC_NULL_HANDLER);

    MpiScopeGuard mpi_scope(argc, argv);
    Kokkos::ScopeGuard kokkos_scope(argc, argv);
    ddc::ScopeGuard ddc_scope(argc, argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int nmpi;
    MPI_Comm_size(MPI_COMM_WORLD, &nmpi);
    write_run_info(rank, nmpi);

    PDI_init(conf_pdi);

    auto wtime_init = Timers::get_time();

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
            = PCpp_bool(conf_gyselax, ".Algorithm.separated_parallel_advection");
    bool const flux_driven = PCpp_bool(conf_gyselax, ".Algorithm.flux_driven");
    PoissonSolverType const poisson_solver_type
            = to_poisson_solver_type(PCpp_string(conf_gyselax, ".Algorithm.poisson_solver"));
    if (rank == 0) {
        std::cout << "Separated parallel advection: "
                  << (separated_parallel_advection ? "true" : "false") << std::endl;
        std::cout << "Flux driven: " << (flux_driven ? "true" : "false") << std::endl;
    }

    //[HB] - Krook Radial Buffer Zone Info : I don't know if it is the most beautiful
    //[HB]  way to read info
    bool const krook_buffer_enabled
            = (PC_status(PC_get(conf_gyselax, ".KrookRadialBuffer")) == PC_OK)
              && PCpp_bool(conf_gyselax, ".KrookRadialBuffer.enabled");
    double buffer_rho_center = 0.;
    double buffer_width = 0.0;

    if (krook_buffer_enabled) {
        buffer_rho_center = PCpp_double(conf_gyselax, ".KrookRadialBuffer.rho_center");
        buffer_width = PCpp_double(conf_gyselax, ".KrookRadialBuffer.width");
        if (rank == 0) {
            std::cout << "Krook radial buffer parameters read. rho_center = " << buffer_rho_center
                      << ", width = " << buffer_width << endl;
        }
    }

    // - Output info
    double const dt_diag = PCpp_double(conf_gyselax, ".Output.dt_diag");
    double const dt_fdistribu = PCpp_double(conf_gyselax, ".Output.dt_fdistribu");
    bool const timers_sync = static_cast<bool>(PCpp_bool(conf_gyselax, ".Output.timers_sync"));

    Timers::set_sync_mode(timers_sync);

    //----------------------------------------------
    // Read information from the HDF5 file read_input_filename
    //----------------------------------------------
    auto wtime_step = Timers::get_time();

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
    // --> Create builder and evaluator
    SplineTor2DFDistribInterpolator const spline_interpolator_fdistrib_tor2d(idxrange_glob_tor2d);
    SplineTor2DInterpolator const spline_interpolator_tor2d(idxrange_glob_tor2d);
    SplineTor2DBuilder const& spline_builder_tor2d(spline_interpolator_tor2d.get_builder());
    SplineTor2DEvaluator spline_evaluator_tor2d(spline_interpolator_tor2d.get_evaluator());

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
    // -- Read B contravariant components
    // -- Read mu0J contravariant components
    // -- Read safety factor
    // -- Read density (defined externally)
    // -- Read temperature (defined externally)
    //----------------------------------------------
    DFieldMemTor2D_host R_coord_alloc_host("R_coord_host", idxrange_glob_tor2d);
    DFieldMemTor2D_host Z_coord_alloc_host("Z_coord_host", idxrange_glob_tor2d);
    DFieldMemTor1_host safety_factor_tor1_alloc_host("safety_factor_tor1_host", idxrange_glob_tor1);
    DVectorFieldMemTor2D_host<Rho, Theta, Phi>
            B_contra_alloc_host("B_contra_host", idxrange_glob_tor2d);
    DVectorFieldMemTor2D_host<Rho, Theta, Phi>
            mu0J_contra_alloc_host("mu0J_contra_host", idxrange_glob_tor2d);
    DFieldMemSpTor2D_host density_initconfig_sptor2D_alloc_host(
            "density_initconfig_sptor2D_host",
            idxrange_glob_sptor2d);
    DFieldMemSpTor2D_host temperature_initconfig_sptor2D_alloc_host(
            "temperature_initconfig_sptor2D_host",
            idxrange_glob_sptor2d);
    DFieldMemSpTor2D_host Upar_initconfig_sptor2D_alloc_host(
            "Upar_initconfig_sptor2D_host",
            idxrange_glob_sptor2d);
    ddc::PdiEvent("read_initial_config")
            .with("R_coord", R_coord_alloc_host)
            .with("Z_coord", Z_coord_alloc_host)
            .with("B_tor1_contra", ddcHelper::get<Rho>(B_contra_alloc_host))
            .with("B_tor2_contra", ddcHelper::get<Theta>(B_contra_alloc_host))
            .with("B_tor3_contra", ddcHelper::get<Phi>(B_contra_alloc_host))
            .with("mu0J_tor1_contra", ddcHelper::get<Rho>(mu0J_contra_alloc_host))
            .with("mu0J_tor2_contra", ddcHelper::get<Theta>(mu0J_contra_alloc_host))
            .with("mu0J_tor3_contra", ddcHelper::get<Phi>(mu0J_contra_alloc_host))
            .with("safety_factor_tor1", safety_factor_tor1_alloc_host)
            .with("density_equil", density_initconfig_sptor2D_alloc_host)
            .with("temperature_equil", temperature_initconfig_sptor2D_alloc_host)
            .with("Upar_equil", Upar_initconfig_sptor2D_alloc_host);
    auto B_contra_alloc = ddcHelper::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(B_contra_alloc_host));
    DVectorFieldTor2D<Rho, Theta, Phi> B_contra(get_field(B_contra_alloc));
    auto mu0J_contra_alloc = ddcHelper::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(mu0J_contra_alloc_host));
    DVectorFieldTor2D<Rho, Theta, Phi> mu0J_contra(get_field(mu0J_contra_alloc));

    //-------------------------------------------------------------------
    // Definition of the 3D mapping and the metric tensor evaluator
    // for the transformation coordinates (rho, theta, phi) to (x, y, z)
    //-------------------------------------------------------------------

    ToroidalToCartesianMetricTensorEvaluator::StorageMemType
            metric_precomp_alloc("metric_precomp", idxrange_glob_tor2d);

    MappingData mapping_data = initialise_mapping_and_metric(
            spline_builder_tor2d,
            spline_evaluator_tor2d,
            get_const_field(R_coord_alloc_host),
            get_const_field(Z_coord_alloc_host),
            metric_precomp_alloc);

    io_mapping(mapping_data);

    // Maths operators
    CentralFDMPartialDerivativeCreator<IdxRangeTor2D, Rho> const creator_partial_derivative_rho;
    CentralFDMPartialDerivativeCreator<IdxRangeTor2D, Theta> const creator_partial_derivative_theta;
    GradientCovTokamAxi
            gradient_cov(creator_partial_derivative_rho, creator_partial_derivative_theta);

    // Pre-computed Jacobian
    DFieldMemTor2D jacobian_alloc("jacobian", idxrange_glob_tor2d);
    DFieldTor2D jacobian = get_field(jacobian_alloc);
    auto const& mapping_tor3d_to_cartesian = mapping_data.mapping_tor3d_to_cartesian;
    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idxrange_glob_tor2d,
            KOKKOS_LAMBDA(IdxTor2D const idx_B) {
                auto const coord_point = ddc::coordinate(idx_B);
                jacobian(idx_B) = mapping_tor3d_to_cartesian.jacobian(coord_point);
            });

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
    DVectorFieldMem<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
            gradB_cov_alloc("gradB_cov", idxrange_glob_tor2d);
    DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradB_cov
            = get_field(gradB_cov_alloc);
    gradient_cov(gradB_cov, get_const_field(B_norm));

    //-------------------------------------------------------------
    // Initialisation of Bstar operator for Bstar_parallel and Bstar
    //  contravariant component computation
    //-------------------------------------------------------------
    BstarOp Bstars_op(
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian,
            get_const_field(B_contra),
            get_const_field(B_norm),
            get_const_field(mu0J_contra));

    timers_init.log("Magnetic configuration", wtime_step);

    //----------------------------------------------
    // - Read the distribution function (sp, tor1, tor2, vpar, mu)
    // [TODO] Add the checking of the size of all dimensions in pdi_out.yml.hpp)
    //----------------------------------------------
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

    timers_init.log("Distribution functions", wtime_step);

    //----------------------------------------------
    // Equilibrium density, temperature and parallel velocity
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
    auto Upar_initconfig_sptor2D_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(Upar_initconfig_sptor2D_alloc_host));
    DFieldSpTor2D Upar_initconfig_sptor2D(get_field(Upar_initconfig_sptor2D_alloc));

    //-------------------------------------------------------------------
    // Initialisation of the electrostatic potential
    //-------------------------------------------------------------------
    DFieldMemTor2D electrostatic_potential_alloc("electrostatic_potential", idxrange_glob_tor2d);
    DFieldTor2D electrostatic_potential(get_field(electrostatic_potential_alloc));

    //-------------------------------------------------------------------
    // Initialization of Krook buffer region
    //-------------------------------------------------------------------
    std::optional<DFieldMemSpTor2DV2D> fdistribu_eq_alloc;
    std::unique_ptr<KrookRadialBuffer> krook_radial_buffer;

    if (krook_buffer_enabled) {
        host_t<DFieldMemSp> buffer_krook_coeff_alloc(idxrange_glob_kinsp);
        int ncoeff = 0;
        PC_len(PC_get(conf_gyselax, ".KrookRadialBuffer.buffer_krook_coeff"), &ncoeff);
        if (ncoeff != static_cast<int>(idxrange_glob_kinsp.size())) {
            cerr << "ERROR: KrookRadialBuffer.buffer_krook_coeff must have one value per "
                    "kinetic species ("
                 << idxrange_glob_kinsp.size() << "), got " << ncoeff << endl;
            std::exit(EXIT_FAILURE);
        }

        for (IdxSp const isp : idxrange_glob_kinsp) {
            int const i = (isp - idxrange_glob_kinsp.front()).value();
            std::string const key
                    = ".KrookRadialBuffer.buffer_krook_coeff[" + std::to_string(i) + "]";
            buffer_krook_coeff_alloc(isp) = PCpp_double(conf_gyselax, key);
        }

        // Fill the buffer region target distribution
        // To ask: is it the better way (to use &) to go with in DDC and GYSELA?
        DFieldMemSpTor2DV2D& fdistribu_eq
                = fdistribu_eq_alloc.emplace(idxrange_sptor2Dv2D_tor2Dsplit);

        // Copy the initial distribution function as relaxation function
        ddc::parallel_deepcopy(get_field(fdistribu_eq), fdistribu_tn_sptor2Dv2D_tor2Dsplit);

        krook_radial_buffer = std::make_unique<KrookRadialBuffer>(
                KrookRadialBuffer::IdxRangeSpTor1(idxrange_glob_kinsp, idxrange_glob_tor1),
                get_const_field(buffer_krook_coeff_alloc),
                buffer_rho_center,
                buffer_width,
                get_const_field(fdistribu_eq));
    }
    //-------------------------------------------------------------------
    // Initialisation of the Vlasov solver (advection operators)
    //-------------------------------------------------------------------

    // Initialisation of the advection field operators
    AdvecFieldVpar advection_field_vpar(
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian,
            get_const_field(B_contra),
            get_const_field(jacobian),
            get_const_field(gradB_cov),
            Bstars_op);
    AdvecFieldTor2D advection_field_tor2d(
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian,
            get_const_field(B_contra),
            get_const_field(jacobian),
            get_const_field(gradB_cov),
            Bstars_op);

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
            spline_interpolator_tor2d);
    IdxRangeTor1 idx_range_tor1_adv(
            idxrange_glob_tor1
                    .remove(IdxStepTor1(!flux_driven), // Don't advect at r=rmin unless flux driven
                            IdxStepTor1(1))); // Don't advect at r=rmax
    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit_adv(
            ddc::remove_dims_of(idxrange_spv2Dtor2D_v2Dsplit, idxrange_glob_tor1),
            idx_range_tor1_adv);
    AdvectionTor2D advection_tor2d(
            spline_interpolator_fdistrib_tor2d,
            find_feet,
            mapping_data.mapping_tor2d_to_RZ,
            idxrange_spv2Dtor2D_v2Dsplit_adv);

    // Create the operators to initialise the Vlasov solver with separated parallel advection.
    // These must be declared in the main scope so they don't get deleted before being used.
    // Create a theta advection field and advection operators
    SplineTor2Interpolator spline_interpolator_tor2(idxrange_glob_tor2);
    AdvecFieldParallel advection_field_parallel(
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian,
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
            separated_parallel_advection,
            idx_range_tor1_adv);

    timers_init.log("Vlasov solver", wtime_step);

    //----------------------------------------------
    // Initialisation of the collision operator
    //----------------------------------------------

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
    DFieldMemTor2D B_norm_coll_alloc("B_norm_coll", idxrange_tor2Dsplit);
    ddc::parallel_deepcopy(get_field(B_norm_coll_alloc), B_norm[idxrange_tor2Dsplit]);
    IdxRangeSpTor2DVpar idxrange_Bstar_coll(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldMemSpTor2DVpar Bstars_coll_alloc("Bstars_coll", idxrange_Bstar_coll);
    DFieldSpTor2DVpar Bstars_coll(get_field(Bstars_coll_alloc));
    BstarOp Bstars_coll_op(
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian,
            get_const_field(B_contra),
            get_const_field(B_norm_coll_alloc),
            get_const_field(mu0J_contra));
    Bstars_coll_op(Bstars_coll);

    std::unique_ptr<CollisionConfigurationSpTor2DV2D const> collision_configuration;

    std::unique_ptr<CollisionOperator<CollisionConfigurationSpTor2DV2D>> collision_operator(
            nullptr);
    if (nbstep_collisions != -1) {
        collision_configuration = std::make_unique<CollisionConfigurationSpTor2DV2D const>(
                conf_gyselax,
                idxrange_sptor2Dv2D_tor2Dsplit,
                get_const_field(coeff_intdmu),
                get_const_field(coeff_intdvpar),
                get_const_field(B_norm_coll_alloc),
                get_const_field(Bstars_coll_alloc));
        collision_operator = std::make_unique<CollisionOperator<CollisionConfigurationSpTor2DV2D>>(
                *collision_configuration);
    }

    timers_init.log("Collisions", wtime_step);

    //----------------------------------------------
    // Initialisation of the poisson solver for kinetic electrons
    //----------------------------------------------
    //--> Initialisation of the Poisson solver LHS
    auto wtime_substep = Timers::get_time();
    DFieldMemTor2D coeff_alpha_alloc(idxrange_glob_tor2d);
    DFieldMemTor2D coeff_beta_alloc(idxrange_glob_tor2d);
    FKEQNSolver::compute_alpha_beta(
            get_field(coeff_alpha_alloc),
            get_field(coeff_beta_alloc),
            get_const_field(B_norm),
            get_const_field(density_initconfig_sptor2D));

    std::unique_ptr<IPolarPoissonLikeSolver<IdxRangeTor2D, IdxRangeTor2D>> poisson_solver;
    switch (poisson_solver_type) {
    case PoissonSolverType::POLAR_SPLINE_FEM:
        poisson_solver = std::make_unique<PolarSplineFEMAdapter>(
                mapping_data.mapping_tor2d_to_RZ,
                spline_interpolator_tor2d,
                std::optional(1000), // Max iterations
                std::optional(1.e-8), // Max tolerance
                std::optional(false)); // Logging
        break;
    case PoissonSolverType::GMGPOLAR:
        poisson_solver = std::make_unique<GMGSolver>(
                mapping_data.mapping_tor2d_to_RZ,
                spline_interpolator_tor2d,
                gmgpolar::ExtrapolationType::NONE,
                std::optional(1000), // Max iterations
                std::optional(1.e-8), // Max tolerance
                std::optional(false)); // Logging
        break;
    }
    poisson_solver->update_coefficients(
            get_const_field(coeff_alpha_alloc),
            get_const_field(coeff_beta_alloc));
    timers_init.log("QN equation/solver_lhs", wtime_substep);

    //--> Initialisation of the Poisson solver RHS
    DFieldMemV2D const quadrature_coeffs(
            trapezoid_quadrature_coefficients<Kokkos::DefaultExecutionSpace>(idxrange_glob_v2d));

    ChargeDensityCalculator const compute_rhs(
            MPI_COMM_WORLD,
            get_const_field(quadrature_coeffs),
            get_const_field(density_initconfig_sptor2D),
            get_const_field(temperature_initconfig_sptor2D),
            get_const_field(Upar_initconfig_sptor2D),
            Bstars_op);
    timers_init.log("QN equation/solver_rhs", wtime_substep);

    //--> Initialisation of the FKE Poisson solver
    FKEQNSolver qn_solver(*poisson_solver, compute_rhs, gradient_cov);

    timers_init.log("QN equation", wtime_step);

    //--> Initialisation of the fluid moments
    Quadrature<IdxRangeV2D, IdxRangeSpTor2DV2D> const integrate_v2d(
            get_const_field(quadrature_coeffs));
    FluidMoments<BstarOp, IdxRangeSpTor2DV2D> fluid_moments_op(integrate_v2d, Bstars_op);

    timers_init.log("Fluid moments", wtime_step);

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

    timers_init.log("Diagnostics", wtime_step);

    timers_init.log("TOTAL", wtime_init);
    Timers::sync_point();

    //---------------------------------------------------------------------
    //-- Global algorithm in time
    //---------------------------------------------------------------------
    PredCorr predictor_corrector(
            collision_operator,
            krook_radial_buffer,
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
        double total
                = timers_init.total() + timers_timestepper.total() + timers_diagnostics.total();
        std::cout << "============================================================" << std::endl;
        print_timers(std::cout, "initialisation", timers_init);
        print_timers(std::cout, "timestepper", timers_timestepper);
        print_timers(std::cout, "diagnostics", timers_diagnostics);
        std::cout << "============================================================" << std::endl;
        std::cout << "Total runtime = " << total << " s" << std::endl;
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

    return EXIT_SUCCESS;
}
