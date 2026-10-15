// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>

#include <ddc/ddc.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "Bstar.hpp"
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
#include "magnetconfig_tokamaxi.hpp"
#include "mapping_tokamaxi.hpp"
#include "mesh_tokamaxi.hpp"
#include "mpi_scope_guard.hpp"
#include "mpitransposealltoall.hpp"
#include "neumann_spline_quadrature.hpp"
#include "paraconfpp.hpp"
#include "pdi_helper.hpp"
#include "polar_spline_fem_poisson_like_adapter.hpp"
#include "pred_corr.hpp"
#include "simpson_quadrature.hpp"
#include "species_info.hpp"
#include "timers.hpp"
#include "toroidal_axi_to_cartesian.hpp"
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

    // - Output info
    double const dt_diag = PCpp_double(conf_gyselax, ".Output.dt_diag");
    double const dt_fdistribu = PCpp_double(conf_gyselax, ".Output.dt_fdistribu");
    bool const timers_sync = static_cast<bool>(PCpp_bool(conf_gyselax, ".Output.timers_sync"));

    Timers::set_sync_mode(timers_sync);

    //---------------------------------------------------------------------
    // Initialisation of the mesh, i.e the IdxRange in all directions
    //---------------------------------------------------------------------
    auto wtime_step = Timers::get_time();

    MeshData mesh_data = read_initialise_mesh(conf_gyselax);
    check_mesh_consistency(mesh_data);
    expose_mesh_to_pdi(mesh_data);

    // Create MPI transpose for the distribution function between Tor2DDistributed and V2DDistributed layouts
    MPITransposeAllToAll<Tor2DSplit, V2DSplit>
            transpose(mesh_data.idxrange_glob_sptor2Dv2D, MPI_COMM_WORLD);
    IdxRangeSpTor2DV2D idxrange_sptor2Dv2D_tor2Dsplit(transpose.get_local_idx_range<Tor2DSplit>());
    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit(transpose.get_local_idx_range<V2DSplit>());

    //----------------------------------------------
    // Initialisation of the splines interpolators
    //----------------------------------------------
    // Create splines interpolators in (rho,theta) direction
    SplineTor2DInterpolator const spline_interpolator_tor2d(mesh_data.idxrange_glob_tor2d);
    SplineTor2DFDistribInterpolator const spline_interpolator_fdistrib_tor2d(
            mesh_data.idxrange_glob_tor2d);
    // Create splines interpolators in vpar direction batched over all other directions
    SplineVparInterpolator spline_interpolator_vpar(mesh_data.idxrange_glob_vpar);

    //----------------------------------------------
    // Initialisation of the maths operators
    //----------------------------------------------
    CentralFDMPartialDerivativeCreator<IdxRangeTor2D, Rho> const creator_partial_derivative_rho;
    CentralFDMPartialDerivativeCreator<IdxRangeTor2D, Theta> const creator_partial_derivative_theta;
    GradientCovTokamAxi
            gradient_cov(creator_partial_derivative_rho, creator_partial_derivative_theta);

    //----------------------------------------------
    // Read (R,Z) coordinates and initialise
    // the 3D mapping and the metric tensor evaluator
    // for the transformation coordinates (rho, theta, phi) to (x, y, z)
    //-------------------------------------------------------------------
    ToroidalToCartesianMetricTensorEvaluator::StorageMemType
            metric_precomp_alloc("metric_precomp", mesh_data.idxrange_glob_tor2d);

    MappingData mapping_data = initialise_mapping(
            mesh_data.idxrange_glob_tor2d,
            spline_interpolator_tor2d,
            metric_precomp_alloc);
    PDIplot_mapping(mapping_data);

    //----------------------------------------------
    // - Read magnetic configuration and initial equilibrium profiles
    // -- B contravariant components
    // -- mu0J contravariant components
    // -- safety factor
    // -- density (defined externally)
    // -- temperature (defined externally)
    // - Precompute the magnetic field norm and the gradient of the magnetic field norm
    //----------------------------------------------
    MagnetConfigData magnetconfig_data = initialise_magnetic_config(
            mesh_data.idxrange_glob_sptor2d,
            mapping_data,
            gradient_cov);

    //-------------------------------------------------------------
    // Initialisation of Bstar operator for Bstar_parallel and Bstar
    //  contravariant component computation
    //-------------------------------------------------------------
    BstarOp Bstars_op(
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian,
            get_const_field(magnetconfig_data.B_contra),
            get_const_field(magnetconfig_data.B_norm),
            get_const_field(magnetconfig_data.mu0J_contra));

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


    //-------------------------------------------------------------------
    // Initialisation of the electrostatic potential
    //-------------------------------------------------------------------
    DFieldMemTor2D
            electrostatic_potential_alloc("electrostatic_potential", mesh_data.idxrange_glob_tor2d);
    DFieldTor2D electrostatic_potential(get_field(electrostatic_potential_alloc));

    //-------------------------------------------------------------------
    // Initialisation of the Vlasov solver (advection operators)
    //-------------------------------------------------------------------
    // Initialisation of the advection field operators
    AdvecFieldVpar advection_field_vpar(
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian,
            get_const_field(magnetconfig_data.B_contra),
            get_const_field(mapping_data.jacobian),
            get_const_field(magnetconfig_data.gradB_cov),
            Bstars_op);
    AdvecFieldTor2D advection_field_tor2d(
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian,
            get_const_field(magnetconfig_data.B_contra),
            get_const_field(mapping_data.jacobian),
            get_const_field(magnetconfig_data.gradB_cov),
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
            mesh_data.idxrange_glob_tor1
                    .remove(IdxStepTor1(!flux_driven), // Don't advect at r=rmin unless flux driven
                            IdxStepTor1(1))); // Don't advect at r=rmax
    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit_adv(
            ddc::remove_dims_of(idxrange_spv2Dtor2D_v2Dsplit, mesh_data.idxrange_glob_tor1),
            idx_range_tor1_adv);
    AdvectionTor2D advection_tor2d(
            spline_interpolator_fdistrib_tor2d,
            find_feet,
            mapping_data.mapping_tor2d_to_RZ,
            idxrange_spv2Dtor2D_v2Dsplit_adv);

    // Create the operators to initialise the Vlasov solver with separated parallel advection.
    // These must be declared in the main scope so they don't get deleted before being used.
    // Create a theta advection field and advection operators
    SplineTor2Interpolator spline_interpolator_tor2(mesh_data.idxrange_glob_tor2);
    AdvecFieldParallel advection_field_parallel(
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian,
            get_const_field(magnetconfig_data.B_contra));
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
    if (nbstep_collisions != -1) {
        int Nvpar(mesh_data.idxrange_glob_vpar.size());
        int Nmu(mesh_data.idxrange_glob_mu.size());
        if ((Nvpar < 128 || Nmu < 48) && (rank == 0)) {
            std::cout << "Nvpar = " << Nvpar << " must be greater than 127." << std::endl;
            std::cout << "Nmu = " << Nmu << " must be greater than 48." << std::endl;
            std::exit(EXIT_FAILURE);
        }
    }
    // Create and initialise a collision operator
    DFieldMemVpar const coeff_intdvpar(
            neumann_spline_quadrature_coefficients<Kokkos::DefaultExecutionSpace>(
                    mesh_data.idxrange_glob_vpar,
                    spline_interpolator_vpar.get_builder()));
    //VG// [QUESTION] Why do we use trapezoid quadrature and not spline here ?
    DFieldMemMu const coeff_intdmu(
            simpson_trapezoid_quadrature_coefficients_1d<
                    Kokkos::DefaultExecutionSpace>(mesh_data.idxrange_glob_mu, Extremity::BACK));

    IdxRangeTor2D idxrange_tor2Dsplit(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldMemTor2D B_norm_coll_alloc("B_norm_coll", idxrange_tor2Dsplit);
    ddc::parallel_deepcopy(
            get_field(B_norm_coll_alloc),
            magnetconfig_data.B_norm[idxrange_tor2Dsplit]);
    IdxRangeSpTor2DVpar idxrange_Bstar_coll(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldMemSpTor2DVpar Bstars_coll_alloc("Bstars_coll", idxrange_Bstar_coll);
    DFieldSpTor2DVpar Bstars_coll(get_field(Bstars_coll_alloc));
    BstarOp Bstars_coll_op(
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian,
            get_const_field(magnetconfig_data.B_contra),
            get_const_field(B_norm_coll_alloc),
            get_const_field(magnetconfig_data.mu0J_contra));
    Bstars_coll_op(Bstars_coll);

    std::unique_ptr<CollisionConfigurationSpTor2DV2D const> collision_configuration;
    std::unique_ptr<CollisionOperator<CollisionConfigurationSpTor2DV2D>> collision_operator(
            nullptr);
    if (nbstep_collisions != -1) {
        //VG: TODO// Check with Etienne the fact that we have to pass a local view for B_norm and Bstar_s because it does not seem to be the case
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
    DFieldMemTor2D coeff_alpha_alloc(mesh_data.idxrange_glob_tor2d);
    DFieldMemTor2D coeff_beta_alloc(mesh_data.idxrange_glob_tor2d);
    FKEQNSolver::compute_alpha_beta(
            get_field(coeff_alpha_alloc),
            get_field(coeff_beta_alloc),
            get_const_field(magnetconfig_data.B_norm),
            get_const_field(magnetconfig_data.density_init_sptor2D));

    std::unique_ptr<IPolarPoissonLikeSolver<IdxRangeTor2D, IdxRangeTor2D>> poisson_solver;
    switch (poisson_solver_type) {
    case PoissonSolverType::POLAR_SPLINE_FEM:
        poisson_solver = std::make_unique<PolarSplineFEMAdapter>(
                mapping_data.mapping_tor2d_to_RZ,
                spline_interpolator_tor2d,
                std::optional(1000), // Max iterations
                std::optional(1.e-8), // Max tolerance
                std::optional(false), // Logging
                std::nullopt, // preconditioner block size
                std::optional(GkoMatrixResidualNorm::INF)); // Residual norm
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
            trapezoid_quadrature_coefficients<Kokkos::DefaultExecutionSpace>(
                    mesh_data.idxrange_glob_v2d));

    ChargeDensityCalculator const compute_rhs(
            MPI_COMM_WORLD,
            get_const_field(quadrature_coeffs),
            get_const_field(magnetconfig_data.density_init_sptor2D),
            get_const_field(magnetconfig_data.temperature_init_sptor2D),
            get_const_field(magnetconfig_data.Upar_init_sptor2D),
            Bstars_op);
    timers_init.log("QN equation/solver_rhs", wtime_substep);

    //--> Initialisation of the FKE Poisson solver
    FKEQNSolver qn_solver(*poisson_solver, compute_rhs, gradient_cov);

    timers_init.log("QN equation", wtime_step);

    //----------------------------------------------
    //--> Initialisation of the fluid moments
    //----------------------------------------------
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
