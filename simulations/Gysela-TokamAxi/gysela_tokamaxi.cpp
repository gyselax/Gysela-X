// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>

#include <ddc/ddc.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "Bstar.hpp"
#include "central_fdm_partial_derivatives.hpp"
#include "charge_density_tokamaxi.hpp"
#include "collision_config_tokamaxi.hpp"
#include "collision_operator.hpp"
#include "constant_partial_derivatives.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "fke_qnsolver_tokamaxi.hpp"
#include "fluid_moments.hpp"
#include "geometry_tokamaxi.hpp"
#include "gmg_polar_poisson_like_solver.hpp"
#include "gradient_creator.hpp"
#include "gradient_gyro.hpp"
#include "gyroaverage_operator.hpp"
#include "io_helpers.hpp"
#include "io_run_info.hpp"
#include "krook_radial_buffer.hpp"
#include "magnetconfig_tokamaxi.hpp"
#include "mapping_tokamaxi.hpp"
#include "mesh_tokamaxi.hpp"
#include "mpi_layout_tokamaxi.hpp"
#include "mpi_scope_guard.hpp"
#include "mpitransposealltoall.hpp"
#include "neumann_spline_quadrature.hpp"
#include "operators_tokamaxi.hpp"
#include "output.hpp"
#include "paraconfpp.hpp"
#include "pdi_helper.hpp"
#include "polar_spline_fem_poisson_like_adapter.hpp"
#include "pred_corr_tokamaxi.hpp"
#include "simpson_quadrature.hpp"
#include "species_info.hpp"
#include "timers.hpp"
#include "tor2dvpar_vlasovsolver_tokamaxi.hpp"
#include "toroidal_axi_to_cartesian.hpp"
#include "vlasov_operators_tokamaxi.hpp"

using std::cerr;
using std::cout;
using std::endl;
using namespace tokamaxi_operators;
namespace fs = std::filesystem;

using GMGSolver
        = GMGPolarPoissonLikeSolver<Curvilinear2DToRZ, GridTor1, GridTor2, SplineTor2DInterpolator>;
using PolarFEMSolver
        = PolarSplineFEMAdapter<BSplinesTor1, BSplinesTor2, SplineTor2DInterpolator, IdxRangeTor2D>;
using GyroaverageOperatorType
        = GyroAverageOperator<SplineTor2DInterpolator, IdxRange<Species, GridMu>>;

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
    PDI_expose("mpi_rank", &rank, PDI_OUT);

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

    // - Gyroaverage Info
    int const gyroaverage_nbpoints
            = static_cast<int>(PCpp_int(conf_gyselax, ".Gyroaverage.nb_points"));
    bool const gyroaverage_active = (gyroaverage_nbpoints != 0);
    if (gyroaverage_active && rank == 0) {
        std::cout << "Gyroaverage coefficients: ";
        if (gyroaverage_nbpoints == -1)
            std::cout << "loaded from file";
        else
            std::cout << "generate " << gyroaverage_nbpoints << " sample points";
        std::cout << std::endl;
    }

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
    double buffer_rho_centre = 0.;
    double buffer_width = 0.0;

    if (krook_buffer_enabled) {
        buffer_rho_centre = PCpp_double(conf_gyselax, ".KrookRadialBuffer.rho_centre");
        buffer_width = PCpp_double(conf_gyselax, ".KrookRadialBuffer.width");
        if (rank == 0) {
            std::cout << "Krook radial buffer parameters read. rho_centre = " << buffer_rho_centre
                      << ", width = " << buffer_width << endl;
        }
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

    IdxRangeSpTor2DV2D idxrange_glob_sptor2Dv2D = read_initialise_mesh(conf_gyselax);
    IdxRangeSp idxrange_glob_kinsp(idxrange_glob_sptor2Dv2D);
    IdxRangeTor1 idxrange_glob_tor1(idxrange_glob_sptor2Dv2D);
    IdxRangeTor2 idxrange_glob_tor2(idxrange_glob_sptor2Dv2D);
    IdxRangeTor2D idxrange_glob_tor2d(idxrange_glob_sptor2Dv2D);
    IdxRangeSpTor2D idxrange_glob_sptor2d(idxrange_glob_sptor2Dv2D);
    IdxRangeVpar idxrange_glob_vpar(idxrange_glob_sptor2Dv2D);
    IdxRangeMu idxrange_glob_mu(idxrange_glob_sptor2Dv2D);
    IdxRangeV2D idxrange_glob_v2d(idxrange_glob_sptor2Dv2D);
    check_mesh_consistency(idxrange_glob_sptor2Dv2D);
    expose_mesh_to_pdi(idxrange_glob_sptor2Dv2D);

    // Create MPI transpose for the distribution function between Tor2D-distributed and V2D-distributed layouts
    MPITransposeAllToAll<Tor2DSplit, V2DSplit> transpose(idxrange_glob_sptor2Dv2D, MPI_COMM_WORLD);
    IdxRangeSpTor2DV2D idxrange_sptor2Dv2D_tor2Dsplit(transpose.get_local_idx_range<Tor2DSplit>());
    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit(transpose.get_local_idx_range<V2DSplit>());

    // Create MPI transpose for the data that has been integrated in vpar
    IdxRangeSpTor2DMu const idxrange_glob_sptor2Dmu(
            idxrange_glob_kinsp,
            idxrange_glob_tor1,
            idxrange_glob_tor2,
            idxrange_glob_mu);
    // TODO: use different communicator
    MPITransposeAllToAll<LayoutTor2DMu_Tor2DSplit, LayoutTor2DMu_MuSplit>
            transpose_tor2D_mu(idxrange_glob_sptor2Dmu, MPI_COMM_WORLD, true);

    //----------------------------------------------
    // Initialisation of the splines interpolators
    //----------------------------------------------
    // Create splines interpolators in (rho,theta) direction
    SplineTor2DInterpolator const spline_interpolator_tor2d(idxrange_glob_tor2d);
    SplineTor2DFDistribInterpolator const spline_interpolator_fdistrib_tor2d(idxrange_glob_tor2d);
    // Create splines interpolators in vpar direction batched over all other directions
    SplineVparInterpolator spline_interpolator_vpar(idxrange_glob_vpar);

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

    //----------------------------------------------
    // - Read magnetic configuration and initial equilibrium profiles
    // -- B contravariant components
    // -- safety factor
    // -- density (defined externally)
    // -- temperature (defined externally)
    // - Precompute the magnetic field norm and the gradient of the magnetic field norm
    //----------------------------------------------
    MagnetConfigData magnetconfig_data = initialise_magnetic_config(
            idxrange_glob_sptor2d,
            mapping_data,
            creator_partial_derivative_rho,
            creator_partial_derivative_theta,
            creator_partial_derivative_phi,
            gradient_cov,
            false);

    //----------------------------------------------
    // Gyroaveraging operator
    //----------------------------------------------
    GyroaverageOperatorType::GyroCoeffsCoordsMem gyrocoeffs_coords_alloc;
    GyroaverageOperatorType::GyroCoeffsWeightsMem gyrocoeffs_weights_alloc;

    if (gyroaverage_nbpoints == -1) {
        throw std::runtime_error(
                "Loading gyroaverage coefficients from files is not implemented yet");
        /*
        TODO: read the number of sample points from the file
        std::tie(gyrocoeffs_coords_alloc, gyrocoeffs_weights_alloc)
                = GyroaverageOperatorType::build_empty_coefficients(
                        IdxRange<Species, GridMu>(
                                transpose_tor2D_mu.get_local_idx_range<LayoutTor2DMu_MuSplit>()),
                        IdxRangeTor2D(
                                transpose_tor2D_mu.get_local_idx_range<LayoutTor2DMu_MuSplit>()),
                        gyroaverage_nbpoints_file);
        TODO: Load the coefficients into the FieldMems
        */
    } else if (gyroaverage_nbpoints > 0) {
        DFieldMem<IdxRange<Species, GridMu>> larmor_factor_params_alloc(
                "larmor_factor_params",
                IdxRange<Species, GridMu>(
                        transpose_tor2D_mu.get_local_idx_range<LayoutTor2DMu_MuSplit>()));
        DField<IdxRange<Species, GridMu>> larmor_factor_params
                = get_field(larmor_factor_params_alloc);
        DFieldMemTor2D larmor_factor_space_alloc(
                "larmor_factor_space",
                IdxRangeTor2D(transpose_tor2D_mu.get_local_idx_range<LayoutTor2DMu_MuSplit>()));
        DFieldTor2D larmor_factor_space = get_field(larmor_factor_space_alloc);

        std::source_location const location_gyroradius_spmu = std::source_location::current();
        ddc::parallel_for_each(
                location_gyroradius_spmu.function_name(),
                Kokkos::DefaultExecutionSpace(),
                get_idx_range(larmor_factor_params),
                KOKKOS_LAMBDA(Idx<Species, GridMu> const idx_spmu) {
                    Idx<Species> isp(idx_spmu);
                    IdxMu imu(idx_spmu);

                    double const mu = ddc::coordinate(imu);
                    double const mass = ddc::discrete_space<Species>().mass(isp);
                    double const charge = ddc::discrete_space<Species>().charge(isp);
                    // rho = sqrt(2 mu m_s / B) / q_s
                    larmor_factor_params(idx_spmu)
                            = Kokkos::sqrt(2 * mu * mass) / Kokkos::fabs(charge);
                });
        DFieldTor2D const B_norm_proxy = magnetconfig_data.B_norm;
        std::source_location const location_gyroradius_tor2D = std::source_location::current();
        ddc::parallel_for_each(
                location_gyroradius_tor2D.function_name(),
                Kokkos::DefaultExecutionSpace(),
                get_idx_range(larmor_factor_space),
                KOKKOS_LAMBDA(IdxTor2D const idx_tor2d) {
                    larmor_factor_space(idx_tor2d) = 1 / Kokkos::sqrt(B_norm_proxy(idx_tor2d));
                });

        std::tie(gyrocoeffs_coords_alloc, gyrocoeffs_weights_alloc)
                = GyroaverageOperatorType::build_circular_coefficients(
                        CartesianToCircular<R, Z, Rho, Theta>(),
                        larmor_factor_params,
                        larmor_factor_space,
                        gyroaverage_nbpoints);
    }

    std::unique_ptr<GyroaverageOperatorType> gyroaverage_ptr(nullptr);

    if (gyroaverage_active) {
        gyroaverage_ptr = std::make_unique<GyroaverageOperatorType>(
                spline_interpolator_tor2d,
                gyrocoeffs_coords_alloc,
                gyrocoeffs_weights_alloc);
    }

    // Gradient operators
    GradientGyro gradient_gyro(gradient_cov, transpose_tor2D_mu, gyroaverage_ptr);

    //-------------------------------------------------------------
    // Initialisation of Bstar operator for Bstar_parallel and Bstar
    //  contravariant component computation
    //-------------------------------------------------------------
    BstarOp Bstars_op(
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian,
            get_const_field(magnetconfig_data.B_contra),
            get_const_field(magnetconfig_data.B_norm),
            get_const_field(magnetconfig_data.curlb_contra),
            get_const_field(magnetconfig_data.b_dot_curlb));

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
    expose_mesh_to_pdi("local_tor1", IdxRangeTor1(idxrange_sptor2Dv2D_tor2Dsplit));
    expose_mesh_to_pdi("local_tor2", IdxRangeTor2(idxrange_sptor2Dv2D_tor2Dsplit));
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
    DFieldMemTor2D electrostatic_potential_alloc("electrostatic_potential", idxrange_glob_tor2d);
    DFieldTor2D electrostatic_potential(get_field(electrostatic_potential_alloc));

    //-------------------------------------------------------------------
    // Initialisation of Krook buffer region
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
                buffer_rho_centre,
                buffer_width,
                get_const_field(fdistribu_eq));
    }
    //-------------------------------------------------------------------
    // Initialisation of the Vlasov solver (advection operators)
    //-------------------------------------------------------------------
    // Initialisation of the advection field operators
    AdvecFieldVpar advection_field_vpar(
            mapping_data.mapping_tor3d_to_cartesian,
            get_const_field(magnetconfig_data.B_contra),
            get_const_field(mapping_data.jacobian),
            get_const_field(magnetconfig_data.gradB_cov),
            Bstars_op);
    AdvecFieldTor2D advection_field_tor2d(
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian,
            get_const_field(mapping_data.jacobian),
            get_const_field(magnetconfig_data.B_contra),
            get_const_field(magnetconfig_data.curlB_perp_contra),
            get_const_field(magnetconfig_data.B_norm),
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
            get_const_field(magnetconfig_data.B_contra));
    AdvectionParallel advection_parallel(spline_interpolator_tor2, characteristic_timestepper_rk2);

    //--> Initialisation of the Vlasov solver
    Tor2DVparVlasovSolverTokamAxi vlasov_solver(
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
        int Nvpar(idxrange_glob_vpar.size());
        int Nmu(idxrange_glob_mu.size());
        if ((Nvpar < 128 || Nmu < 48) && (rank == 0)) {
            std::cout << "Nvpar = " << Nvpar << " must be greater than 127." << std::endl;
            std::cout << "Nmu = " << Nmu << " must be greater than 48." << std::endl;
            std::exit(EXIT_FAILURE);
        }
    }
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
            get_const_field(magnetconfig_data.curlb_contra),
            get_const_field(magnetconfig_data.b_dot_curlb));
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
    DFieldMemTor2D coeff_alpha_alloc(idxrange_glob_tor2d);
    DFieldMemTor2D coeff_beta_alloc(idxrange_glob_tor2d);
    FKEQNSolverTokamAxi::compute_alpha_beta(
            get_field(coeff_alpha_alloc),
            get_field(coeff_beta_alloc),
            get_const_field(magnetconfig_data.B_norm),
            get_const_field(magnetconfig_data.density_init_sptor2D));

    std::unique_ptr<IPolarPoissonLikeSolver<IdxRangeTor2D, IdxRangeTor2D>> poisson_solver;
    switch (poisson_solver_type) {
    case PoissonSolverType::POLAR_SPLINE_FEM:
        poisson_solver = std::make_unique<PolarFEMSolver>(
                mapping_data.mapping_tor2d_to_RZ,
                spline_interpolator_tor2d,
                idxrange_glob_tor2d,
                std::optional(10000), // Max iterations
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
                std::optional(10000), // Max iterations
                std::optional(1.e-8), // Max tolerance
                std::optional(false)); // Logging
        break;
    }
    poisson_solver->update_coefficients(
            get_const_field(coeff_alpha_alloc),
            get_const_field(coeff_beta_alloc));
    timers_init.log("QN equation/solver_lhs", wtime_substep);

    //--> Initialisation of the Poisson solver RHS
    DFieldMemVpar const coeff_intdvpar_trapezoid(
            trapezoid_quadrature_coefficients<Kokkos::DefaultExecutionSpace>(idxrange_glob_vpar));
    DFieldMemMu const coeff_intdmu_trapezoid(
            trapezoid_quadrature_coefficients<Kokkos::DefaultExecutionSpace>(idxrange_glob_mu));
    IdxRangeMu idx_range_mu_musplit(
            transpose_tor2D_mu.get_local_idx_range<LayoutTor2DMu_MuSplit>());

    ChargeDensityTokamAxi const compute_rhs(
            MPI_COMM_WORLD,
            transpose_tor2D_mu,
            get_const_field(coeff_intdvpar_trapezoid),
            get_const_field(coeff_intdmu_trapezoid[idx_range_mu_musplit]),
            get_const_field(magnetconfig_data.density_init_sptor2D),
            get_const_field(magnetconfig_data.temperature_init_sptor2D),
            get_const_field(magnetconfig_data.Upar_init_sptor2D),
            Bstars_op,
            gyroaverage_ptr);

    timers_init.log("QN equation/solver_rhs", wtime_substep);

    //--> Initialisation of the FKE Poisson solver
    FKEQNSolverTokamAxi qn_solver(*poisson_solver, compute_rhs, gradient_gyro);

    timers_init.log("QN equation", wtime_step);

    //----------------------------------------------
    //--> Initialisation of the fluid moments
    //----------------------------------------------
    DFieldMemV2D const quadrature_coeffs_alloc(
            trapezoid_quadrature_coefficients<Kokkos::DefaultExecutionSpace>(idxrange_glob_v2d));
    Quadrature<IdxRangeV2D, IdxRangeSpTor2DV2D> const integrate_v2d(
            get_const_field(quadrature_coeffs_alloc));
    FluidMoments<BstarOp, IdxRangeSpTor2DV2D> fluid_moments_op(integrate_v2d, Bstars_op);

    timers_init.log("Fluid moments", wtime_step);

    //----------------------------------------------
    //--> Initialisation of the fluxes
    //----------------------------------------------
    AdvecFieldTor2Dsplit advection_field_tor2dsplit(
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian,
            get_const_field(mapping_data.jacobian),
            get_const_field(magnetconfig_data.B_contra),
            get_const_field(magnetconfig_data.curlB_perp_contra),
            get_const_field(magnetconfig_data.B_norm),
            get_const_field(magnetconfig_data.gradB_cov),
            Bstars_op);
    Fluxes<BstarOp, AdvecFieldTor2Dsplit, IdxRangeSpTor2DV2D>
            fluxes_op(integrate_v2d, Bstars_op, advection_field_tor2dsplit);

    timers_init.log("Fluxes", wtime_step);

    //----------------------------------------------
    // Initialisation of the diagnostics
    //----------------------------------------------
    Diagnostics diagnostics(
            fluid_moments_op,
            fluxes_op,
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
    PredCorrTokamAxi predictor_corrector(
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
