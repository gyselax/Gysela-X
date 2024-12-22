// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>

#include <ddc/ddc.hpp>

#include <sll/mapping/discrete_to_cartesian.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "CollisionSpVparMu.hpp"
#include "bsl_advection_1d.hpp"
#include "collisioninfo_radial.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "euler.hpp"
#include "geometry.hpp"
#include "input.hpp"
#include "inputdefault_tokamaxi.yaml.hpp"
#include "magnetic_configuration.hpp"
#include "mpitransposealltoall.hpp"
#include "neumann_spline_quadrature.hpp"
#include "non_uniform_interpolation_points.hpp"
#include "output.hpp"
#include "paraconfpp.hpp"
#include "pdi_out.yml.hpp"
#include "simpson_quadrature.hpp"
#include "species_info.hpp"
#include "species_init.hpp"
#include "spline_interpolator.hpp"
#include "transpose.hpp"

using std::cerr;
using std::cout;
using std::endl;
using std::chrono::steady_clock;

// Define aliases for operators
using AdvectionVpar = BslAdvection1D<
        GridVpar,
        IdxRangeVpar,
        IdxRangeSpTor2DV2D,
        SplineVparBuilder,
        SplineVparEvaluator>;

int main(int argc, char** argv)
{
    long int iter_start;
    PC_tree_t conf_gyselax;
    parse_executable_arguments(conf_gyselax, iter_start, argc, argv, params_yaml);
    PC_tree_t conf_pdi = PC_parse_string(PDI_CFG);
    PC_errhandler(PC_NULL_HANDLER);

    Kokkos::ScopeGuard scope(argc, argv);
    ddc::ScopeGuard ddc_scope(argc, argv);
    MPI_Init(&argc, &argv);
    PDI_init(conf_pdi);

    ddc::expose_to_pdi("iter_start", iter_start);

    //----------------------------------------------
    // Extract information from the YAML file
    //----------------------------------------------
    //  - Input and output file names info
    std::string readRestartFileName(PCpp_string(conf_gyselax, ".InputFileNames.read_restart"));
    cout << "Input read restart: " << readRestartFileName << endl;
    std::string writeRestartFileName(PCpp_string(conf_gyselax, ".InputFileNames.write_restart"));
    cout << "Input write restart: " << writeRestartFileName << endl;
    int64_t read_restart_filename_size = readRestartFileName.size();
    int64_t write_restart_filename_size = writeRestartFileName.size();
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

    // - Collisions Info
    std::int8_t const collisions_interspecies = PCpp_bool(conf_gyselax, ".Collisions.interspecies");
    double const nustar0_rpeak = PCpp_double(conf_gyselax, ".Collisions.nustar0_rpeak");
    double const rhopeak = PCpp_double(conf_gyselax, ".Collisions.rhopeak");

    // - Algorithm Info
    double const deltat = PCpp_double(conf_gyselax, ".Algorithm.deltat");
    int const nbiter = static_cast<int>(PCpp_int(conf_gyselax, ".Algorithm.nbiter"));

    // - Output info
    double const time_diag = PCpp_double(conf_gyselax, ".Output.time_diag");
    int const nbstep_diag = int(time_diag / deltat);
    ddc::expose_to_pdi("nbstep_diag", nbstep_diag);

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
    IdxRangeSpTor2DV2D const idxrange_glob_sptor2Dv2D(
            idxrange_glob_kinsp,
            idxrange_glob_tor2,
            idxrange_glob_tor1,
            idxrange_glob_vpar,
            idxrange_glob_mu);
    IdxRangeTor2D const idxrange_glob_tor2D(idxrange_glob_tor1, idxrange_glob_tor2);
    IdxRangeSpTor2D const
            idxrange_glob_sptor2D(idxrange_glob_kinsp, idxrange_glob_tor1, idxrange_glob_tor2);

    MPITransposeAllToAll<Tor2DSplit, V2DSplit> transpose(idxrange_glob_sptor2Dv2D, MPI_COMM_WORLD);
    IdxRangeSpTor2DV2D idxrange_sptor2Dv2D_tor2Dsplit(transpose.get_local_idx_range<Tor2DSplit>());
    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit(transpose.get_local_idx_range<V2DSplit>());

    //----------------------------------------------
    // Initialisation of the splines operators
    //----------------------------------------------
    // Create splines operators in (rho,theta) direction for metric tensor construction
    // --> Create extrapolation rules
    ddc::ConstantExtrapolationRule<Tor1, Tor2> extrapolation_tor1_min(
            ddc::coordinate(idxrange_glob_tor1.front()));
    ddc::ConstantExtrapolationRule<Tor1, Tor2> extrapolation_tor1_max(
            ddc::coordinate(idxrange_glob_tor1.back()));
    ddc::PeriodicExtrapolationRule<Tor2> extrapolation_tor2;
    // --> Create builder and evaluator
    IdxRangeTor1Tor2 idxrange_glob_tor1tor2(idxrange_glob_tor1, idxrange_glob_tor2);
    SplineTor1Tor2Builder const spline_builder_tor1tor2(idxrange_glob_tor1tor2);
    SplineTor1Tor2Evaluator spline_evaluator_tor1tor2(
            extrapolation_tor1_min,
            extrapolation_tor1_max,
            extrapolation_tor2,
            extrapolation_tor2);

    // Create splines operators in (rho,theta) direction batched over all other directions
    // --> Create extrapolation rules
    // --> Create builder and evaluator
    SplineTor2Tor1BuilderBatched spline_builder_tor2tor1batched(idxrange_spv2Dtor2D_v2Dsplit);
    SplineTor2Tor1EvaluatorBatched spline_evaluator_tor2tor1batched(
            extrapolation_tor2,
            extrapolation_tor2,
            extrapolation_tor1_min,
            extrapolation_tor1_max);

    // Create splines operators in vpar direction batched over all other directions
    // --> Create extrapolation rules
    ddc::ConstantExtrapolationRule<Vpar> extrapol_vpar_min(
            ddc::coordinate(idxrange_glob_vpar.front()));
    ddc::ConstantExtrapolationRule<Vpar> extrapol_vpar_max(
            ddc::coordinate(idxrange_glob_vpar.back()));
    // --> Create builder and evaluator
    SplineVparBatchedBuilder spline_builder_vpar(idxrange_sptor2Dv2D_tor2Dsplit);
    SplineVparBatchedEvaluator spline_eval_vpar(extrapol_vpar_min, extrapol_vpar_max);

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

    //----------------------------------------------
    // - Read magnetic configuration
    // -- Read R_matrix and Z_matrix
    // -- Read normB_matrix
    //----------------------------------------------
    DFieldMemTor2D_host R_matrix_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host Z_matrix_host(idxrange_glob_tor2D);
    DFieldMemTor2D_host normB_matrix_host(idxrange_glob_tor2D);
    DFieldMemTor1_host safety_factor_host(idxrange_glob_tor1);
    DFieldMemTor1_host dPsidr_host(idxrange_glob_tor1);
    DFieldMemTor1_host current_host(idxrange_glob_tor1);
    ddc::PdiEvent("read_magnetic_config")
            .with("R_matrix", R_matrix_host)
            .with("Z_matrix", Z_matrix_host)
            .with("normB_matrix", normB_matrix_host)
            .with("safety_factor", safety_factor_host)
            .with("dPsidr", dPsidr_host)
            .with("current", current_host);
    auto R_matrix = ddc::
            create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(R_matrix_host));
    auto Z_matrix = ddc::
            create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(Z_matrix_host));
    DFieldMemTor1Tor2 R_matrix_tor1tor2_alloc(idxrange_glob_tor1tor2);
    DFieldTor1Tor2 R_matrix_tor1tor2 = get_field(R_matrix_tor1tor2_alloc);
    transpose_layout(Kokkos::DefaultExecutionSpace(), R_matrix_tor1tor2, get_const_field(R_matrix));
    DFieldMemTor1Tor2 Z_matrix_tor1tor2_alloc(idxrange_glob_tor1tor2);
    DFieldTor1Tor2 Z_matrix_tor1tor2 = get_field(Z_matrix_tor1tor2_alloc);
    transpose_layout(Kokkos::DefaultExecutionSpace(), Z_matrix_tor1tor2, get_const_field(Z_matrix));

    //------------------------------------------------------
    // Definition of the mapping
    //------------------------------------------------------
    using Mapping = DiscreteToCartesian<R, Z, SplineTor1Tor2Evaluator, Tor1, Tor2>;

    SplineTor1Tor2Mem spline_R_alloc(get_spline_idx_range(spline_builder_tor1tor2));
    SplineTor1Tor2Mem spline_Z_alloc(get_spline_idx_range(spline_builder_tor1tor2));
    SplineTor1Tor2 spline_R = get_field(spline_R_alloc);
    SplineTor1Tor2 spline_Z = get_field(spline_Z_alloc);
    spline_builder_tor1tor2(spline_R, get_const_field(R_matrix_tor1tor2));
    spline_builder_tor1tor2(spline_Z, get_const_field(Z_matrix_tor1tor2));
    IdxRangeTor1 idx_range_tor1_centre(idxrange_glob_tor1.front(), IdxStepTor1(1));
    IdxRangeTor1Tor2 idx_range_glob_singular_point(idx_range_tor1_centre, idxrange_glob_tor2);
    const Mapping
            mapping(get_const_field(spline_R),
                    get_const_field(spline_Z),
                    spline_evaluator_tor1tor2,
                    idx_range_glob_singular_point);

    //----------------------------------------------
    // - Read poloidal cross-section of the 3 moments: density, temperature and Upar
    //----------------------------------------------
    DFieldMemSpTor2D_host density_torCS_host(idxrange_glob_sptor2D);
    DFieldMemSpTor2D_host temperature_torCS_host(idxrange_glob_sptor2D);
    DFieldMemSpTor2D_host Upar_torCS_host(idxrange_glob_sptor2D);
    ddc::PdiEvent("read_profiles")
            .with("densityTorCS", density_torCS_host)
            .with("temperatureTorCS", temperature_torCS_host)
            .with("UparTorCS", Upar_torCS_host);

    //----------------------------------------------
    // - Read the distribution function (sp, tor2, tor1, vpar, mu)
    // [TODO] Add the checking of the size of all dimensions in pdi_out.yml.hpp)
    //----------------------------------------------
    DFieldMemSpTor2DV2D_host fdistribu_sptor2Dv2D_tor2Dsplit_host(idxrange_sptor2Dv2D_tor2Dsplit);
    PDI_expose_idx_range(idxrange_sptor2Dv2D_tor2Dsplit, "local_fdistribu");
    double time_saved;
    ddc::PdiEvent("read_fdistribu")
            .with("time_saved", time_saved)
            .and_with("fdistribu", fdistribu_sptor2Dv2D_tor2Dsplit_host);

    steady_clock::time_point const end_read = steady_clock::now();
    double const time_read = std::chrono::duration<double>(end_read - start_read).count();

    //------------------------------------------------------
    // Initialisation of the distribution function layouts
    //------------------------------------------------------
    steady_clock::time_point const start_init = steady_clock::now();
    // fdistribu on the Tor2DDistributed layout
    auto fdistribu_sptor2Dv2D_tor2Dsplit_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(fdistribu_sptor2Dv2D_tor2Dsplit_host));
    DFieldSpTor2DV2D fdistribu_sptor2Dv2D_tor2Dsplit
            = get_field(fdistribu_sptor2Dv2D_tor2Dsplit_alloc);

    // uninitialised allfdistribu on the V2DDistributed layout
    DFieldMemSpV2DTor2D fdistribu_spv2Dtor2D_v2Dsplit_alloc(idxrange_spv2Dtor2D_v2Dsplit);
    DFieldSpV2DTor2D fdistribu_spv2Dtor2D_v2Dsplit = get_field(fdistribu_spv2Dtor2D_v2Dsplit_alloc);

    //---------------------------------------------
    // Initialisation of the advection operators
    //----------------------------------------------
    // Create a timestepper to calculate the foot of the characteristics in the advection
    Euler<FieldMemVpar<CoordVpar>, DFieldMemVpar> characteristic_timestepper(idxrange_glob_vpar);

    // Create a builder and evaluator for splines in the vpar direction without a batch direction
    //  This is used for the null advection field which only depends on the vpar direction
    SplineVparBuilder spline_builder_adv_field_vpar(idxrange_glob_vpar);
    SplineVparEvaluator spline_eval_adv_field_vpar(extrapol_vpar_min, extrapol_vpar_max);

    // Uninitialised advection field A(vpar)
    DFieldMemVpar null_advection_field_alloc(idxrange_glob_vpar);
    DFieldVpar null_advection_field(get_field(null_advection_field_alloc));
    DFieldMem<IdxRange<ddc::Deriv<Vpar>>> null_advection_field_deriv_vpar_min_alloc(
            spline_builder_adv_field_vpar.batched_derivs_xmin_domain());
    DFieldMem<IdxRange<ddc::Deriv<Vpar>>> null_advection_field_deriv_vpar_max_alloc(
            spline_builder_adv_field_vpar.batched_derivs_xmax_domain());
    DField<IdxRange<ddc::Deriv<Vpar>>> null_advection_field_deriv_vpar_min(
            null_advection_field_deriv_vpar_min_alloc);
    DField<IdxRange<ddc::Deriv<Vpar>>> null_advection_field_deriv_vpar_max(
            null_advection_field_deriv_vpar_max_alloc);
    // initialise the advection field A(vpar) = 0.0
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_glob_vpar,
            KOKKOS_LAMBDA(IdxVpar idx) { null_advection_field(idx) = 0.0; });
    // initialise the derivative of the advection field dA(vpar) = 0.0 at the boundaries
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            get_idx_range(null_advection_field_deriv_vpar_min),
            KOKKOS_LAMBDA(Idx<ddc::Deriv<Vpar>> idx) {
                null_advection_field_deriv_vpar_min(idx) = 0.0;
            });
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            get_idx_range(null_advection_field_deriv_vpar_max),
            KOKKOS_LAMBDA(Idx<ddc::Deriv<Vpar>> idx) {
                null_advection_field_deriv_vpar_max(idx) = 0.0;
            });

    // Create a vpar advection operator
    // --> Create a spline interpolator in vpar direction
    // [TODO] Delete this unuseful interpolator (must be done in gyselalibxx)
    //        Must be replaced by spline_builder_vpar, spline_eval_vpar
    PreallocatableSplineInterpolator const
            spline_interpolator_vpar(spline_builder_vpar, spline_eval_vpar);
    AdvectionVpar vpar_advection(
            spline_interpolator_vpar,
            spline_builder_adv_field_vpar,
            spline_eval_adv_field_vpar,
            characteristic_timestepper);

    //----------------------------------------------
    // Initialisation of the collision operator
    //----------------------------------------------
    // Create and initialise a collision operator
    int const Ntor1 = idxrange_glob_tor1.size();
    IdxTor1 idx_glob_tor1(int(Ntor1 * rhopeak));
    double const rpeak = ddc::coordinate(idx_glob_tor1);
    double const q_rpeak = safety_factor_host(idx_glob_tor1);
    double const R0 = R_matrix_host(idxrange_glob_tor1.front(), idxrange_glob_tor2.front());
    IdxRangeTor1 idxrange_tor1split(idxrange_sptor2Dv2D_tor2Dsplit);
    CollisionInfoRadial<GridTor1> collision_info(
            rpeak,
            q_rpeak,
            R0,
            nustar0_rpeak,
            collisions_interspecies,
            idxrange_tor1split);

    DFieldMemVpar const coeff_intdvpar(
            neumann_spline_quadrature_coefficients<
                    Kokkos::DefaultExecutionSpace>(idxrange_glob_vpar, spline_builder_vpar));
    DFieldMemMu const coeff_intdmu(
            simpson_trapezoid_quadrature_coefficients_1d<
                    Kokkos::DefaultExecutionSpace>(idxrange_glob_mu, Extremity::BACK));
    // --> Initialisation of the magnetic configuration: B norm and Bstar_s
    IdxRangeTor2D idxrange_tor2Dsplit(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldMemTor2D B_norm_alloc(idxrange_tor2Dsplit);
    DFieldTor2D B_norm(get_field(B_norm_alloc));
    ddc::parallel_deepcopy(B_norm, normB_matrix_host[idxrange_tor2Dsplit]);
    // [TODO]: Bstar_s is forced equal to B but in the future
    //         Bstar_s should be an input variable of the constructor
    IdxRangeSpTor2DVpar idxrange_Bstar(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldMemSpTor2DVpar Bstar_s_alloc(idxrange_Bstar);
    DFieldSpTor2DVpar Bstar_s(get_field(Bstar_s_alloc));
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_Bstar,
            KOKKOS_LAMBDA(IdxSpTor2DVpar const idx_Bstar) {
                IdxTor2D idx_tor2Dsplit(idx_Bstar);
                Bstar_s(idx_Bstar) = B_norm(idx_tor2Dsplit);
            });
    CollisionSpVparMu<
            CollisionInfoRadial<GridTor1>,
            IdxRangeSpTor2DV2D,
            GridVpar,
            GridMu,
            DConstFieldTor2D>
            collision_operator(
                    collision_info,
                    idxrange_sptor2Dv2D_tor2Dsplit,
                    get_const_field(coeff_intdmu),
                    get_const_field(coeff_intdvpar),
                    get_const_field(B_norm),
                    get_const_field(Bstar_s));

    steady_clock::time_point const end_init = steady_clock::now();
    double const time_init = std::chrono::duration<double>(end_init - start_init).count();

    //----------------------------------------------
    // Algorithm
    //----------------------------------------------
    // ---> Algorithm time loop
    long int iter_globsimu(0); // [TODO] Read this value from HDF5 file
    double time_globsimu(0.0); // [TODO] Read this value from HDF5 file
    ddc::expose_to_pdi("iter_start", iter_globsimu);

    steady_clock::time_point const start_algo = steady_clock::now();

    int iter_run = 0;
    for (; iter_run < nbiter; ++iter_run) {
        cout << "iter_run = " << iter_run << " ; time_simu = " << time_globsimu << endl;

        // Advection in vpar direction on dt/0.5
        // [TODO] Replace the null advection by the good one
        vpar_advection(
                fdistribu_sptor2Dv2D_tor2Dsplit,
                null_advection_field,
                0.5 * deltat,
                get_const_field(null_advection_field_deriv_vpar_min),
                get_const_field(null_advection_field_deriv_vpar_max));

        // Get the values of allfdistribu on the V2DDistributed layout
        transpose(
                Kokkos::DefaultExecutionSpace(),
                fdistribu_spv2Dtor2D_v2Dsplit,
                get_const_field(fdistribu_sptor2Dv2D_tor2Dsplit));

        // [TODO] Advection in (r,theta) direction on dt

        // Get the values of allfdistribu on the Tor2DDistributed layout
        transpose(
                Kokkos::DefaultExecutionSpace(),
                fdistribu_sptor2Dv2D_tor2Dsplit,
                get_const_field(fdistribu_spv2Dtor2D_v2Dsplit));

        // Collision operator on dt
        collision_operator(fdistribu_sptor2Dv2D_tor2Dsplit, deltat);

        // Advection in vpar direction on dt/0.5
        // [TODO] Replace the null advection by the good one
        vpar_advection(
                fdistribu_sptor2Dv2D_tor2Dsplit,
                null_advection_field,
                0.5 * deltat,
                get_const_field(null_advection_field_deriv_vpar_min),
                get_const_field(null_advection_field_deriv_vpar_max));

        // [TODO] Compute the three fluid moments

        time_globsimu = time_globsimu + deltat;
        iter_globsimu = iter_globsimu + 1;
    }

    steady_clock::time_point const end_algo = steady_clock::now();
    double const time_algo = std::chrono::duration<double>(end_algo - start_algo).count();

    //----------------------------------------------
    // Save the HDF5 restart file write_restart_filename
    //----------------------------------------------
    steady_clock::time_point const start_write = steady_clock::now();
    ddc::parallel_deepcopy(fdistribu_sptor2Dv2D_tor2Dsplit_host, fdistribu_sptor2Dv2D_tor2Dsplit);
    ddc::PdiEvent("write_restart")
            .with("iter_saved", iter_globsimu)
            .with("time_saved", time_globsimu)
            .with("densityTorCS", density_torCS_host)
            .with("temperatureTorCS", temperature_torCS_host)
            .with("UparTorCS", Upar_torCS_host)
            .with("fdistribu", fdistribu_sptor2Dv2D_tor2Dsplit_host);
    steady_clock::time_point const end_write = steady_clock::now();
    double const time_write = std::chrono::duration<double>(end_write - start_write).count();

    std::cout << " - Reading time : " << time_read << "s\n";
    std::cout << " - Initialisation time : " << time_init << "s\n";
    std::cout << " - Algorithm time : " << time_algo << "s\n";
    std::cout << " - Writing time : " << time_write << "s\n";

    PDI_finalize();

    MPI_Finalize();

    PC_tree_destroy(&conf_pdi);

    PC_tree_destroy(&conf_gyselax);

    return EXIT_SUCCESS;
}
