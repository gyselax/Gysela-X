// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>

#include <ddc/ddc.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "bsl_advection_1d.hpp"
#include "collision_configuration.hpp"
#include "collision_operator.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "discrete_to_cartesian.hpp"
#include "euler.hpp"
#include "geometry.hpp"
#include "input.hpp"
#include "inputdefault_tokamaxi.yaml.hpp"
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

    //VG////----------------------------------------------
    //VG//// Initialisation of the splines operators
    //VG////----------------------------------------------
    //VG//// Create splines operators in (rho,theta) direction for metric tensor construction
    //VG//// --> Create extrapolation rules
    //VG//ddc::ConstantExtrapolationRule<Tor1, Tor2> extrapolation_tor1_min(
    //VG//        ddc::coordinate(idxrange_glob_tor1.front()));
    //VG//ddc::ConstantExtrapolationRule<Tor1, Tor2> extrapolation_tor1_max(
    //VG//        ddc::coordinate(idxrange_glob_tor1.back()));
    //VG//ddc::PeriodicExtrapolationRule<Tor2> extrapolation_tor2;
    //VG//// --> Create builder and evaluator
    //VG//IdxRangeTor1Tor2 const idxrange_glob_tor1tor2(idxrange_glob_tor1, idxrange_glob_tor2);
    //VG//SplineTor1Tor2Builder const spline_builder_tor1tor2(idxrange_glob_tor1tor2);
    //VG//SplineTor1Tor2Evaluator spline_evaluator_tor1tor2(
    //VG//        extrapolation_tor1_min,
    //VG//        extrapolation_tor1_max,
    //VG//        extrapolation_tor2,
    //VG//        extrapolation_tor2);

    //VG//// Create splines operators in (rho,theta) direction batched over all other directions
    //VG//// --> Create extrapolation rules
    //VG//// --> Create builder and evaluator
    //VG//SplineTor2Tor1BuilderBatched spline_builder_tor2tor1batched(idxrange_spv2Dtor2D_v2Dsplit);
    //VG//SplineTor2Tor1EvaluatorBatched spline_evaluator_tor2tor1batched(
    //VG//        extrapolation_tor2,
    //VG//        extrapolation_tor2,
    //VG//        extrapolation_tor1_min,
    //VG//        extrapolation_tor1_max);

    //VG//// Create splines operators in vpar direction batched over all other directions
    //VG//// --> Create extrapolation rules
    //VG//ddc::ConstantExtrapolationRule<Vpar> extrapol_vpar_min(
    //VG//        ddc::coordinate(idxrange_glob_vpar.front()));
    //VG//ddc::ConstantExtrapolationRule<Vpar> extrapol_vpar_max(
    //VG//        ddc::coordinate(idxrange_glob_vpar.back()));
    //VG//// --> Create builder and evaluator
    //VG//SplineVparBatchedBuilder spline_builder_vpar(idxrange_sptor2Dv2D_tor2Dsplit);
    //VG//SplineVparBatchedEvaluator spline_eval_vpar(extrapol_vpar_min, extrapol_vpar_max);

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
    //VG//expose_mesh_to_pdi(
    //VG//        "breakpoints_vpar",
    //VG//        ddc::discrete_space<BSplinesVpar>().break_point_domain());
    //VG//expose_mesh_to_pdi("grid_vpar", idxrange_glob_vpar);
    //VG//expose_mesh_to_pdi("breakpoints_mu", ddc::discrete_space<BSplinesMu>().break_point_domain());
    //VG//expose_mesh_to_pdi("grid_mu", idxrange_glob_mu);

    //VG////----------------------------------------------
    //VG//// - Read magnetic configuration
    //VG//// -- Read R_matrix and Z_matrix
    //VG//// -- Read normB_matrix
    //VG////----------------------------------------------
    //VG//DFieldMemTor2D_host R_matrix_host(idxrange_glob_tor2D);
    //VG//DFieldMemTor2D_host Z_matrix_host(idxrange_glob_tor2D);
    //VG//DFieldMemTor2D_host normB_matrix_host(idxrange_glob_tor2D);
    //VG//DFieldMemTor1_host safety_factor_host(idxrange_glob_tor1);
    //VG//DFieldMemTor1_host dPsidr_host(idxrange_glob_tor1);
    //VG//DFieldMemTor1_host current_host(idxrange_glob_tor1);
    //VG//ddc::PdiEvent("read_magnetic_config")
    //VG//        .with("R_matrix", R_matrix_host)
    //VG//        .with("Z_matrix", Z_matrix_host)
    //VG//        .with("normB_matrix", normB_matrix_host)
    //VG//        .with("safety_factor", safety_factor_host)
    //VG//        .with("dPsidr", dPsidr_host)
    //VG//        .with("current", current_host);
    //VG//auto R_matrix = ddc::
    //VG//        create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(R_matrix_host));
    //VG//auto Z_matrix = ddc::
    //VG//        create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(Z_matrix_host));
    //VG//DFieldMemTor1Tor2 R_matrix_tor1tor2_alloc(idxrange_glob_tor1tor2);
    //VG//DFieldTor1Tor2 R_matrix_tor1tor2 = get_field(R_matrix_tor1tor2_alloc);
    //VG//transpose_layout(Kokkos::DefaultExecutionSpace(), R_matrix_tor1tor2, get_const_field(R_matrix));
    //VG//DFieldMemTor1Tor2 Z_matrix_tor1tor2_alloc(idxrange_glob_tor1tor2);
    //VG//DFieldTor1Tor2 Z_matrix_tor1tor2 = get_field(Z_matrix_tor1tor2_alloc);
    //VG//transpose_layout(Kokkos::DefaultExecutionSpace(), Z_matrix_tor1tor2, get_const_field(Z_matrix));

    //VG////------------------------------------------------------
    //VG//// Definition of the mapping
    //VG////------------------------------------------------------
    //VG//using Mapping = DiscreteToCartesian<R, Z, SplineTor1Tor2Evaluator, Tor1, Tor2>;

    //VG//SplineTor1Tor2Mem spline_R_alloc(get_spline_idx_range(spline_builder_tor1tor2));
    //VG//SplineTor1Tor2Mem spline_Z_alloc(get_spline_idx_range(spline_builder_tor1tor2));
    //VG//SplineTor1Tor2 spline_R = get_field(spline_R_alloc);
    //VG//SplineTor1Tor2 spline_Z = get_field(spline_Z_alloc);
    //VG//spline_builder_tor1tor2(spline_R, get_const_field(R_matrix_tor1tor2));
    //VG//spline_builder_tor1tor2(spline_Z, get_const_field(Z_matrix_tor1tor2));
    //VG//IdxRangeTor1 idx_range_tor1_centre(idxrange_glob_tor1.front(), IdxStepTor1(1));
    //VG//IdxRangeTor1Tor2 idx_range_glob_singular_point(idx_range_tor1_centre, idxrange_glob_tor2);
    //VG//const Mapping
    //VG//        mapping(get_const_field(spline_R),
    //VG//                get_const_field(spline_Z),
    //VG//                spline_evaluator_tor1tor2,
    //VG//                idx_range_glob_singular_point);

    //VG////----------------------------------------------
    //VG//// - Read poloidal cross-section of the 3 moments: density, temperature and Upar
    //VG////----------------------------------------------
    //VG//DFieldMemSpTor2D_host density_torCS_host(idxrange_glob_sptor2D);
    //VG//DFieldMemSpTor2D_host temperature_torCS_host(idxrange_glob_sptor2D);
    //VG//DFieldMemSpTor2D_host Upar_torCS_host(idxrange_glob_sptor2D);
    //VG//ddc::PdiEvent("read_profiles")
    //VG//        .with("densityTorCS", density_torCS_host)
    //VG//        .with("temperatureTorCS", temperature_torCS_host)
    //VG//        .with("UparTorCS", Upar_torCS_host);

    //VG////----------------------------------------------
    //VG//// - Read the distribution function (sp, tor2, tor1, vpar, mu)
    //VG//// [TODO] Add the checking of the size of all dimensions in pdi_out.yml.hpp)
    //VG////----------------------------------------------
    //VG//DFieldMemSpTor2DV2D_host fdistribu_sptor2Dv2D_tor2Dsplit_host(idxrange_sptor2Dv2D_tor2Dsplit);
    //VG//PDI_expose_idx_range(idxrange_sptor2Dv2D_tor2Dsplit, "local_fdistribu");
    //VG//double time_saved;
    //VG//ddc::PdiEvent("read_fdistribu")
    //VG//        .with("time_saved", time_saved)
    //VG//        .with("fdistribu", fdistribu_sptor2Dv2D_tor2Dsplit_host);

    //VG//steady_clock::time_point const end_read = steady_clock::now();
    //VG//double const time_read = std::chrono::duration<double>(end_read - start_read).count();

    //VG////------------------------------------------------------
    //VG//// Initialisation of the distribution function layouts
    //VG////------------------------------------------------------
    //VG//steady_clock::time_point const start_init = steady_clock::now();
    //VG//// fdistribu on the Tor2DDistributed layout
    //VG//auto fdistribu_sptor2Dv2D_tor2Dsplit_alloc = ddc::create_mirror_view_and_copy(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        get_field(fdistribu_sptor2Dv2D_tor2Dsplit_host));
    //VG//DFieldSpTor2DV2D fdistribu_sptor2Dv2D_tor2Dsplit
    //VG//        = get_field(fdistribu_sptor2Dv2D_tor2Dsplit_alloc);

    //VG//// uninitialised allfdistribu on the V2DDistributed layout
    //VG//DFieldMemSpV2DTor2D fdistribu_spv2Dtor2D_v2Dsplit_alloc(idxrange_spv2Dtor2D_v2Dsplit);
    //VG//DFieldSpV2DTor2D fdistribu_spv2Dtor2D_v2Dsplit = get_field(fdistribu_spv2Dtor2D_v2Dsplit_alloc);

    //VG////---------------------------------------------
    //VG//// Initialisation of the advection operators
    //VG////----------------------------------------------
    //VG//// Create a timestepper to calculate the foot of the characteristics in the advection
    //VG//Euler<FieldMemVpar<CoordVpar>, DFieldMemVpar> characteristic_timestepper(idxrange_glob_vpar);

    //VG//// Create a builder and evaluator for splines in the vpar direction without a batch direction
    //VG////  This is used for the null advection field which only depends on the vpar direction
    //VG//SplineVparBuilder spline_builder_adv_field_vpar(idxrange_glob_vpar);
    //VG//SplineVparEvaluator spline_eval_adv_field_vpar(extrapol_vpar_min, extrapol_vpar_max);

    //VG//// Uninitialised advection field A(vpar)
    //VG//DFieldMemVpar null_advection_field_alloc(idxrange_glob_vpar);
    //VG//DFieldVpar null_advection_field(get_field(null_advection_field_alloc));
    //VG//DFieldMem<IdxRange<ddc::Deriv<Vpar>>> null_advection_field_deriv_vpar_min_alloc(
    //VG//        spline_builder_adv_field_vpar.batched_derivs_xmin_domain());
    //VG//DFieldMem<IdxRange<ddc::Deriv<Vpar>>> null_advection_field_deriv_vpar_max_alloc(
    //VG//        spline_builder_adv_field_vpar.batched_derivs_xmax_domain());
    //VG//DField<IdxRange<ddc::Deriv<Vpar>>> null_advection_field_deriv_vpar_min(
    //VG//        null_advection_field_deriv_vpar_min_alloc);
    //VG//DField<IdxRange<ddc::Deriv<Vpar>>> null_advection_field_deriv_vpar_max(
    //VG//        null_advection_field_deriv_vpar_max_alloc);
    //VG//// initialise the advection field A(vpar) = 0.0
    //VG//ddc::parallel_for_each(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        idxrange_glob_vpar,
    //VG//        KOKKOS_LAMBDA(IdxVpar idx) { null_advection_field(idx) = 0.0; });
    //VG//// initialise the derivative of the advection field dA(vpar) = 0.0 at the boundaries
    //VG//ddc::parallel_for_each(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        get_idx_range(null_advection_field_deriv_vpar_min),
    //VG//        KOKKOS_LAMBDA(Idx<ddc::Deriv<Vpar>> idx) {
    //VG//            null_advection_field_deriv_vpar_min(idx) = 0.0;
    //VG//        });
    //VG//ddc::parallel_for_each(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        get_idx_range(null_advection_field_deriv_vpar_max),
    //VG//        KOKKOS_LAMBDA(Idx<ddc::Deriv<Vpar>> idx) {
    //VG//            null_advection_field_deriv_vpar_max(idx) = 0.0;
    //VG//        });

    //VG//// Create a vpar advection operator
    //VG//// --> Create a spline interpolator in vpar direction
    //VG//// [TODO] Delete this unuseful interpolator (must be done in gyselalibxx)
    //VG////        Must be replaced by spline_builder_vpar, spline_eval_vpar
    //VG//PreallocatableSplineInterpolator const
    //VG//        spline_interpolator_vpar(spline_builder_vpar, spline_eval_vpar);
    //VG//AdvectionVpar vpar_advection(
    //VG//        spline_interpolator_vpar,
    //VG//        spline_builder_adv_field_vpar,
    //VG//        spline_eval_adv_field_vpar,
    //VG//        characteristic_timestepper);

    //VG////----------------------------------------------
    //VG//// Initialisation of the collision operator
    //VG////----------------------------------------------
    //VG//// Create and initialise a collision operator
    //VG//int const Ntor1 = idxrange_glob_tor1.size();
    //VG//IdxTor1 idx_glob_tor1(int(Ntor1 * rhopeak));
    //VG//double const rpeak = ddc::coordinate(idx_glob_tor1);
    //VG//double const q_rpeak = safety_factor_host(idx_glob_tor1);
    //VG//double const R0 = R_matrix_host(idxrange_glob_tor1.front(), idxrange_glob_tor2.front());
    //VG//IdxRangeTor1 idxrange_tor1split(idxrange_sptor2Dv2D_tor2Dsplit);

    //VG//DFieldMemVpar const coeff_intdvpar(
    //VG//        neumann_spline_quadrature_coefficients<
    //VG//                Kokkos::DefaultExecutionSpace>(idxrange_glob_vpar, spline_builder_vpar));
    //VG//DFieldMemMu const coeff_intdmu(
    //VG//        simpson_trapezoid_quadrature_coefficients_1d<
    //VG//                Kokkos::DefaultExecutionSpace>(idxrange_glob_mu, Extremity::BACK));
    //VG//// --> Initialisation of the magnetic configuration: B norm and Bstar_s
    //VG//IdxRangeTor2D idxrange_tor2Dsplit(idxrange_sptor2Dv2D_tor2Dsplit);
    //VG//DFieldMemTor2D B_norm_alloc(idxrange_tor2Dsplit);
    //VG//DFieldTor2D B_norm(get_field(B_norm_alloc));
    //VG//ddc::parallel_deepcopy(B_norm, normB_matrix_host[idxrange_tor2Dsplit]);
    //VG//// [TODO]: Bstar_s is forced equal to B but in the future
    //VG////         Bstar_s should be an input variable of the constructor
    //VG//IdxRangeSpTor2DVpar idxrange_Bstar(idxrange_sptor2Dv2D_tor2Dsplit);
    //VG//DFieldMemSpTor2DVpar Bstar_s_alloc(idxrange_Bstar);
    //VG//DFieldSpTor2DVpar Bstar_s(get_field(Bstar_s_alloc));
    //VG//ddc::parallel_for_each(
    //VG//        Kokkos::DefaultExecutionSpace(),
    //VG//        idxrange_Bstar,
    //VG//        KOKKOS_LAMBDA(IdxSpTor2DVpar const idx_Bstar) {
    //VG//            IdxTor2D idx_tor2Dsplit(idx_Bstar);
    //VG//            Bstar_s(idx_Bstar) = B_norm(idx_tor2Dsplit);
    //VG//        });

    //VG//CollisionConfiguration const collision_configuration(
    //VG//        conf_gyselax,
    //VG//        idxrange_sptor2Dv2D_tor2Dsplit,
    //VG//        get_const_field(coeff_intdmu),
    //VG//        get_const_field(coeff_intdvpar),
    //VG//        get_const_field(B_norm),
    //VG//        get_const_field(Bstar_s),
    //VG//        rpeak,
    //VG//        q_rpeak,
    //VG//        R0);

    //VG//CollisionOperator collision_operator(collision_configuration);


    //VG//steady_clock::time_point const end_init = steady_clock::now();
    //VG//double const time_init = std::chrono::duration<double>(end_init - start_init).count();

    //VG////----------------------------------------------
    //VG//// Algorithm
    //VG////----------------------------------------------
    //VG//// ---> Algorithm time loop
    //VG//long int iter_globsimu(0); // [TODO] Read this value from HDF5 file
    //VG//double time_globsimu(0.0); // [TODO] Read this value from HDF5 file
    //VG//ddc::expose_to_pdi("iter_start", iter_globsimu);

    //VG//steady_clock::time_point const start_algo = steady_clock::now();

    //VG//int iter_run = 0;
    //VG//for (; iter_run < nbiter; ++iter_run) {
    //VG//    cout << "iter_run = " << iter_run << " ; time_simu = " << time_globsimu << endl;

    //VG//    // Advection in vpar direction on dt/0.5
    //VG//    // [TODO] Replace the null advection by the good one
    //VG//    vpar_advection(
    //VG//            fdistribu_sptor2Dv2D_tor2Dsplit,
    //VG//            null_advection_field,
    //VG//            0.5 * deltat,
    //VG//            get_const_field(null_advection_field_deriv_vpar_min),
    //VG//            get_const_field(null_advection_field_deriv_vpar_max));

    //VG//    // Get the values of allfdistribu on the V2DDistributed layout
    //VG//    transpose(
    //VG//            Kokkos::DefaultExecutionSpace(),
    //VG//            fdistribu_spv2Dtor2D_v2Dsplit,
    //VG//            get_const_field(fdistribu_sptor2Dv2D_tor2Dsplit));

    //VG//    // [TODO] Advection in (r,theta) direction on dt

    //VG//    // Get the values of allfdistribu on the Tor2DDistributed layout
    //VG//    transpose(
    //VG//            Kokkos::DefaultExecutionSpace(),
    //VG//            fdistribu_sptor2Dv2D_tor2Dsplit,
    //VG//            get_const_field(fdistribu_spv2Dtor2D_v2Dsplit));

    //VG//    // Collision operator on dt
    //VG//    collision_operator(fdistribu_sptor2Dv2D_tor2Dsplit, deltat);

    //VG//    // Advection in vpar direction on dt/0.5
    //VG//    // [TODO] Replace the null advection by the good one
    //VG//    vpar_advection(
    //VG//            fdistribu_sptor2Dv2D_tor2Dsplit,
    //VG//            null_advection_field,
    //VG//            0.5 * deltat,
    //VG//            get_const_field(null_advection_field_deriv_vpar_min),
    //VG//            get_const_field(null_advection_field_deriv_vpar_max));

    //VG//    // [TODO] Compute the three fluid moments

    //VG//    time_globsimu = time_globsimu + deltat;
    //VG//    iter_globsimu = iter_globsimu + 1;
    //VG//}

    //VG//steady_clock::time_point const end_algo = steady_clock::now();
    //VG//double const time_algo = std::chrono::duration<double>(end_algo - start_algo).count();

    //VG////----------------------------------------------
    //VG//// Save the HDF5 restart file write_restart_filename
    //VG////----------------------------------------------
    //VG//steady_clock::time_point const start_write = steady_clock::now();
    //VG//ddc::parallel_deepcopy(fdistribu_sptor2Dv2D_tor2Dsplit_host, fdistribu_sptor2Dv2D_tor2Dsplit);
    //VG//ddc::PdiEvent("write_restart")
    //VG//        .with("iter_saved", iter_globsimu)
    //VG//        .with("time_saved", time_globsimu)
    //VG//        .with("densityTorCS", density_torCS_host)
    //VG//        .with("temperatureTorCS", temperature_torCS_host)
    //VG//        .with("UparTorCS", Upar_torCS_host)
    //VG//        .with("fdistribu", fdistribu_sptor2Dv2D_tor2Dsplit_host);
    //VG//steady_clock::time_point const end_write = steady_clock::now();
    //VG//double const time_write = std::chrono::duration<double>(end_write - start_write).count();

    //VG//std::cout << " - Reading time : " << time_read << "s\n";
    //VG//std::cout << " - Initialisation time : " << time_init << "s\n";
    //VG//std::cout << " - Algorithm time : " << time_algo << "s\n";
    //VG//std::cout << " - Writing time : " << time_write << "s\n";

    PDI_finalize();

    MPI_Finalize();

    PC_tree_destroy(&conf_pdi);

    PC_tree_destroy(&conf_gyselax);

    return EXIT_SUCCESS;
}
