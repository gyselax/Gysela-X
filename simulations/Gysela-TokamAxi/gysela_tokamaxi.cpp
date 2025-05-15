// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>

#include <ddc/ddc.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "BstarTokamAxi.hpp"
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
#include "toroidal_metric_tensor_evaluator.hpp"
#include "toroidal_to_cartesian.hpp"
#include "transpose.hpp"

using std::cerr;
using std::cout;
using std::endl;
using std::chrono::steady_clock;

// Define aliases for operators
using AdvectionVpar = BslAdvection1D<
        GridVpar,
        IdxRangeSpTor2DV2D,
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
    std::string read_input_filename(PCpp_string(conf_gyselax, ".FileNames.read_input"));
    cout << "Input file name: " << read_input_filename << endl;
    std::string write_output_filename(PCpp_string(conf_gyselax, ".FileNames.write_output"));
    cout << "Output file name: " << write_output_filename << endl;
    int64_t read_input_filename_size = read_input_filename.size();
    int64_t write_output_filename_size = write_output_filename.size();
    PDI_multi_expose(
            "ReadFileNames",
            "read_input_filename_size",
            &read_input_filename_size,
            PDI_OUT,
            "read_input_filename",
            read_input_filename.c_str(),
            PDI_OUT,
            "write_output_filename_size",
            &write_output_filename_size,
            PDI_OUT,
            "write_output_filename",
            write_output_filename.c_str(),
            PDI_OUT,
            NULL);

    // - Algorithm Info
    double const deltat = PCpp_double(conf_gyselax, ".Algorithm.deltat");
    int const nbiter = static_cast<int>(PCpp_int(conf_gyselax, ".Algorithm.nbiter"));

    // - Output info
    double const time_diag = PCpp_double(conf_gyselax, ".Output.time_diag");
    int const nbstep_diag = int(time_diag / deltat);
    ddc::expose_to_pdi("nbstep_diag", nbstep_diag);

    //----------------------------------------------
    // Read information from the HDF5 file read_input_filename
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
            idxrange_glob_tor1,
            idxrange_glob_tor2,
            idxrange_glob_vpar,
            idxrange_glob_mu);
    IdxRangeTor2D const idxrange_glob_tor2d(idxrange_glob_tor1, idxrange_glob_tor2);
    IdxRangeSpTor2D const
            idxrange_glob_sptor2d(idxrange_glob_kinsp, idxrange_glob_tor1, idxrange_glob_tor2);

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
    SplineTor2DBuilder const spline_builder_tor2d(idxrange_glob_tor2d);
    SplineTor2DEvaluator spline_evaluator_tor2d(
            extrapolation_tor1_min,
            extrapolation_tor1_max,
            extrapolation_tor2,
            extrapolation_tor2);

    // Create splines operators in vpar direction batched over all other directions
    // --> Create extrapolation rules
    ddc::ConstantExtrapolationRule<Vpar> extrapol_vpar_min(
            ddc::coordinate(idxrange_glob_vpar.front()));
    ddc::ConstantExtrapolationRule<Vpar> extrapol_vpar_max(
            ddc::coordinate(idxrange_glob_vpar.back()));
    // --> Create builder and evaluator
    SplineVparBuilder spline_builder_vpar(ddc::select<GridVpar>(idxrange_sptor2Dv2D_tor2Dsplit));
    SplineVparEvaluator spline_eval_vpar(extrapol_vpar_min, extrapol_vpar_max);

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
    // -- Read R_coord and Z_coord
    // -- Read B_norm
    //----------------------------------------------
    DFieldMemTor2D_host R_coord_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host Z_coord_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host B_norm_host(idxrange_glob_tor2d);
    DFieldMemTor1_host safety_factor_tor1_host(idxrange_glob_tor1);
    DVectorFieldMemTor2D_host<Rho,Theta,Phi> B_contra_host(idxrange_glob_tor2d);
    ddc::PdiEvent("read_magnetic_config")
            .with("R_coord", R_coord_host)
            .with("Z_coord", Z_coord_host)
            .with("B_tor1_contra", ddcHelper::get<Rho>(B_contra_host))
            .with("B_tor2_contra", ddcHelper::get<Theta>(B_contra_host))
            .with("B_tor3_contra", ddcHelper::get<Phi>(B_contra_host))
            .with("B_norm", B_norm_host)
            .with("safety_factor_tor1", safety_factor_tor1_host);
    auto R_coord = ddc::
            create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(R_coord_host));
    auto Z_coord = ddc::
            create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(Z_coord_host));
    DVectorFieldTor2D<Rho,Theta,Phi>  B_contra = ddcHelper::
            create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(B_contra_host));

    //-------------------------------------------------------------
    // Definition of the mapping and the metric tensor evaluator
    //-------------------------------------------------------------
    using Curvilinear2DToRZ = DiscreteToCartesian<R, Z, SplineTor2DEvaluator, Tor1, Tor2>;

    SplineTor2DMem spline_R_alloc(get_spline_idx_range(spline_builder_tor2d));
    SplineTor2DMem spline_Z_alloc(get_spline_idx_range(spline_builder_tor2d));
    SplineTor2D spline_R = get_field(spline_R_alloc);
    SplineTor2D spline_Z = get_field(spline_Z_alloc);
    spline_builder_tor2d(spline_R, get_const_field(R_coord));
    spline_builder_tor2d(spline_Z, get_const_field(Z_coord));
    IdxRangeTor1 idx_range_tor1_centre(idxrange_glob_tor1.front(), IdxStepTor1(1));
    IdxRangeTor2D idx_range_glob_singular_point(idx_range_tor1_centre, idxrange_glob_tor2);
    const Curvilinear2DToRZ
            mapping_2d(get_const_field(spline_R_alloc),
                    get_const_field(spline_Z_alloc),
                    spline_evaluator_tor2d,
                    idx_range_glob_singular_point);

   //VG//CombinedMapping mapping = get_toroidal_to_cartesian_mapping(mapping_2d);

    using ToroidalToCartesianMapping = ToroidalToCartesian<Curvilinear2DToRZ, Phi, X, Y>;
    ToroidalToCartesianMapping mapping(mapping_2d);
    MetricTensorEvaluator<ToroidalToCartesianMapping, Coord<Rho, Theta>> get_metric(mapping);

    //------------------------------------------------------
    // Test B norm computation
    //------------------------------------------------------
    auto B_norm_tmp = ddc::
            create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(B_norm_host));
    DFieldMemTor2D B_norm_comp_alloc(idxrange_glob_tor2d);
    DFieldTor2D B_norm_comp = get_field(B_norm_comp_alloc);
    norm(Kokkos::DefaultExecutionSpace(),
         B_norm_comp,
         get_metric,
         get_const_field(B_contra));
    double max_error = ddc::parallel_transform_reduce(
        idxrange_glob_tor2d,
        0.0,
        ddc::reducer::max<double>(),
        KOKKOS_LAMBDA(IdxTor2D const itor2d) {
            return Kokkos::fabs(B_norm_tmp(itor2d) - B_norm_comp(itor2d));
        });
    std::cout << "max_error = " << max_error << std::endl;
    
    DFieldMemTor2D_host B_norm_comp_alloc_host(idxrange_glob_tor2d);
    DFieldTor2D_host B_norm_comp_host = get_field(B_norm_comp_alloc_host);
    ddc::parallel_deepcopy(B_norm_comp_host, B_norm_comp);

    //----------------------------------------------
    // - Read poloidal cross-section of the 3 moments: density, temperature and Upar
    //----------------------------------------------
    DFieldMemSpTor2D_host density_torCS_host(idxrange_glob_sptor2d);
    DFieldMemSpTor2D_host temperature_torCS_host(idxrange_glob_sptor2d);
    DFieldMemSpTor2D_host Upar_torCS_host(idxrange_glob_sptor2d);
    ddc::PdiEvent("read_profiles")
            .with("density_sptor2D", density_torCS_host)
            .with("temperature_sptor2D", temperature_torCS_host)
            .with("Upar_sptor2D", Upar_torCS_host);

    //----------------------------------------------
    // - Read the distribution function (sp, tor1, tor2, vpar, mu)
    // [TODO] Add the checking of the size of all dimensions in pdi_out.yml.hpp)
    //----------------------------------------------
    DFieldMemSpTor2DV2D_host fdistribu_sptor2Dv2D_tor2Dsplit_host(idxrange_sptor2Dv2D_tor2Dsplit);
    PDI_expose_idx_range(idxrange_sptor2Dv2D_tor2Dsplit, "local_fdistribu");
    double time_saved;
    ddc::PdiEvent("read_fdistribu")
            .with("time_saved", time_saved)
            .with("fdistribu_sptor2Dv2D", fdistribu_sptor2Dv2D_tor2Dsplit_host);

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
    Euler<FieldMemSpTor2DV2D<CoordVpar>, DFieldMemSpTor2DV2D> characteristic_timestepper(idxrange_sptor2Dv2D_tor2Dsplit);

    // Create a builder and evaluator for splines in the vpar direction without a batch direction
    //  This is used for the null advection field which only depends on the vpar direction
    SplineVparBuilder spline_builder_adv_field_vpar(idxrange_sptor2Dv2D_tor2Dsplit);
    SplineVparEvaluator spline_eval_adv_field_vpar(extrapol_vpar_min, extrapol_vpar_max);

    //-------------------------------------------------------------------    
    // Initialisation of the Advection field for vpar advection
    //-------------------------------------------------------------------    
    // Uninitialised advection field A(vpar)
    DFieldMemSpTor2DV2D advectionvpar_field_alloc(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldSpTor2DV2D advectionvpar_field(get_field(advectionvpar_field_alloc));
    using IdxRangeSpTor2DMuAdvecVpar = ddc::replace_dim_of_t<IdxRangeSpTor2DV2D, GridVpar, ddc::Deriv<Vpar>>;
    DFieldMem<IdxRangeSpTor2DMuAdvecVpar> advectionvpar_field_deriv_vpar_min_alloc(
            spline_builder_adv_field_vpar.batched_derivs_xmin_domain(idxrange_sptor2Dv2D_tor2Dsplit));
    DFieldMem<IdxRangeSpTor2DMuAdvecVpar> advectionvpar_field_deriv_vpar_max_alloc(
            spline_builder_adv_field_vpar.batched_derivs_xmax_domain(idxrange_sptor2Dv2D_tor2Dsplit));
    DField<IdxRangeSpTor2DMuAdvecVpar> advectionvpar_field_deriv_vpar_min(
            advectionvpar_field_deriv_vpar_min_alloc);
    DField<IdxRangeSpTor2DMuAdvecVpar> advectionvpar_field_deriv_vpar_max(
            advectionvpar_field_deriv_vpar_max_alloc);
    // initialise the advection field A(vpar) = 0.0
    // [TODO] Replace the null advection field by the correct one
    ddc::parallel_fill(advectionvpar_field, 0.0);
    // initialise the derivative of the advection field dA(vpar) = 0.0 at the boundaries
    ddc::parallel_fill(advectionvpar_field_deriv_vpar_min, 0.0);
    ddc::parallel_fill(advectionvpar_field_deriv_vpar_max, 0.0);

     // [TODO] Replace the null electrostatic potential
    DFieldMemTor2D electrostatic_potential_alloc(idxrange_sptor2D);
    DFieldTor2D electrostatic_potential(get_field(electrostatic_potential_alloc));
    ddc::parallel_fill(electrostatic_potential, 0.0);

    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_sptor2d_reduce,
            KOKKOS_LAMBDA(IdxSpTor2DV2D const isptor2dv2d) {
                IdxTor2D itor2d(isptor2dv2d);
                
            });

    // Create a vpar advection operator
    // --> Create a spline interpolator in vpar direction
    // [TODO] Delete this unuseful interpolator (must be done in gyselalibxx)
    //        Must be replaced by spline_builder_vpar, spline_eval_vpar
    PreallocatableSplineInterpolator const spline_interpolator_vpar(
            spline_builder_vpar,
            spline_eval_vpar,
            idxrange_sptor2Dv2D_tor2Dsplit);
    AdvectionVpar vpar_advection(
            spline_interpolator_vpar,
            spline_builder_adv_field_vpar,
            spline_eval_adv_field_vpar,
            characteristic_timestepper);

    //----------------------------------------------
    // Initialisation of the collision operator
    //----------------------------------------------
    // Create and initialise a collision operator
    DFieldMemVpar const coeff_intdvpar(
            neumann_spline_quadrature_coefficients<
                    Kokkos::DefaultExecutionSpace>(idxrange_glob_vpar, spline_builder_vpar));
    //VG// [QUESTION] Why do we use trapezoid quadrature and not spline here ?
    DFieldMemMu const coeff_intdmu(
            simpson_trapezoid_quadrature_coefficients_1d<
                    Kokkos::DefaultExecutionSpace>(idxrange_glob_mu, Extremity::BACK));
    // --> Initialisation of the magnetic configuration: B norm and Bstar_s
    IdxRangeTor2D idxrange_tor2Dsplit(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldMemTor2D B_norm_alloc(idxrange_tor2Dsplit);
    DFieldTor2D B_norm(get_field(B_norm_alloc));
    ddc::parallel_deepcopy(B_norm, B_norm_host[idxrange_tor2Dsplit]);
    // [TODO]: Bstar_s - Attention vecb_cdot_vecJ is forced to 0
    IdxRangeSpTor2DVpar idxrange_Bstar(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldMemSpTor2DVpar Bstar_s_alloc(idxrange_Bstar);
    BstarTokamAxi Bstar_tokamaxi(get_const_field(B_norm));
    DFieldSpTor2DVpar Bstar_s = Bstar_tokamaxi(get_field(Bstar_s_alloc));
    CollisionConfiguration const collision_configuration(
            conf_gyselax,
            idxrange_sptor2Dv2D_tor2Dsplit,
            get_const_field(coeff_intdmu),
            get_const_field(coeff_intdvpar),
            get_const_field(B_norm),
            get_const_field(Bstar_s));

    CollisionOperator collision_operator(collision_configuration);

    steady_clock::time_point const end_init = steady_clock::now();
    double const time_init = std::chrono::duration<double>(end_init - start_init).count();

    //----------------------------------------------
    // Algorithm
    //----------------------------------------------
    // ---> Algorithm time loop
    long int iter_globsimu(0); // [TODO] Read this value from HDF5 file
    double time_globsimu(0.0); // [TODO] Read this value from HDF5 file
    ddc::expose_to_pdi("iter_start", iter_globsimu);
    ddc::PdiEvent("write_fixed_quantities");

    steady_clock::time_point const start_algo = steady_clock::now();

    int iter_run = 0;
    for (; iter_run < nbiter; ++iter_run) {
        cout << "iter_run = " << iter_run << " ; time_simu = " << time_globsimu << endl;

        // Advection in vpar direction on dt/0.5
        // [TODO] Replace the null advection by the good one
        vpar_advection(
                fdistribu_sptor2Dv2D_tor2Dsplit,
                advectionvpar_field,
                0.5 * deltat,
                get_const_field(advectionvpar_field_deriv_vpar_min),
                get_const_field(advectionvpar_field_deriv_vpar_max));

        // Get the values of allfdistribu on the V2DDistributed layout
        transpose(
                Kokkos::DefaultExecutionSpace(),
                fdistribu_spv2Dtor2D_v2Dsplit,
                get_const_field(fdistribu_sptor2Dv2D_tor2Dsplit));

        //VG//    // [TODO] Advection in (r,theta) direction on dt

        // Get the values of allfdistribu on the Tor2DDistributed layout
        transpose(
                Kokkos::DefaultExecutionSpace(),
                fdistribu_sptor2Dv2D_tor2Dsplit,
                get_const_field(fdistribu_spv2Dtor2D_v2Dsplit));

        // Advection in vpar direction on dt/0.5
        // [TODO] Replace the null advection by the good one
        //VG//vpar_advection(
        //VG//        fdistribu_sptor2Dv2D_tor2Dsplit,
        //VG//        advectionvpar_field,
        //VG//        0.5 * deltat,
        //VG//        get_const_field(advectionvpar_field_deriv_vpar_min),
        //VG//        get_const_field(advectionvpar_field_deriv_vpar_max));

        //VG//    // [TODO] Compute the three fluid moments

        // Collision operator on dt
        collision_operator(fdistribu_sptor2Dv2D_tor2Dsplit, deltat);

        time_globsimu = time_globsimu + deltat;
        iter_globsimu = iter_globsimu + 1;
    }

    steady_clock::time_point const end_algo = steady_clock::now();
    double const time_algo = std::chrono::duration<double>(end_algo - start_algo).count();

    //----------------------------------------------
    // Save the HDF5 restart file write_output_filename
    //----------------------------------------------
    steady_clock::time_point const start_write = steady_clock::now();
    ddc::parallel_deepcopy(fdistribu_sptor2Dv2D_tor2Dsplit_host, fdistribu_sptor2Dv2D_tor2Dsplit);
    ddc::PdiEvent("write_changed_quantities")
            .with("iter_saved", iter_globsimu)
            .with("time_saved", time_globsimu)
            .with("density_sptor2D", density_torCS_host)
            .with("temperature_sptor2D", temperature_torCS_host)
            .with("Upar_sptor2D", Upar_torCS_host)
            .with("fdistribu_sptor2Dv2D", fdistribu_sptor2Dv2D_tor2Dsplit_host);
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
