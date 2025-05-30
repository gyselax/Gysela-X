// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>

#include <ddc/ddc.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "BstarTokamAxi.hpp"
#include "bsl_advection_1d.hpp"
#include "bsl_advection_polar.hpp"
#include "central_fdm_partial_derivatives.hpp"
#include "collision_configuration.hpp"
#include "collision_operator.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "discrete_to_cartesian.hpp"
#include "euler.hpp"
#include "geometry.hpp"
#include "input.hpp"
#include "inputdefault_tokamaxi.yaml.hpp"
#include "lie_poisson_bracket.hpp"
#include "mpitransposealltoall.hpp"
#include "neumann_spline_quadrature.hpp"
#include "non_uniform_interpolation_points.hpp"
#include "output.hpp"
#include "paraconfpp.hpp"
#include "pdi_out.yml.hpp"
#include "rk4.hpp"
#include "simpson_quadrature.hpp"
#include "species_info.hpp"
#include "species_init.hpp"
#include "spline_interpolator.hpp"
#include "spline_interpolator_2d.hpp"
#include "spline_polar_foot_finder.hpp"
#include "static_tensors.hpp"
#include "tensor.hpp"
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
    // -- Read B contravariant component
    //----------------------------------------------
    DFieldMemTor2D_host R_coord_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host Z_coord_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host B_norm_host(idxrange_glob_tor2d);
    DFieldMemTor1_host safety_factor_tor1_host(idxrange_glob_tor1);
    DVectorFieldMemTor2D_host<Rho, Theta, Phi> B_contra_host(idxrange_glob_tor2d);
    ddc::PdiEvent("read_magnetic_config")
            .with("R_coord", R_coord_host)
            .with("Z_coord", Z_coord_host)
            .with("B_tor1_contra", ddcHelper::get<Rho>(B_contra_host))
            .with("B_tor2_contra", ddcHelper::get<Theta>(B_contra_host))
            .with("B_tor3_contra", ddcHelper::get<Phi>(B_contra_host))
            .with("B_norm", B_norm_host) //[TODO]: Must be deleted
            .with("safety_factor_tor1", safety_factor_tor1_host);
    auto R_coord = ddc::
            create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(R_coord_host));
    auto Z_coord = ddc::
            create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(Z_coord_host));
    auto B_contra_alloc = ddcHelper::
            create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), get_field(B_contra_host));
    DVectorFieldTor2D<Rho, Theta, Phi> B_contra = get_field(B_contra_alloc);

    //-------------------------------------------------------------------
    // Definition of the 3D mapping and the metric tensor evaluator
    // for the transformation coordinates (rho, theta, phi) to (x, y, z)
    //-------------------------------------------------------------------
    using Curvilinear2DToRZ = DiscreteToCartesian<R, Z, SplineTor2DEvaluator, Tor1, Tor2>;
    SplineTor2DMem spline_R_alloc(get_spline_idx_range(spline_builder_tor2d));
    SplineTor2DMem spline_Z_alloc(get_spline_idx_range(spline_builder_tor2d));
    SplineTor2D spline_R = get_field(spline_R_alloc);
    SplineTor2D spline_Z = get_field(spline_Z_alloc);
    spline_builder_tor2d(spline_R, get_const_field(R_coord));
    spline_builder_tor2d(spline_Z, get_const_field(Z_coord));
    IdxRangeTor1 idx_range_tor1_centre(idxrange_glob_tor1.front(), IdxStepTor1(1));
    IdxRangeTor2D idx_range_glob_singular_point(idx_range_tor1_centre, idxrange_glob_tor2);
    const Curvilinear2DToRZ mapping_2d(
            get_const_field(spline_R_alloc),
            get_const_field(spline_Z_alloc),
            spline_evaluator_tor2d,
            idx_range_glob_singular_point);

    using ToroidalToCartesianMapping = ToroidalToCartesian<Curvilinear2DToRZ, Phi, X, Y>;
    ToroidalToCartesianMapping mapping(mapping_2d);
    MetricTensorEvaluator<ToroidalToCartesianMapping, Coord<Rho, Theta>> get_metric(mapping);

    // Maths operators
    IdentityTensor<
            double,
            VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>,
            VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
            identity;
    DVector<Rho_cov, Theta_cov, Phi_cov> Identity_rho_cov(1., 0., 0.);
    DVector<Rho_cov, Theta_cov, Phi_cov> Identity_theta_cov(0., 1., 0.);
    DVector<Rho_cov, Theta_cov, Phi_cov> Identity_phi_cov(0., 0., 1.);
    CentralFDMPartialDerivativeCreator<IdxRangeTor2D, Rho> const creator_partial_derivative_rho;
    CentralFDMPartialDerivativeCreator<IdxRangeTor2D, Theta> const creator_partial_derivative_theta;
    LiePoissonBracket<ToroidalToCartesianMapping, CoordTor1Tor2> calculate_poisson_bracket(mapping);

    //-------------------------------------------------------------------
    // Computation of norm of B (required for collision operator)
    //-------------------------------------------------------------------
    DFieldMemTor2D B_norm_alloc(idxrange_glob_tor2d);
    DFieldTor2D B_norm = get_field(B_norm_alloc);
    norm(Kokkos::DefaultExecutionSpace(), B_norm, get_metric, get_const_field(B_contra));

    //-------------------------------------------------------------
    // Computation of Bstar contravariant components
    //-------------------------------------------------------------
    IdxRangeSpTor2DVpar idxrange_glob_Bstar(idxrange_glob_sptor2Dv2D);
    DVectorFieldMemSpTor2DVpar<Rho, Theta, Phi> Bstar_contra_alloc(idxrange_glob_Bstar);
    DVectorFieldSpTor2DVpar<Rho, Theta, Phi> Bstar_contra(get_field(Bstar_contra_alloc));
    //[TODO] Replace by the computation of Bstar contravariant components in a more general case
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_glob_Bstar,
            KOKKOS_LAMBDA(IdxSpTor2DVpar const idx_Bstar) {
                IdxTor2D idx_B(idx_Bstar);
                ddcHelper::get<Rho>(Bstar_contra)(idx_Bstar) = ddcHelper::get<Rho>(B_contra)(idx_B);
            });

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
    Euler<FieldMemSpTor2DV2D<CoordVpar>, DFieldMemSpTor2DV2D> characteristic_timestepper(
            idxrange_sptor2Dv2D_tor2Dsplit);

    // Create a builder and evaluator for splines in the vpar direction
    // TODO : Only one SplineVparBuilder should be kept
    SplineVparBuilder spline_builder_adv_field_vpar(idxrange_sptor2Dv2D_tor2Dsplit);
    SplineVparEvaluator spline_eval_adv_field_vpar(extrapol_vpar_min, extrapol_vpar_max);

    //-------------------------------------------------------------------
    // Initialisation of the Advection field for vpar advection
    //-------------------------------------------------------------------
    DFieldMemSpTor2DV2D advectionvpar_field_alloc(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldSpTor2DV2D advectionvpar_field(get_field(advectionvpar_field_alloc));
    using IdxRangeSpTor2DMuAdvecVpar
            = ddc::replace_dim_of_t<IdxRangeSpTor2DV2D, GridVpar, ddc::Deriv<Vpar>>;
    DFieldMem<IdxRangeSpTor2DMuAdvecVpar> advectionvpar_field_deriv_vpar_min_alloc(
            spline_builder_adv_field_vpar.batched_derivs_xmin_domain(
                    idxrange_sptor2Dv2D_tor2Dsplit));
    DFieldMem<IdxRangeSpTor2DMuAdvecVpar> advectionvpar_field_deriv_vpar_max_alloc(
            spline_builder_adv_field_vpar.batched_derivs_xmax_domain(
                    idxrange_sptor2Dv2D_tor2Dsplit));
    DField<IdxRangeSpTor2DMuAdvecVpar> advectionvpar_field_deriv_vpar_min(
            advectionvpar_field_deriv_vpar_min_alloc);
    DField<IdxRangeSpTor2DMuAdvecVpar> advectionvpar_field_deriv_vpar_max(
            advectionvpar_field_deriv_vpar_max_alloc);
    // initialise the advection field A(vpar) = 0.0
    ddc::parallel_fill(advectionvpar_field, 0.0);
    // initialise the derivative of the advection field dA(vpar) = 0.0 at the boundaries
    ddc::parallel_fill(advectionvpar_field_deriv_vpar_min, 0.0);
    ddc::parallel_fill(advectionvpar_field_deriv_vpar_max, 0.0);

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

    //-------------------------------------------------------------------
    // Create a (tor1,tor2) advection operator
    //-------------------------------------------------------------------
    // --> Create a spline interpolator in (tor1, tor2) direction
    PreallocatableSplineInterpolator2D const spline_interpolator_tor2d(
            spline_builder_tor2d,
            spline_evaluator_tor2d,
            idxrange_spv2Dtor2D_v2Dsplit);
    RK4<FieldMemSpV2DTor2D<CoordTor1Tor2>,
        DVectorFieldMemSpV2DTor2D<X_pC, Y_pC>,
        Kokkos::DefaultExecutionSpace> const time_stepper(idxrange_spv2Dtor2D_v2Dsplit);
    Coord<R, Z> mapping2d_centre
            = mapping_2d(ddc::coordinate(idx_range_glob_singular_point.front()));
    CircularToCartesian<Tor1, Tor2, X_pC, Y_pC> logical_to_pseudocartesian_mapping(
            ddc::get<R>(mapping2d_centre),
            ddc::get<Z>(mapping2d_centre));
    SplinePolarFootFinder find_feet(
            time_stepper,
            mapping_2d,
            logical_to_pseudocartesian_mapping,
            spline_builder_tor2d,
            spline_evaluator_tor2d);
    BslAdvectionPolar tor2d_advection(spline_interpolator_tor2d, find_feet, mapping_2d);

    //-------------------------------------------------------------------
    // Initialisation of the Advection field for (tor1, tor2) advection
    //-------------------------------------------------------------------
    DVectorFieldMemSpV2DTor2D<Rho, Theta> advection_tor2d_field_alloc(idxrange_spv2Dtor2D_v2Dsplit);
    DVectorFieldSpV2DTor2D<Rho, Theta> advection_tor2d_field(
            get_field(advection_tor2d_field_alloc));
    // initialise the advection field A(tor1, tor2) = 0.0
    // [TODO] Could be simplified when a parallel_fill is available for a VectorField
    ddc::parallel_fill(ddcHelper::get<Rho>(advection_tor2d_field), 0.0);
    ddc::parallel_fill(ddcHelper::get<Theta>(advection_tor2d_field), 0.0);

    //-------------------------------------------------------------------
    // Initialisation of the electrostatic potential
    //-------------------------------------------------------------------
    IdxRangeTor2D idxrange_tor2D(idxrange_glob_sptor2Dv2D);
    DFieldMemTor2D electrostatic_potential_alloc(idxrange_tor2D);
    DFieldTor2D electrostatic_potential(get_field(electrostatic_potential_alloc));
    //[TODO] See if this initialisation must be keep as soon as the Poisson solver is added
    ddc::parallel_fill(electrostatic_potential, 0.0);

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

    IdxRangeTor2D idxrange_tor2Dsplit(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldMemTor2D Bnorm_coll_alloc(idxrange_tor2Dsplit);
    ddc::parallel_deepcopy(get_field(Bnorm_coll_alloc), B_norm[idxrange_tor2Dsplit]);
    IdxRangeSpTor2DVpar idxrange_Bstar_coll(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldMemSpTor2DVpar Bstars_coll_alloc(idxrange_Bstar_coll);
    BstarTokamAxi Bstar_tokamaxi(get_const_field(Bnorm_coll_alloc));
    DFieldSpTor2DVpar Bstars_coll = Bstar_tokamaxi(get_field(Bstars_coll_alloc));

    CollisionConfiguration const collision_configuration(
            conf_gyselax,
            idxrange_sptor2Dv2D_tor2Dsplit,
            get_const_field(coeff_intdmu),
            get_const_field(coeff_intdvpar),
            get_const_field(Bnorm_coll_alloc),
            get_const_field(Bstars_coll_alloc));

    CollisionOperator collision_operator(collision_configuration);

    // Computation of Grad B
    std::unique_ptr<IPartialDerivative<IdxRangeTor2D, Rho>> const ptr_dB_drho
            = creator_partial_derivative_rho.create_instance(get_const_field(B_norm));
    IPartialDerivative<IdxRangeTor2D, Rho> const& dB_drho = *ptr_dB_drho;
    std::unique_ptr<IPartialDerivative<IdxRangeTor2D, Theta>> const ptr_dB_dtheta
            = creator_partial_derivative_theta.create_instance(get_const_field(B_norm));
    IPartialDerivative<IdxRangeTor2D, Theta> const& dB_dtheta = *ptr_dB_dtheta;

    DVectorFieldMem<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradB_cov_alloc(
            idxrange_tor2D);
    DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradB_cov
            = get_field(gradB_cov_alloc);
    dB_drho(ddcHelper::get<Rho_cov>(gradB_cov));
    dB_dtheta(ddcHelper::get<Theta_cov>(gradB_cov));
    ddc::parallel_fill(ddcHelper::get<Phi_cov>(gradB_cov), 0.0);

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

        // Computation of Grad Phi covariant components
        // [TODO] Move this computation in a separate file
        std::unique_ptr<IPartialDerivative<IdxRangeTor2D, Rho>> const ptr_dPhi_drho
                = creator_partial_derivative_rho.create_instance(
                        get_const_field(electrostatic_potential));
        IPartialDerivative<IdxRangeTor2D, Rho> const& dPhi_drho = *ptr_dPhi_drho;
        std::unique_ptr<IPartialDerivative<IdxRangeTor2D, Theta>> const ptr_dPhi_dtheta
                = creator_partial_derivative_theta.create_instance(
                        get_const_field(electrostatic_potential));
        IPartialDerivative<IdxRangeTor2D, Theta> const& dPhi_dtheta = *ptr_dPhi_dtheta;
        DVectorFieldMem<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
                gradPhi_cov_alloc(idxrange_tor2D);
        DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradPhi_cov
                = get_field(gradPhi_cov_alloc);
        dPhi_drho(ddcHelper::get<Rho_cov>(gradPhi_cov));
        dPhi_dtheta(ddcHelper::get<Theta_cov>(gradPhi_cov));
        ddc::parallel_fill(
                ddcHelper::get<Phi_cov>(gradPhi_cov),
                0.0); //[NB] Axisymmetric assumption

        //------------------------------------------------------
        //  Advection in vpar direction on dt/0.5
        //------------------------------------------------------
        // --> Computation of the advection field for vpar advection
        // [TODO] Move this initialisation in a separate file
        ddc::parallel_for_each(
                Kokkos::DefaultExecutionSpace(),
                idxrange_sptor2Dv2D_tor2Dsplit,
                KOKKOS_LAMBDA(IdxSpTor2DV2D const isptor2dv2d) {
                    IdxTor2D itor2d(isptor2dv2d);
                    IdxSpTor2DVpar isptor2dvpar(isptor2dv2d);
                    DVector<Rho, Theta, Phi> Bstar_contra_point = Bstar_contra(isptor2dvpar);
                    CoordTor1Tor2 coord_point = ddc::coordinate(itor2d);
                    double Bstar_norm_point = norm(get_metric(coord_point), Bstar_contra_point);
                    DVector<Rho, Theta, Phi> bstar_contra_point
                            = Bstar_contra_point / Bstar_norm_point;
                    DVector<Rho_cov, Theta_cov, Phi_cov> gradB_cov_point = gradB_cov(itor2d);
                    double bstars_dot_gradB = tensor_mul(
                            index<'i'>(bstar_contra_point),
                            index<'i'>(gradB_cov_point));
                    double vpars = ddc::coordinate(IdxVpar(isptor2dv2d));
                    double mus = ddc::coordinate(IdxMu(isptor2dv2d));
                    double qs = charge(IdxSp(isptor2dv2d));
                    double ms = mass(IdxSp(isptor2dv2d));
                    DVector<Rho_cov, Theta_cov, Phi_cov> gradPhi_cov_point = gradPhi_cov(itor2d);
                    double bstars_dot_gradPhi = tensor_mul(
                            index<'i'>(bstar_contra_point),
                            index<'i'>(gradPhi_cov_point));
                    // vE.gradx^i = 1/Bstars [Phi,x^i]
                    DVector<Rho, Theta, Phi> B_contra_point = B_contra(itor2d);
                    double vE_gradrho_point = calculate_poisson_bracket(
                            gradPhi_cov_point,
                            Identity_rho_cov,
                            B_contra_point,
                            coord_point);
                    double vE_gradtheta_point = calculate_poisson_bracket(
                            gradPhi_cov_point,
                            Identity_theta_cov,
                            B_contra_point,
                            coord_point);
                    double vE_gradphi_point = calculate_poisson_bracket(
                            gradPhi_cov_point,
                            Identity_phi_cov,
                            B_contra_point,
                            coord_point);
                    DVector<Rho, Theta, Phi>
                            vE_contra_point(vE_gradrho_point, vE_gradtheta_point, vE_gradphi_point);
                    double vE_dot_gradB
                            = tensor_mul(index<'i'>(vE_contra_point), index<'i'>(gradB_cov_point));
                    double Bnorm_point = norm(get_metric(coord_point), B_contra(itor2d));
                    advectionvpar_field(isptor2dv2d) = -mus * bstars_dot_gradB
                                                       - qs * bstars_dot_gradPhi
                                                       + ms * vpars * vE_dot_gradB / Bnorm_point;
                });

        // --> Advection in vpar direction on dt/0.5
        vpar_advection(
                fdistribu_sptor2Dv2D_tor2Dsplit,
                advectionvpar_field,
                0.5 * deltat,
                get_const_field(advectionvpar_field_deriv_vpar_min),
                get_const_field(advectionvpar_field_deriv_vpar_max));

        //---------------------------------------------------------------
        // Get the values of allfdistribu on the V2DDistributed layout
        //---------------------------------------------------------------
        transpose(
                Kokkos::DefaultExecutionSpace(),
                fdistribu_spv2Dtor2D_v2Dsplit,
                get_const_field(fdistribu_sptor2Dv2D_tor2Dsplit));

        //---------------------------------------------------------------
        // Advection in (r,theta) direction on dt
        //---------------------------------------------------------------
        //--> Computation of the advection field for (r,theta) advection
        // [TODO] Move this initialisation in a separate file
        ddc::parallel_for_each(
                Kokkos::DefaultExecutionSpace(),
                idxrange_spv2Dtor2D_v2Dsplit,
                KOKKOS_LAMBDA(IdxSpV2DTor2D const ispv2dtor2d) {
                    IdxTor2D itor2d(ispv2dtor2d);
                    IdxSpTor2DVpar isptor2dvpar(ispv2dtor2d);
                    //--> Compute the metric tensor
                    CoordTor1Tor2 coord_point = ddc::coordinate(itor2d);
                    Tensor metric_tensor_point = get_metric(coord_point);
                    //--> Compute Bstar
                    DVector<Rho, Theta, Phi> Bstar_contra_point = Bstar_contra(isptor2dvpar);
                    double Bstar_norm_point = norm(metric_tensor_point, Bstar_contra_point);
                    //--> bstars.gradx^i with x^i = (rho,theta)
                    double bstar_gradrho
                            = ddcHelper::get<Rho>(Bstar_contra_point) / Bstar_norm_point;
                    double bstar_gradtheta
                            = ddcHelper::get<Theta>(Bstar_contra_point) / Bstar_norm_point;
                    DVector<Rho, Theta> bstar_gradtor2d_point(bstar_gradrho, bstar_gradtheta);
                    //--> vE.gradx^i = 1/Bstars [Phi, x^i] with x^i = (rho,theta)
                    // [TODO] Could be improved when it will be possible to use calculate_poisson_bracket with a Tensor
                    DVector<Rho_cov, Theta_cov, Phi_cov> gradPhi_cov_point = gradPhi_cov(itor2d);
                    DVector<Rho, Theta, Phi> B_contra_point = B_contra(itor2d);
                    double vE_gradrho_point = calculate_poisson_bracket(
                            gradPhi_cov_point,
                            Identity_rho_cov,
                            B_contra_point,
                            coord_point);
                    double vE_gradtheta_point = calculate_poisson_bracket(
                            gradPhi_cov_point,
                            Identity_theta_cov,
                            B_contra_point,
                            coord_point);
                    DVector<Rho, Theta> vE_gradtor2d_point(vE_gradrho_point, vE_gradtheta_point);
                    // --> Compute covariant coordinates of B
                    DVector<Rho_cov, Theta_cov, Phi_cov> B_cov_point = tensor_mul(
                            index<'i', 'j'>(metric_tensor_point),
                            index<'j'>(B_contra(itor2d)));
                    //--> vD.gradx^i = (vpars^2 + mus B)/(Bpars B) [B, x^i]
                    // [TODO] --> Check if normalisation in Zs and As is missing
                    //VG//double qs = charge(IdxSp(ispv2dtor2d));
                    //VG//double ms = mass(IdxSp(ispv2dtor2d));
                    double vpars = ddc::coordinate(IdxVpar(ispv2dtor2d));
                    double mus = ddc::coordinate(IdxMu(ispv2dtor2d));
                    double Bnorm_point = norm(metric_tensor_point, B_contra(itor2d));
                    double coeff_vD = (vpars * vpars + mus * Bnorm_point)
                                      / (Bstar_norm_point * Bnorm_point);
                    double vD_gradrho_point = calculate_poisson_bracket(
                            B_cov_point,
                            Identity_rho_cov,
                            B_contra_point,
                            coord_point);
                    double vD_gradtheta_point = calculate_poisson_bracket(
                            B_cov_point,
                            Identity_theta_cov,
                            B_contra_point,
                            coord_point);
                    DVector<Rho, Theta> vD_gradtor2d_point(vD_gradrho_point, vD_gradtheta_point);
                    //--> Compute Adv(rho,theta) = vpars * bstars - vE - vD
                    DVector<Rho, Theta> advection_tor2d_field_point
                            = vpars * bstar_gradtor2d_point - vE_gradtor2d_point
                              + coeff_vD * vD_gradtor2d_point;
                    ddcHelper::get<Rho>(advection_tor2d_field)(ispv2dtor2d)
                            = ddcHelper::get<Rho>(advection_tor2d_field_point);
                    ddcHelper::get<Theta>(advection_tor2d_field)(ispv2dtor2d)
                            = ddcHelper::get<Theta>(advection_tor2d_field_point);
                });

        // ---> Advection in (r,theta) direction on dt
        // [TODO] Check if the fact to impose 0 at the (0,0) point for the advection field is OK
        DVector<R, Z> advection_tor2d_field_centre(mapping_2d(CoordTor1Tor2(0.0, 0.0)));
        tor2d_advection(
                fdistribu_spv2Dtor2D_v2Dsplit,
                advection_tor2d_field,
                advection_tor2d_field_centre,
                deltat);

        //---------------------------------------------------------------
        // Get the values of allfdistribu on the Tor2DDistributed layout
        //---------------------------------------------------------------
        transpose(
                Kokkos::DefaultExecutionSpace(),
                fdistribu_sptor2Dv2D_tor2Dsplit,
                get_const_field(fdistribu_spv2Dtor2D_v2Dsplit));

        //---------------------------------------------------------------
        // Advection in vpar direction on dt/0.5
        //---------------------------------------------------------------
        vpar_advection(
                fdistribu_sptor2Dv2D_tor2Dsplit,
                advectionvpar_field,
                0.5 * deltat,
                get_const_field(advectionvpar_field_deriv_vpar_min),
                get_const_field(advectionvpar_field_deriv_vpar_max));

        //VG//    // [TODO] Compute the three fluid moments

        //---------------------------------------------------------------
        // Collision operator on dt
        //---------------------------------------------------------------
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
