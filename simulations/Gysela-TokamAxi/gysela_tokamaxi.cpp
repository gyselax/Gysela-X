// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>
#include <sstream>

#include <ddc/ddc.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "BstarTokamAxi.hpp"
#include "advection_field_rhotheta.hpp"
#include "advection_field_vpar.hpp"
#include "bsl_advection_1d.hpp"
#include "bsl_advection_polar.hpp"
#include "central_fdm_partial_derivatives.hpp"
#include "collision_configuration.hpp"
#include "collision_operator.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "discrete_to_cartesian.hpp"
#include "euler.hpp"
//VG//#include "fluid_moments.hpp"
#include "RZ_metric_tensor_evaluator.hpp"
#include "charge_density_calculator_tokamaxi.hpp"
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
#include "polarpoissonlikesolver.hpp"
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
        SplineVparEvaluator,
        EulerBuilder>;

using PoissonSolver = PolarSplineFEMPoissonLikeSolver<
        GridTor1,
        GridTor2,
        PolarBSplinesTor1Tor2,
        SplineTor1Tor2Evaluator>;
class EvaluatorCall
{
    SplineTor2DEvaluator m_spline_eval_tor2d;
    ConstSplineTor2D m_rhs_spline;

public:
    EvaluatorCall(SplineTor2DEvaluator const& spline_eval_tor2d, ConstSplineTor2D rhs_spline)
        : m_spline_eval_tor2d(spline_eval_tor2d)
        , m_rhs_spline(rhs_spline)
    {
    }

    KOKKOS_DEFAULTED_FUNCTION EvaluatorCall(EvaluatorCall const&) = default;

    KOKKOS_FUNCTION double operator()(CoordTor2D const& coord) const
    {
        return m_spline_eval_tor2d(coord, get_const_field(m_rhs_spline));
    };
};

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
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    PDI_init(conf_pdi);

    ddc::expose_to_pdi("iter_start", iter_start);

    //----------------------------------------------
    // Extract information from the YAML file
    //----------------------------------------------
    //  - Input and output file names info
    std::string gysela_io_filename(PCpp_string(conf_gyselax, ".FileNames.gysela_io_filename"));
    if (rank == 0) {
        cout << "Input/Output file name: " << gysela_io_filename << endl;
    }
    int64_t gysela_io_filename_size = gysela_io_filename.size();
    PDI_multi_expose(
            "ReadFileNames",
            "gysela_io_filename_size",
            &gysela_io_filename_size,
            PDI_OUT,
            "gysela_io_filename",
            gysela_io_filename.c_str(),
            PDI_OUT,
            NULL);

    // - Collisions Info
    int const nbstep_collisions
            = static_cast<int>(PCpp_int(conf_gyselax, ".Collisions.nbstep_coll"));

    // - Algorithm Info
    double const deltat = PCpp_double(conf_gyselax, ".Algorithm.deltat");
    int const nbiter = static_cast<int>(PCpp_int(conf_gyselax, ".Algorithm.nbiter"));

    // - Output info
    double const time_diag = PCpp_double(conf_gyselax, ".Output.time_diag");
    int const nbstep_diag = int(time_diag / deltat);
    ddc::expose_to_pdi("nbstep_diag", nbstep_diag);
    double const time_fdistribu = PCpp_double(conf_gyselax, ".Output.time_fdistribu");
    int const nbstep_fdistribu = int(time_fdistribu / deltat);
    ddc::expose_to_pdi("nbstep_fdistribu", nbstep_fdistribu);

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
    IdxRangeTor2D idxrange_loc_tor2d(idxrange_sptor2Dv2D_tor2Dsplit);
    IdxRangeV2D idxrange_loc_v2d(idxrange_spv2Dtor2D_v2Dsplit);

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
    SplineTor2DEvaluator_host spline_evaluator_tor2d_host(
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
    DFieldMemTor2D_host R_coord_alloc_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host Z_coord_alloc_host(idxrange_glob_tor2d);
    DFieldMemTor2D_host B_norm_alloc_host(idxrange_glob_tor2d);
    DFieldMemTor1_host safety_factor_tor1_alloc_host(idxrange_glob_tor1);
    DVectorFieldMemTor2D_host<Rho, Theta, Phi> B_contra_alloc_host(idxrange_glob_tor2d);
    ddc::PdiEvent("read_magnetic_config")
            .with("R_coord", R_coord_alloc_host)
            .with("Z_coord", Z_coord_alloc_host)
            .with("B_tor1_contra", ddcHelper::get<Rho>(B_contra_alloc_host))
            .with("B_tor2_contra", ddcHelper::get<Theta>(B_contra_alloc_host))
            .with("B_tor3_contra", ddcHelper::get<Phi>(B_contra_alloc_host))
            .with("B_norm", B_norm_alloc_host) //[TODO]: Must be deleted
            .with("safety_factor_tor1", safety_factor_tor1_alloc_host);
    auto R_coord_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(R_coord_alloc_host));
    auto Z_coord_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(Z_coord_alloc_host));
    auto B_contra_alloc = ddcHelper::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(B_contra_alloc_host));
    DVectorFieldTor2D<Rho, Theta, Phi> B_contra(get_field(B_contra_alloc));

    //-------------------------------------------------------------------
    // Definition of the 3D mapping and the metric tensor evaluator
    // for the transformation coordinates (rho, theta, phi) to (x, y, z)
    //-------------------------------------------------------------------
    using Curvilinear2DToRZ = DiscreteToCartesian<R, Z, SplineTor2DEvaluator, Tor1, Tor2>;
    SplineTor2DMem spline_R_alloc(get_spline_idx_range(spline_builder_tor2d));
    SplineTor2DMem spline_Z_alloc(get_spline_idx_range(spline_builder_tor2d));
    SplineTor2D spline_R = get_field(spline_R_alloc);
    SplineTor2D spline_Z = get_field(spline_Z_alloc);
    spline_builder_tor2d(spline_R, get_const_field(R_coord_alloc));
    spline_builder_tor2d(spline_Z, get_const_field(Z_coord_alloc));
    IdxRangeTor1 idx_range_tor1_centre(idxrange_glob_tor1.front(), IdxStepTor1(1));
    IdxRangeTor2D idx_range_glob_singular_point(idx_range_tor1_centre, idxrange_glob_tor2);
    const Curvilinear2DToRZ mapping_2d(
            get_const_field(spline_R_alloc),
            get_const_field(spline_Z_alloc),
            spline_evaluator_tor2d,
            idx_range_glob_singular_point);

    ddc::init_discrete_space<PolarBSplinesTor1Tor2>(mapping_2d);

    using ToroidalToCartesianMapping = ToroidalToCartesian<Curvilinear2DToRZ, Phi, X, Y>;
    ToroidalToCartesianMapping mapping(mapping_2d);
    using ToroidalToCartesianMetricTensorEvaluator
            = MetricTensorEvaluator<ToroidalToCartesianMapping, Coord<Rho, Theta>>;
    ToroidalToCartesianMetricTensorEvaluator get_metric(mapping);

    // Maths operators
    CentralFDMPartialDerivativeCreator<IdxRangeTor2D, Rho> const creator_partial_derivative_rho;
    CentralFDMPartialDerivativeCreator<IdxRangeTor2D, Theta> const creator_partial_derivative_theta;

    //-------------------------------------------------------------------
    // Computation of norm of B
    //-------------------------------------------------------------------
    DFieldMemTor2D B_norm_alloc(idxrange_glob_tor2d);
    DFieldTor2D B_norm = get_field(B_norm_alloc);
    norm(Kokkos::DefaultExecutionSpace(), B_norm, get_metric, get_const_field(B_contra));

    //-------------------------------------------------------------------
    // Computation of Grad B
    //-------------------------------------------------------------------
    IdxRangeTor2D idxrange_tor2D(idxrange_glob_sptor2Dv2D);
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
                ddcHelper::get<Theta>(Bstar_contra)(idx_Bstar)
                        = ddcHelper::get<Theta>(B_contra)(idx_B);
                ddcHelper::get<Phi>(Bstar_contra)(idx_Bstar) = ddcHelper::get<Phi>(B_contra)(idx_B);
            });

    //----------------------------------------------
    // - Read poloidal cross-section of the 3 moments: density, temperature and Upar
    //----------------------------------------------
    long int iter_globsimu(
            0); //VG// [TODO] Read this value from HDF5 file - Must be changed for restart
    double time_globsimu(
            0.0); //VG// [TODO] Read this value from HDF5 file - Must be changed for restart
    long int iter_saved(
            0); //VG// [TODO] Read this value from HDF5 file - Must be changed for restart

    //VG//ddc::expose_to_pdi("iter_saved", iter_saved);
    DFieldMemSpTor2D_host density_sptor2D_host(idxrange_glob_sptor2d);
    DFieldMemSpTor2D_host temperature_sptor2D_host(idxrange_glob_sptor2d);
    DFieldMemSpTor2D_host Upar_sptor2D_host(idxrange_glob_sptor2d);
    ddc::PdiEvent("read_profiles")
            .with("iter_saved", iter_saved)
            .with("time_saved", time_globsimu)
            .with("density_sptor2D", density_sptor2D_host)
            .with("temperature_sptor2D", temperature_sptor2D_host)
            .with("Upar_sptor2D", Upar_sptor2D_host);

    auto density_sptor2D_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(density_sptor2D_host));
    DFieldSpTor2D density_sptor2D(get_field(density_sptor2D_alloc));
    auto temperature_sptor2D_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(temperature_sptor2D_host));
    DFieldSpTor2D temperature_sptor2D(get_field(temperature_sptor2D_alloc));
    auto Upar_sptor2D_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(Upar_sptor2D_host));
    DFieldSpTor2D Upar_sptor2D(get_field(Upar_sptor2D_alloc));

    //----------------------------------------------
    // - Read the distribution function (sp, tor1, tor2, vpar, mu)
    // [TODO] Add the checking of the size of all dimensions in pdi_out.yml.hpp)
    //----------------------------------------------
    DFieldMemSpTor2DV2D_host fdistribu_sptor2Dv2D_tor2Dsplit_host(idxrange_sptor2Dv2D_tor2Dsplit);
    PDI_expose_idx_range(idxrange_sptor2Dv2D_tor2Dsplit, "local_fdistribu");
    std::ostringstream fd_name;
    ddc::PdiEvent("read_fdistribu")
            .with("iter_saved", iter_saved)
            .with("fdistribu_sptor2Dv2D", fdistribu_sptor2Dv2D_tor2Dsplit_host);


    steady_clock::time_point const end_read = steady_clock::now();
    double const time_read = std::chrono::duration<double>(end_read - start_read).count();

    //------------------------------------------------------
    // Initialisation of the distribution function layouts
    //------------------------------------------------------
    steady_clock::time_point const start_init_fdistribu = steady_clock::now();
    // fdistribu on the Tor2DDistributed layout
    auto fdistribu_sptor2Dv2D_tor2Dsplit_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(fdistribu_sptor2Dv2D_tor2Dsplit_host));
    DFieldSpTor2DV2D fdistribu_sptor2Dv2D_tor2Dsplit
            = get_field(fdistribu_sptor2Dv2D_tor2Dsplit_alloc);

    // uninitialised allfdistribu on the V2DDistributed layout
    DFieldMemSpV2DTor2D fdistribu_spv2Dtor2D_v2Dsplit_alloc(idxrange_spv2Dtor2D_v2Dsplit);
    DFieldSpV2DTor2D fdistribu_spv2Dtor2D_v2Dsplit = get_field(fdistribu_spv2Dtor2D_v2Dsplit_alloc);

    steady_clock::time_point const end_init_fdistribu = steady_clock::now();
    double const time_init_fdistribu
            = std::chrono::duration<double>(end_init_fdistribu - start_init_fdistribu).count();

    //-------------------------------------------------------------------
    // Initialisation of the electrostatic potential
    //-------------------------------------------------------------------
    steady_clock::time_point const start_init_elecpotential = steady_clock::now();
    DFieldMemTor2D_host electrostatic_potential_alloc_host(idxrange_tor2D);
    DFieldTor2D_host electrostatic_potential_host(get_field(electrostatic_potential_alloc_host));
    DFieldMemTor2D electrostatic_potential_alloc(idxrange_tor2D);
    DFieldTor2D electrostatic_potential(get_field(electrostatic_potential_alloc));
    ddc::PdiEvent("read_potential")
            .with("iter_saved", iter_saved)
            .with("electrostatic_potential_tor2D", electrostatic_potential_host);
    ddc::parallel_deepcopy(electrostatic_potential, electrostatic_potential_host);

    DVectorFieldMem<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradPhi_cov_alloc(
            idxrange_tor2D);
    DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradPhi_cov
            = get_field(gradPhi_cov_alloc);

    steady_clock::time_point const end_init_elecpotential = steady_clock::now();
    double const time_init_elecpotential
            = std::chrono::duration<double>(end_init_elecpotential - start_init_elecpotential)
                      .count();

    //---------------------------------------------
    // Initialisation of the advection field operators
    //----------------------------------------------
    steady_clock::time_point const start_init_advection = steady_clock::now();
    using IdxRangeB = IdxRangeTor2D;
    using IdxRangeAdvecVpar = IdxRangeSpTor2DV2D;
    AdvectionFieldVpar<Curvilinear2DToRZ, IdxRangeB, IdxRangeAdvecVpar>
            advection_field_vpar(mapping, B_contra, Bstar_contra, gradB_cov);
    DFieldMemSpTor2DV2D advecfield_vpar_alloc(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldSpTor2DV2D advecfield_vpar(get_field(advecfield_vpar_alloc));
    ddc::parallel_fill(advecfield_vpar, 0.0);

    using IdxRangeAdvecRhoTheta = IdxRangeSpV2DTor2D;
    AdvectionFieldRhoTheta<Curvilinear2DToRZ, IdxRangeB, IdxRangeAdvecRhoTheta>
            advection_field_tor2d(mapping, B_contra, Bstar_contra, gradB_cov);
    // initialise the advection field A(tor1, tor2) = 0.0
    DVectorFieldMemSpV2DTor2D<Rho, Theta> advecfield_tor2d_alloc(idxrange_spv2Dtor2D_v2Dsplit);
    DVectorFieldSpV2DTor2D<Rho, Theta> advecfield_tor2d(get_field(advecfield_tor2d_alloc));
    // [TODO] Could be simplified when a parallel_fill is available for a VectorField
    ddc::parallel_fill(ddcHelper::get<Rho>(advecfield_tor2d), 0.0);
    ddc::parallel_fill(ddcHelper::get<Theta>(advecfield_tor2d), 0.0);

    //-------------------------------------------------------------------
    // Initialisation of vpar advection operators
    //-------------------------------------------------------------------
    // Create a timestepper to calculate the foot of the characteristics in the advection
    EulerBuilder characteristic_timestepper;

    // Create a builder and evaluator for splines in the vpar direction
    // TODO : Only one SplineVparBuilder should be kept
    SplineVparBuilder spline_builder_adv_field_vpar(idxrange_sptor2Dv2D_tor2Dsplit);
    SplineVparEvaluator spline_eval_adv_field_vpar(extrapol_vpar_min, extrapol_vpar_max);

    using IdxRangeSpTor2DMuAdvecVpar
            = ddc::replace_dim_of_t<IdxRangeSpTor2DV2D, GridVpar, ddc::Deriv<Vpar>>;
    DFieldMem<IdxRangeSpTor2DMuAdvecVpar> advecfield_vpar_deriv_vpar_min_alloc(
            spline_builder_adv_field_vpar.batched_derivs_xmin_domain(
                    idxrange_sptor2Dv2D_tor2Dsplit));
    DFieldMem<IdxRangeSpTor2DMuAdvecVpar> advecfield_vpar_deriv_vpar_max_alloc(
            spline_builder_adv_field_vpar.batched_derivs_xmax_domain(
                    idxrange_sptor2Dv2D_tor2Dsplit));
    DField<IdxRangeSpTor2DMuAdvecVpar> advecfield_vpar_deriv_vpar_min(
            advecfield_vpar_deriv_vpar_min_alloc);
    DField<IdxRangeSpTor2DMuAdvecVpar> advecfield_vpar_deriv_vpar_max(
            advecfield_vpar_deriv_vpar_max_alloc);
    // initialise the derivative of the advection field dA(vpar) = 0.0 at the boundaries
    ddc::parallel_fill(advecfield_vpar_deriv_vpar_min, 0.0);
    ddc::parallel_fill(advecfield_vpar_deriv_vpar_max, 0.0);

    // Create a vpar advection operator
    // --> Create a spline interpolator in vpar direction
    // [TODO] Delete this unuseful interpolator (must be done in gyselalibxx)
    //        Must be replaced by spline_builder_vpar, spline_eval_vpar
    PreallocatableSplineInterpolator const spline_interpolator_vpar(
            spline_builder_vpar,
            spline_eval_vpar,
            idxrange_sptor2Dv2D_tor2Dsplit);
    AdvectionVpar advection_vpar(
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
    RK4Builder const time_stepper;

    Coord<R, Z> mapping2d_centre = mapping_2d.o_point();
    Coord<X_pC, Y_pC> pseudo_cart_mapping2d_centre(
            ddc::get<R>(mapping2d_centre),
            ddc::get<Z>(mapping2d_centre));
    CircularToCartesian<Tor1, Tor2, X_pC, Y_pC> logical_to_pseudocartesian_mapping(
            pseudo_cart_mapping2d_centre);
    SplinePolarFootFinder find_feet(
            idxrange_spv2Dtor2D_v2Dsplit,
            time_stepper, //VG: [QUESTION] Normal to have a time stepper different than the time stepper in vpar direction
            mapping_2d,
            logical_to_pseudocartesian_mapping,
            spline_builder_tor2d,
            spline_evaluator_tor2d);
    BslAdvectionPolar advection_tor2d(spline_interpolator_tor2d, find_feet, mapping_2d);

    steady_clock::time_point const end_init_advection = steady_clock::now();
    double const time_init_advection
            = std::chrono::duration<double>(end_init_advection - start_init_advection).count();


    //----------------------------------------------
    // Initialisation of the collision operator
    //----------------------------------------------
    steady_clock::time_point const start_init_collisions = steady_clock::now();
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
    DFieldSpTor2DVpar Bstars_coll(get_field(Bstars_coll_alloc));
    BstarTokamAxi Bstars_coll_builder(get_const_field(Bnorm_coll_alloc));
    Bstars_coll_builder(Bstars_coll);

    CollisionConfiguration const collision_configuration(
            conf_gyselax,
            idxrange_sptor2Dv2D_tor2Dsplit,
            get_const_field(coeff_intdmu),
            get_const_field(coeff_intdvpar),
            get_const_field(Bnorm_coll_alloc),
            get_const_field(Bstars_coll_alloc));

    std::unique_ptr<CollisionOperator<decltype(collision_configuration)>> collision_operator;
    if (nbstep_collisions != -1) {
        collision_operator = std::make_unique<CollisionOperator<decltype(collision_configuration)>>(
                collision_configuration);
    }

    steady_clock::time_point const end_init_collisions = steady_clock::now();
    double const time_init_collisions
            = std::chrono::duration<double>(end_init_collisions - start_init_collisions).count();


    //----------------------------------------------
    // Initialisation of the poisson solver for kinetic electrons
    //   -\sum_s \hatAs \vecnabla_\perp\cdot\left(n_{s_0}\vecnabla_\perp \phi\right)
    //    = \sum_s \hatZs \int J_{0_s} f_s \dd^3v
    // with \phi the electrostatic potential
    // i.e:
    //  L\phi = - \nabla \cdot (\alpha \nabla \phi) + \beta \phi = \rho
    // with \alpha = -\sum_s \hatAs n_s / B^2 and \beta = 0
    //----------------------------------------------
    // [TODO] Move this initialisation in the loop to take into account the time evolution of density_sptor2D
    steady_clock::time_point const start_init_poisson_coeffs = steady_clock::now();
    //--> \alpha(\rho,\theta,t) = \sum_i \hatAi n_i(\rho,\theta,t)
    DFieldMemTor2D coeff_alpha_alloc(idxrange_glob_tor2d);
    DFieldTor2D coeff_alpha(get_field(coeff_alpha_alloc));
    ddc::parallel_fill(coeff_alpha, 0.);
    IdxRangeSp idxrange_ions(idxrange_glob_kinsp); //[TODO] Select only ions
    ddc::for_each(idxrange_ions, [&](IdxSp const iion) {
        ddc::parallel_for_each(
                Kokkos::DefaultExecutionSpace(),
                idxrange_glob_tor2d,
                KOKKOS_LAMBDA(IdxTor2D const idx_tor2d) {
                    double hat_Ai = mass(iion);
                    double B_norm_point = B_norm(idx_tor2d);
                    coeff_alpha(idx_tor2d) += hat_Ai * density_sptor2D(iion, idx_tor2d)
                                              / (B_norm_point * B_norm_point);
                });
    });
    SplineTor2DMem coeff_alpha_spline_alloc(get_spline_idx_range(spline_builder_tor2d));
    SplineTor2D coeff_alpha_spline(get_field(coeff_alpha_spline_alloc));
    spline_builder_tor2d(
            coeff_alpha_spline,
            get_const_field(coeff_alpha)); // coeff_alpha_spline are the coefficients
    // of the spline representation of the values given by coeff_alpha.

    //--> \beta(\rho,\theta,t) = 0 in the case of full kinetic electrons
    DFieldMemTor2D coeff_beta_alloc(idxrange_glob_tor2d);
    DFieldTor2D coeff_beta(get_field(coeff_beta_alloc));
    ddc::parallel_fill(coeff_beta, 0.);
    SplineTor2DMem coeff_beta_spline_alloc(get_spline_idx_range(spline_builder_tor2d));
    SplineTor2D coeff_beta_spline(get_field(coeff_beta_spline_alloc));
    spline_builder_tor2d(
            coeff_beta_spline,
            get_const_field(coeff_beta)); // coeff_beta_spline are the coefficients
    // of the spline representation of the values given by coeff_beta.
    steady_clock::time_point const end_init_poisson_coeffs = steady_clock::now();
    double const time_init_poisson_coeffs
            = std::chrono::duration<double>(end_init_poisson_coeffs - start_init_poisson_coeffs)
                      .count();

    //--> Initialisation of the Poisson solver LHS
    //EB//Constructor is currently causing memory issues
    steady_clock::time_point const start_init_poisson_lhs = steady_clock::now();
    PoissonSolver const poisson_solver(
            get_const_field(coeff_alpha_spline),
            get_const_field(coeff_beta_spline),
            mapping_2d,
            spline_evaluator_tor2d);
    steady_clock::time_point const end_init_poisson_lhs = steady_clock::now();
    double const time_init_poisson_lhs
            = std::chrono::duration<double>(end_init_poisson_lhs - start_init_poisson_lhs).count();


    //--> Initialisation of the Poisson solver RHS
    steady_clock::time_point const start_init_poisson_rhs = steady_clock::now();
    DFieldMemTor2D rhs_alloc(idxrange_glob_tor2d);
    DFieldTor2D rhs(get_field(rhs_alloc));

    SplineVparBuilder const builder_vpar(idxrange_glob_vpar);
    SplineMuBuilder const builder_mu(idxrange_glob_mu);
    DFieldMemV2D const quadrature_coeffs(
            neumann_spline_quadrature_coefficients<
                    Kokkos::DefaultExecutionSpace>(idxrange_glob_v2d, builder_vpar, builder_mu));
    DFieldMemV2D local_quadrature_coeffs(idxrange_loc_v2d);
    ddc::parallel_deepcopy(get_field(local_quadrature_coeffs), quadrature_coeffs[idxrange_loc_v2d]);

    BstarTokamAxi Bstars_QNrhs_builder(get_const_field(B_norm));
    ChargeDensityCalculatorTokamAxi const charge_density_calculator(
            MPI_COMM_WORLD,
            get_const_field(local_quadrature_coeffs),
            Bstars_QNrhs_builder);
    SplineTor2DMem rhs_spline_alloc(get_spline_idx_range(spline_builder_tor2d));
    SplineTor2D rhs_spline = get_field(rhs_spline_alloc);

    steady_clock::time_point const end_init_poisson_rhs = steady_clock::now();
    double const time_init_poisson_rhs
            = std::chrono::duration<double>(end_init_poisson_rhs - start_init_poisson_rhs).count();


    //----------------------------------------------
    // Algorithm
    //----------------------------------------------
    // ---> Algorithm time loop
    ddc::expose_to_pdi("iter_start", iter_globsimu);
    if (rank == 0) {
        ddc::PdiEvent("write_fixed_quantities");
    }

    DFieldTor2D_host B_norm_host = get_field(B_norm_alloc_host);
    ddc::parallel_deepcopy(B_norm_host, B_norm);
    if (rank == 0) {
        ddc::PdiEvent("write_Bnorm").with("B_norm", B_norm_host);
    }

    double time_algo(0.);
    double time_write(0.);

    int iter_run = 0;
    for (; iter_run < nbiter + 1; ++iter_run) {
        if (rank == 0) {
            cout << "iter_run = " << iter_run << " ; time_simu = " << time_globsimu << endl;
        }

        steady_clock::time_point const start_algo = steady_clock::now();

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
        dPhi_drho(ddcHelper::get<Rho_cov>(gradPhi_cov));
        dPhi_dtheta(ddcHelper::get<Theta_cov>(gradPhi_cov));
        ddc::parallel_fill(
                ddcHelper::get<Phi_cov>(gradPhi_cov),
                0.0); //[NB] Axisymmetric assumption

        //  Advection in vpar direction on dt/0.5
        //------------------------------------------------------
        // --> Computation of the advection field for vpar advection
        advection_field_vpar(advecfield_vpar, gradPhi_cov);
        //VG//ddc::print_type_info(std::cout << std::scientific, get_const_field(advecfield_vpar));
        //VG//std::cout << std::scientific << "Advecfield_vpar = " << get_const_field(advecfield_vpar);

        // --> Advection in vpar direction on dt/0.5
        advection_vpar(
                fdistribu_sptor2Dv2D_tor2Dsplit,
                advecfield_vpar,
                0.5 * deltat,
                get_const_field(advecfield_vpar_deriv_vpar_min),
                get_const_field(advecfield_vpar_deriv_vpar_max));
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
        advection_field_tor2d(advecfield_tor2d, gradPhi_cov);
        //VG//ddc::print(std::cout << std::scientific, get_const_field(ddcHelper::get<Rho>(advecfield_tor2d)));

        // ---> Advection in (r,theta) direction on dt
        // [TODO] Check if the fact to impose 0 at the (0,0) point for the advection field is OK
        DVector<R, Z> advecfield_tor2d_centre(mapping_2d.o_point());
        advection_tor2d(
                fdistribu_spv2Dtor2D_v2Dsplit,
                advecfield_tor2d,
                advecfield_tor2d_centre,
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
        advection_vpar(
                fdistribu_sptor2Dv2D_tor2Dsplit,
                advecfield_vpar,
                0.5 * deltat,
                get_const_field(advecfield_vpar_deriv_vpar_min),
                get_const_field(advecfield_vpar_deriv_vpar_max));

        // [TODO] Compute the three fluid moments
        //VG//ComputeFluidMoments(
        //VG//        density_sptor2D,
        //VG//        mean_velocity_sptor2D,
        //VG//        temperature_sptor2D,
        //VG//        magnetic_field,
        //VG//        fdistribu_sptor2Dv2D_tor2Dsplit);

        //---------------------------------------------------------------
        // Collision operator on dt
        //---------------------------------------------------------------
        if (nbstep_collisions != -1 && iter_run % nbstep_collisions == 0) {
            if (rank == 0) {
                std::cout << iter_run << "- Collision operator" << std::endl;
            }
            (*collision_operator)(fdistribu_sptor2Dv2D_tor2Dsplit, deltat);
        }

        //[TODO] Check if transpose can be avoided
        //---------------------------------------------------------------
        // Get the values of allfdistribu on the V2DDistributed layout
        //---------------------------------------------------------------
        transpose(
                Kokkos::DefaultExecutionSpace(),
                fdistribu_spv2Dtor2D_v2Dsplit,
                get_const_field(fdistribu_sptor2Dv2D_tor2Dsplit));

        charge_density_calculator(rhs, get_const_field(fdistribu_spv2Dtor2D_v2Dsplit));

        //---------------------------------------------------------------
        // Poisson solver
        //---------------------------------------------------------------
        Kokkos::Profiling::pushRegion("PoissonSolver");
        spline_builder_tor2d(rhs_spline, get_const_field(rhs));
        //EB// The function passed to poisson_solver is evaluated on CPU
        EvaluatorCall tmp_spline_evaluator(spline_evaluator_tor2d, get_const_field(rhs_spline));
        poisson_solver(tmp_spline_evaluator, electrostatic_potential);
        Kokkos::Profiling::popRegion();

        //---------------------------------------------------------------
        // Get the values of allfdistribu on the Tor2DDistributed layout
        //---------------------------------------------------------------
        transpose(
                Kokkos::DefaultExecutionSpace(),
                fdistribu_sptor2Dv2D_tor2Dsplit,
                get_const_field(fdistribu_spv2Dtor2D_v2Dsplit));


        steady_clock::time_point const end_algo = steady_clock::now();
        time_algo += std::chrono::duration<double>(end_algo - start_algo).count();


        //----------------------------------------------
        // Save in I/O file
        //----------------------------------------------
        steady_clock::time_point const start_write = steady_clock::now();
        if ((iter_run % nbstep_diag == 0) && (iter_run > 0)) {
            iter_saved = iter_saved + 1;
            if (iter_run < nbiter + 1) {
                ddc::parallel_deepcopy(electrostatic_potential_host, electrostatic_potential);
                if (rank == 0) {
                    std::cout << " ---> Save changed quantities not distributed at iteration "
                              << iter_saved << " for time " << time_globsimu << std::endl;
                    ddc::PdiEvent("write_notdistrib_changed_quantities")
                            .with("time_saved", time_globsimu)
                            .with("iter_saved", iter_saved)
                            .with("density_sptor2D", density_sptor2D_host)
                            .with("temperature_sptor2D", temperature_sptor2D_host)
                            .with("Upar_sptor2D", Upar_sptor2D_host)
                            .with("electrostatic_potential_tor2D", electrostatic_potential_host);
                }
            }
            if ((iter_run % nbstep_fdistribu == 0) || (iter_run == nbiter)) {
                ddc::parallel_deepcopy(
                        fdistribu_sptor2Dv2D_tor2Dsplit_host,
                        fdistribu_sptor2Dv2D_tor2Dsplit);
                if (rank == 0) {
                    std::cout << " ---> Save distribution function at iteration " << iter_saved
                              << " for time " << time_globsimu << std::endl;
                }
                ddc::PdiEvent("write_changed_quantities")
                        .with("iter_saved", iter_saved)
                        .with("fdistribu_sptor2Dv2D", fdistribu_sptor2Dv2D_tor2Dsplit_host);
            }
        }
        steady_clock::time_point const end_write = steady_clock::now();
        time_write += std::chrono::duration<double>(end_write - start_write).count();

        time_globsimu = time_globsimu + deltat;
        iter_globsimu = iter_globsimu + 1;
    }

    if (rank == 0) {
        std::cout << " - Reading time : " << time_read << "s\n";
        std::cout << " - Initialisation time : " << std::endl;
        std::cout << "     - Distribution functions  : " << time_init_fdistribu << "s\n";
        std::cout << "     - Electrostatic potential : " << time_init_elecpotential << "s\n";
        std::cout << "     - Advections              : " << time_init_advection << "s\n";
        std::cout << "     - Collisions              : " << time_init_collisions << "s\n";
        std::cout << "     - Poisson solver coeffs   : " << time_init_poisson_coeffs << "s\n";
        std::cout << "     - Poisson solver_lhs      : " << time_init_poisson_lhs << "s\n";
        std::cout << "     - Poisson solver_rhs      : " << time_init_poisson_rhs << "s\n";
        std::cout << " - Algorithm time (nbiter = " << nbiter << ") : " << time_algo << "s\n";
        std::cout << " - Writing time : " << time_write << "s\n";
    }

    PDI_finalize();

    MPI_Finalize();

    PC_tree_destroy(&conf_pdi);

    PC_tree_destroy(&conf_gyselax);

    return EXIT_SUCCESS;
}
