/**
 * @file gysela_stellarator.cpp
 * @brief Main simulation file for Gysela-Stellarator: 5D gyrokinetic simulation for stellarator geometry
 * 
 * @author Virginie Grandgirard, Emily Bourne, Thomas Padioleau, Philipp Krah
 * @date 2026-02-24
 * 
 * @todo TODO Summary:
 * 
 * Remaining TODOs:
 * - Line ~51: Adapt metric tensor!
 * - Line ~401: Adapt mapping to full 3D stellarator geometry where R,Z depend on Tor3 (phi)
 * - Line ~459: Implement gradient_cov for 3D stellarator geometry (gradB computation)
 * - Line ~473: Compute Bstar contravariant components in the general 3D case
 * - Line ~568: Adapt Vlasov advection field operators (AdvecFieldVpar/AdvecFieldTor2D) for 5D geometry
 * - Implement the actual simulation time-stepping loop 
 */

// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>
#include <optional>
#include <sstream>

#include <ddc/ddc.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "advection_field_vpar.hpp"
#include "bsl_advection_1d.hpp"
#include "bsl_advection_polar.hpp"
#include "central_fdm_partial_derivatives.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "discrete_to_cartesian.hpp"
#include "euler.hpp"
#include "geometry_stellarator.hpp"
#include "input.hpp"
#include "lie_poisson_bracket.hpp"
#include "mpitransposealltoall.hpp"
#include "neumann_spline_quadrature.hpp"
#include "non_uniform_interpolation_points.hpp"
#include "output.hpp"
#include "paraconfpp.hpp"
#include "spline_definitions_stellarator.hpp"
// #include "polarpoissonlikesolver.hpp"
#include "pred_corr.hpp"
#include "rk4.hpp"
#include "simpson_quadrature.hpp"
#include "species_info.hpp"
#include "species_init.hpp"
#include "spline_interpolator_2d.hpp"
#include "spline_polar_foot_finder.hpp"
#include "static_tensors.hpp"
#include "tensor.hpp"
#include "toroidal_metric_tensor_evaluator.hpp"
#include "toroidal_to_cartesian.hpp"
#include "transpose.hpp"
#include "vpartor2dvpar_vlasovsolver.hpp"

using std::cerr;
using std::cout;
using std::endl;
using std::chrono::steady_clock;
using namespace vlasov_vpar2dvpar;

namespace {

struct ConfigHandles
{
    PC_tree_t conf_gyselax;
    PC_tree_t conf_pdi;
};

/**
 * @brief Consolidated simulation parameters including filenames, parameters of the algorithm etc.
 */
struct SimulationParams
{
    // Algorithm parameters
    double deltat;
    int nbiter;
    int nbstep_collisions;
    int nbstep_diag;
    int nbstep_fdistribu;
    int max_restart;

    // Input filenames
    std::string initconfig_filename;
    std::string diags_filename;
    std::string fdistribu_filename;
};

struct MeshData
{
    IdxRangeSpTor3DV2D idxrange_glob_sptor3Dv2D;
    IdxRangeSpTor3DV2D idxrange_sptor3Dv2D_tor3Dsplit;
    IdxRangeSpV2DTor3D idxrange_spv2Dtor3D_v2Dsplit;
};

struct SplineOperators
{
    SplineTor2DBuilder spline_builder_tor2d;
    SplineTor2DEvaluator spline_evaluator_tor2d;
    SplineTor2DEvaluator_host spline_evaluator_tor2d_host;
    SplineVparBuilder spline_builder_vpar;
    SplineVparEvaluator spline_eval_vpar;
};

struct MagneticConfigData
{
    DFieldMemTor3D_host R_coord_alloc_host;
    DFieldMemTor3D_host Z_coord_alloc_host;
    DFieldMemTor3D_host B_norm_alloc_host;
    DFieldMemTor1_host safety_factor_tor1_alloc_host;
    DVectorFieldMemTor3D_host<Rho, Theta, Phi> B_contra_alloc_host;
    DVectorFieldTor3D<Rho, Theta, Phi> B_contra;
    DFieldMemTor3D B_norm_alloc;
    DFieldTor3D B_norm;
    DVectorFieldMem<IdxRangeTor3D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradB_cov_alloc;
    DVectorField<IdxRangeTor3D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradB_cov;
    DVectorFieldMemSpTor3DVpar<Rho, Theta, Phi> Bstar_contra_alloc;
    DVectorFieldSpTor3DVpar<Rho, Theta, Phi> Bstar_contra;
};

using ToroidalToCartesianMapping = ToroidalToCartesian<Curvilinear2DToRZ>;
using ToroidalToCartesianMetricTensorEvaluator
        = MetricTensorEvaluator<ToroidalToCartesianMapping, Coord<Rho, Theta, Phi>>;

struct MappingData
{
    SplineTor2DMem spline_R_alloc;
    SplineTor2DMem spline_Z_alloc;
    Curvilinear2DToRZ mapping_2d;
    ToroidalToCartesianMapping mapping;
    ToroidalToCartesianMetricTensorEvaluator get_metric;
};

ConfigHandles parse_config_files(int argc, char** argv)
{
    ConfigHandles configs {};
    configs.conf_gyselax = PC_parse_path(argv[1]);
    configs.conf_pdi = PC_parse_path(argv[2]);
    PC_errhandler(PC_NULL_HANDLER);
    return configs;
}

SimulationParams extract_simulation_params(PC_tree_t conf_gyselax, int rank)
{
    SimulationParams params {};

    // Extract algorithm parameters
    params.nbstep_collisions = static_cast<int>(PCpp_int(conf_gyselax, ".Collisions.nbstep_coll"));
    params.deltat = PCpp_double(conf_gyselax, ".Algorithm.deltat");
    params.nbiter = static_cast<int>(PCpp_int(conf_gyselax, ".Algorithm.nbiter"));
    double const time_diag = PCpp_double(conf_gyselax, ".Output.time_diag");
    params.nbstep_diag = int(time_diag / params.deltat);
    double const time_fdistribu = PCpp_double(conf_gyselax, ".Output.time_fdistribu");
    params.nbstep_fdistribu = int(time_fdistribu / params.deltat);
    params.max_restart = static_cast<int>(PCpp_int(conf_gyselax, ".Input.max_restart"));

    // Extract input filenames
    params.initconfig_filename = PCpp_string(conf_gyselax, ".Input.initconfig_filename");
    params.diags_filename = PCpp_string(conf_gyselax, ".Input.diags_filename");
    params.fdistribu_filename = PCpp_string(conf_gyselax, ".Input.fdistribu_filename");

    if (rank == 0) {
        cout << "Input configuration file name: " << params.initconfig_filename << endl;
        cout << "Input diagnostics file name: " << params.diags_filename << endl;
        cout << "Input fdistribu file name: " << params.fdistribu_filename << endl;
    }

    return params;
}

void expose_filenames_to_pdi(SimulationParams const& params)
{
    int64_t initconfig_filename_size = params.initconfig_filename.size();
    int64_t diags_filename_size = params.diags_filename.size();
    int64_t fdistribu_filename_size = params.fdistribu_filename.size();
    PDI_multi_expose(
            "ReadFileNames",
            "initconfig_filename_size",
            &initconfig_filename_size,
            PDI_OUT,
            "initconfig_filename",
            params.initconfig_filename.c_str(),
            PDI_OUT,
            "diags_filename_size",
            &diags_filename_size,
            PDI_OUT,
            "diags_filename",
            params.diags_filename.c_str(),
            PDI_OUT,
            "fdistribu_filename_size",
            &fdistribu_filename_size,
            PDI_OUT,
            "fdistribu_filename",
            params.fdistribu_filename.c_str(),
            PDI_OUT,
            NULL);
}

std::pair<MeshData, MPITransposeAllToAll<Tor3DSplit, V2DTor3DSplit>>
initialise_mesh_and_MPI_transpose(PC_tree_t conf_gyselax, int rank, SimulationParams const& params)
{
    MeshData mesh;

    IdxRangeSp idxrange_glob_kinsp = init_kinetic_species();

    // Read breakpoints and grid via PDI and deduce the IdxRange of each direction
    IdxRangeTor1 idxrange_glob_tor1 = init_spline_dependent_idx_range<
            GridTor1,
            BSplinesTor1,
            SplineInterpPointsR>(conf_gyselax, "tor1");
    IdxRangeTor2 idxrange_glob_tor2 = init_spline_dependent_idx_range<
            GridTor2,
            BSplinesTor2,
            SplineInterpPointsTor2>(conf_gyselax, "tor2");
    IdxRangeTor3 idxrange_glob_tor3 = init_spline_dependent_idx_range<
            GridTor3,
            BSplinesTor3,
            SplineInterpPointsTor3>(conf_gyselax, "tor3");
    IdxRangeVpar idxrange_glob_vpar = init_spline_dependent_idx_range<
            GridVpar,
            BSplinesVpar,
            SplineInterpPointsVpar>(conf_gyselax, "vpar");
    IdxRangeMu idxrange_glob_mu = init_spline_dependent_idx_range<
            GridMu,
            BSplinesMu,
            SplineInterpPointsMu>(conf_gyselax, "mu");

    if (params.nbstep_collisions != -1) {
        int Nvpar(idxrange_glob_vpar.size());
        int Nmu(idxrange_glob_mu.size());
        if ((Nvpar < 128 || Nmu < 48) && (rank == 0)) {
            std::cout << "Nvpar = " << Nvpar << " must be greater than 127." << std::endl;
            std::cout << "Nmu = " << Nmu << " must be greater than 48." << std::endl;
            std::exit(EXIT_FAILURE);
        }
    }

    // Deduction of the useful global IdxRange for 5D
    mesh.idxrange_glob_sptor3Dv2D = IdxRangeSpTor3DV2D(
            idxrange_glob_kinsp,
            idxrange_glob_tor1,
            idxrange_glob_tor2,
            idxrange_glob_tor3,
            idxrange_glob_vpar,
            idxrange_glob_mu);

    // Initialise transpose
    MPITransposeAllToAll<Tor3DSplit, V2DTor3DSplit>
            transpose(mesh.idxrange_glob_sptor3Dv2D, MPI_COMM_WORLD);
    mesh.idxrange_sptor3Dv2D_tor3Dsplit = transpose.get_local_idx_range<Tor3DSplit>();
    mesh.idxrange_spv2Dtor3D_v2Dsplit = transpose.get_local_idx_range<V2DTor3DSplit>();
    return {mesh, std::move(transpose)};
}

SplineOperators initialise_splines(MeshData const& mesh)
{
    // Extrapolation rules for (Tor1, Tor2) splines
    AcrossTheOriginExtrapolationRule<BSplinesTor1, BSplinesTor2> extrapolation_tor1_min(
            ddc::coordinate(IdxRangeTor1(mesh.idxrange_glob_sptor3Dv2D).front()));
    ddc::ConstantExtrapolationRule<Tor1, Tor2> extrapolation_tor1_max(
            ddc::coordinate(IdxRangeTor1(mesh.idxrange_glob_sptor3Dv2D).back()));
    ddc::PeriodicExtrapolationRule<Tor2> extrapolation_tor2;

    // Extrapolation rules for Vpar splines
    ddc::ConstantExtrapolationRule<Vpar> extrapol_vpar_min(
            ddc::coordinate(IdxRangeVpar(mesh.idxrange_glob_sptor3Dv2D).front()));
    ddc::ConstantExtrapolationRule<Vpar> extrapol_vpar_max(
            ddc::coordinate(IdxRangeVpar(mesh.idxrange_glob_sptor3Dv2D).back()));

    // Construct all spline operators
    // - Tor2D builder/evaluator: 2D (Tor1, Tor2) for metric tensor and mapping construction
    // - Vpar builder/evaluator: 1D batched over the 5D split domain (Sp, Tor1, Tor2, Tor3, Mu)
    return SplineOperators {
            SplineTor2DBuilder(IdxRangeTor2D(mesh.idxrange_glob_sptor3Dv2D)),
            SplineTor2DEvaluator(
                    extrapolation_tor1_min,
                    extrapolation_tor1_max,
                    extrapolation_tor2,
                    extrapolation_tor2),
            SplineTor2DEvaluator_host(
                    extrapolation_tor1_min,
                    extrapolation_tor1_max,
                    extrapolation_tor2,
                    extrapolation_tor2),
            SplineVparBuilder(ddc::select<GridVpar>(mesh.idxrange_sptor3Dv2D_tor3Dsplit)),
            SplineVparEvaluator(extrapol_vpar_min, extrapol_vpar_max)};
}

void expose_mesh_to_pdi(MeshData const& mesh)
{
    expose_mesh_to_pdi(
            "breakpoints_tor1",
            ddc::discrete_space<BSplinesTor1>().break_point_domain());
    expose_mesh_to_pdi("grid_tor1", IdxRangeTor1(mesh.idxrange_glob_sptor3Dv2D));
    expose_mesh_to_pdi(
            "breakpoints_tor2",
            ddc::discrete_space<BSplinesTor2>().break_point_domain());
    expose_mesh_to_pdi("grid_tor2", IdxRangeTor2(mesh.idxrange_glob_sptor3Dv2D));
    expose_mesh_to_pdi(
            "breakpoints_tor3",
            ddc::discrete_space<BSplinesTor3>().break_point_domain());
    expose_mesh_to_pdi("grid_tor3", IdxRangeTor3(mesh.idxrange_glob_sptor3Dv2D));
    expose_mesh_to_pdi(
            "breakpoints_vpar",
            ddc::discrete_space<BSplinesVpar>().break_point_domain());
    expose_mesh_to_pdi("grid_vpar", IdxRangeVpar(mesh.idxrange_glob_sptor3Dv2D));
    expose_mesh_to_pdi("breakpoints_mu", ddc::discrete_space<BSplinesMu>().break_point_domain());
    expose_mesh_to_pdi("grid_mu", IdxRangeMu(mesh.idxrange_glob_sptor3Dv2D));
}

MagneticConfigData read_magnetic_config(MeshData const& mesh)
{
    MagneticConfigData mag_config {};
    IdxRangeTor3D idxrange_tor3d(mesh.idxrange_glob_sptor3Dv2D);
    mag_config.R_coord_alloc_host = DFieldMemTor3D_host(idxrange_tor3d);
    mag_config.Z_coord_alloc_host = DFieldMemTor3D_host(idxrange_tor3d);
    mag_config.B_norm_alloc_host = DFieldMemTor3D_host(idxrange_tor3d);
    mag_config.safety_factor_tor1_alloc_host
            = DFieldMemTor1_host(IdxRangeTor1(mesh.idxrange_glob_sptor3Dv2D));
    mag_config.B_contra_alloc_host = DVectorFieldMemTor3D_host<Rho, Theta, Phi>(idxrange_tor3d);

    ddc::PdiEvent("read_magnetic_config")
            .with("R_coord", mag_config.R_coord_alloc_host)
            .with("Z_coord", mag_config.Z_coord_alloc_host)
            .with("B_tor1_contra", ddcHelper::get<Rho>(mag_config.B_contra_alloc_host))
            .with("B_tor2_contra", ddcHelper::get<Theta>(mag_config.B_contra_alloc_host))
            .with("B_tor3_contra", ddcHelper::get<Phi>(mag_config.B_contra_alloc_host))
            .with("B_norm", mag_config.B_norm_alloc_host)
            .with("safety_factor_tor1", mag_config.safety_factor_tor1_alloc_host);

    auto B_contra_alloc = ddcHelper::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(mag_config.B_contra_alloc_host));

    mag_config.B_contra = DVectorFieldTor3D<Rho, Theta, Phi>(get_field(B_contra_alloc));

    return mag_config;
}

MappingData initialise_mapping_and_metric(
        MeshData const& mesh,
        SplineOperators const& splines,
        MagneticConfigData const& mag_config)
{
    // Build 2D spline coefficients for R and Z
    SplineTor2DMem spline_R_alloc(get_spline_idx_range(splines.spline_builder_tor2d));
    SplineTor2DMem spline_Z_alloc(get_spline_idx_range(splines.spline_builder_tor2d));
    SplineTor2D spline_R = get_field(spline_R_alloc);
    SplineTor2D spline_Z = get_field(spline_Z_alloc);

    // R_coord and Z_coord are 3D (rho, theta, phi).
    // Take a 2D (rho, theta) slice at the first toroidal angle for the 2D mapping.
    // TODO: Adapt mapping to full 3D stellarator geometry where R,Z depend on phi.
    Idx<GridTor3> idx_tor3_first = IdxRangeTor3(mesh.idxrange_glob_sptor3Dv2D).front();
    IdxRangeTor2D idxrange_tor2d(mesh.idxrange_glob_sptor3Dv2D);
    DFieldMemTor2D_host R_coord_2d_host(idxrange_tor2d);
    DFieldMemTor2D_host Z_coord_2d_host(idxrange_tor2d);
    ddc::parallel_deepcopy(
            get_field(R_coord_2d_host),
            get_field(mag_config.R_coord_alloc_host)[idx_tor3_first]);
    ddc::parallel_deepcopy(
            get_field(Z_coord_2d_host),
            get_field(mag_config.Z_coord_alloc_host)[idx_tor3_first]);

    auto R_coord_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(R_coord_2d_host));
    auto Z_coord_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(Z_coord_2d_host));

    splines.spline_builder_tor2d(spline_R, get_const_field(R_coord_alloc));
    splines.spline_builder_tor2d(spline_Z, get_const_field(Z_coord_alloc));

    IdxRangeTor1 idx_range_tor1_centre(
            IdxRangeTor1(mesh.idxrange_glob_sptor3Dv2D).front(),
            IdxStepTor1(1));
    IdxRangeTor2D idx_range_glob_singular_point(
            idx_range_tor1_centre,
            IdxRangeTor2(mesh.idxrange_glob_sptor3Dv2D));

    Curvilinear2DToRZ mapping_2d(
            get_const_field(spline_R_alloc),
            get_const_field(spline_Z_alloc),
            splines.spline_evaluator_tor2d,
            idx_range_glob_singular_point);

    ddc::init_discrete_space<PolarBSplinesTor1Tor2>(mapping_2d);

    ToroidalToCartesianMapping mapping(mapping_2d);
    ToroidalToCartesianMetricTensorEvaluator get_metric(mapping);

    return {std::move(spline_R_alloc),
            std::move(spline_Z_alloc),
            std::move(mapping_2d),
            std::move(mapping),
            std::move(get_metric)};
}

void compute_B_norm_and_gradB(
        MagneticConfigData& mag_config,
        MappingData const& mapping_data,
        MeshData const& mesh)
{
    // B_norm is already read from the NetCDF file in read_magnetic_config.
    // Allocate device memory and copy from host.
    mag_config.B_norm_alloc = DFieldMemTor3D(get_idx_range(mag_config.B_norm_alloc_host));
    mag_config.B_norm = DFieldTor3D(get_field(mag_config.B_norm_alloc));
    ddc::parallel_deepcopy(mag_config.B_norm, get_field(mag_config.B_norm_alloc_host));

    mag_config.gradB_cov_alloc
            = DVectorFieldMem<IdxRangeTor3D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>(
                    IdxRangeTor3D(mesh.idxrange_glob_sptor3Dv2D));
    mag_config.gradB_cov = DVectorField<IdxRangeTor3D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>(
            get_field(mag_config.gradB_cov_alloc));
    // TODO: Adapt gradient_cov for 3D stellarator geometry
    // CentralFDMPartialDerivativeCreator<IdxRangeTor3D, Rho> const creator_partial_derivative_rho;
    // CentralFDMPartialDerivativeCreator<IdxRangeTor3D, Theta> const creator_partial_derivative_theta;
    // GradientCov gradient_cov(creator_partial_derivative_rho, creator_partial_derivative_theta);
    // gradient_cov(mag_config.gradB_cov, get_const_field(mag_config.B_norm));
}

void compute_Bstar(MagneticConfigData& mag_config, MeshData const& mesh)
{
    IdxRangeSpTor3DVpar idxrange_glob_Bstar(mesh.idxrange_glob_sptor3Dv2D);
    mag_config.Bstar_contra_alloc
            = DVectorFieldMemSpTor3DVpar<Rho, Theta, Phi>(idxrange_glob_Bstar);
    mag_config.Bstar_contra
            = DVectorFieldSpTor3DVpar<Rho, Theta, Phi>(get_field(mag_config.Bstar_contra_alloc));
    //[TODO] Replace by the computation of Bstar contravariant components in a more general case
    /*
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_glob_Bstar,
            KOKKOS_LAMBDA(IdxSpTor3DVpar const idx_Bstar) {
                IdxTor3D idx_B(idx_Bstar);
                ddcHelper::get<Rho>(mag_config.Bstar_contra)(idx_Bstar)
                        = ddcHelper::get<Rho>(mag_config.B_contra)(idx_B);
                ddcHelper::get<Theta>(mag_config.Bstar_contra)(idx_Bstar)
                        = ddcHelper::get<Theta>(mag_config.B_contra)(idx_B);
                ddcHelper::get<Phi>(mag_config.Bstar_contra)(idx_Bstar)
                        = ddcHelper::get<Phi>(mag_config.B_contra)(idx_B);
            });
*/
}

std::optional<DFieldSpTor3DV2D> read_distribution_function(
        MeshData const& mesh,
        SimulationParams const& params,
        int rank)
{
    int64_t iter_globsimu;
    double time_globsimu;
    int32_t nb_restart;
    int64_t iter_fdistribu;
    DFieldMemSpTor3DV2D_host fdistribu_sptor3Dv2D_tor3Dsplit_host(
            mesh.idxrange_sptor3Dv2D_tor3Dsplit);
    PDI_expose_idx_range(mesh.idxrange_sptor3Dv2D_tor3Dsplit, "local_fdistribu");
    ddc::PdiEvent("read_fdistribu")
            .with("nb_restart", nb_restart)
            .with("iter_glob", iter_globsimu)
            .with("time_fdistribu", time_globsimu)
            .with("iter_fdistribu", iter_fdistribu)
            .with("fdistribu", fdistribu_sptor3Dv2D_tor3Dsplit_host);
    nb_restart = nb_restart + 1;

    // Check if the number of restart has not been reached and stop the simulation if it is the case
    if (nb_restart > params.max_restart) {
        if (rank == 0) {
            cout << "\n END OF SIMULATION: The maximum number of restarts (" << params.max_restart
                 << ") has been reached. \n"
                 << endl;
        }
        return std::nullopt;
    }

    auto fdistribu_tn_sptor3Dv2D_tor3Dsplit_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(fdistribu_sptor3Dv2D_tor3Dsplit_host));
    return DFieldSpTor3DV2D(get_field(fdistribu_tn_sptor3Dv2D_tor3Dsplit_alloc));
}

DFieldMemSpTor3D read_density(MeshData const& mesh)
{
    int64_t iter_diags;
    IdxRangeSpTor3D idxrange_sptor3d(mesh.idxrange_glob_sptor3Dv2D);
    DFieldMemSpTor3D_host density_sptor3D_host(idxrange_sptor3d);
    ddc::PdiEvent("read_density")
            .with("iter_diags", iter_diags)
            .with("density", density_sptor3D_host);

    DFieldMemSpTor3D density(idxrange_sptor3d);
    ddc::parallel_deepcopy(get_field(density), get_field(density_sptor3D_host));
    return density;
}

DFieldMemTor3D read_electrostatic_potential(MeshData const& mesh)
{
    IdxRangeTor3D idxrange_tor3D(mesh.idxrange_glob_sptor3Dv2D);

    int64_t iter_diags;
    DFieldMemTor3D_host electrostatic_potential_host(idxrange_tor3D);
    ddc::PdiEvent("read_potential")
            .with("iter_diags", iter_diags)
            .with("electrostatic_potential", electrostatic_potential_host);

    DFieldMemTor3D electrostatic_potential(idxrange_tor3D);
    ddc::parallel_deepcopy(
            get_field(electrostatic_potential),
            get_field(electrostatic_potential_host));
    return electrostatic_potential;
}

VparTor2DVparVlasovSolver initialise_vlasov_solver(
        MeshData const& mesh,
        SplineOperators const& splines,
        MappingData const& mapping_data,
        MagneticConfigData const& mag_config,
        MPITransposeAllToAll<Tor3DSplit, V2DTor3DSplit> const& transpose)
{
    // TODO: Adapt advection field operators for 5D geometry
    // AdvecFieldVpar/AdvecFieldTor2D expect Tor2D fields but mag_config now uses Tor3D
    /*
    AdvecFieldVpar advection_field_vpar(
            mapping_data.mapping,
            get_const_field(mag_config.B_contra),
            get_const_field(mag_config.Bstar_contra),
            get_const_field(mag_config.gradB_cov));
    AdvecFieldTor2D advection_field_tor2d(
            mapping_data.mapping,
            get_const_field(mag_config.B_contra),
            get_const_field(mag_config.Bstar_contra),
            get_const_field(mag_config.gradB_cov));
    */

    EulerBuilder characteristic_timestepper;

    SplineVparBuilder spline_builder_adv_field_vpar(mesh.idxrange_sptor3Dv2D_tor3Dsplit);
    ddc::ConstantExtrapolationRule<Vpar> extrapol_vpar_min(
            ddc::coordinate(IdxRangeVpar(mesh.idxrange_glob_sptor3Dv2D).front()));
    ddc::ConstantExtrapolationRule<Vpar> extrapol_vpar_max(
            ddc::coordinate(IdxRangeVpar(mesh.idxrange_glob_sptor3Dv2D).back()));
    SplineVparEvaluator spline_eval_adv_field_vpar(extrapol_vpar_min, extrapol_vpar_max);

    using IdxRangeSpTor3DMuAdvecVpar
            = ddc::replace_dim_of_t<IdxRangeSpTor3DV2D, GridVpar, ddc::Deriv<Vpar>>;
    DFieldMem<IdxRangeSpTor3DMuAdvecVpar> advecfield_vpar_deriv_vpar_min_alloc(
            spline_builder_adv_field_vpar.batched_derivs_xmin_domain(
                    mesh.idxrange_sptor3Dv2D_tor3Dsplit));
    DFieldMem<IdxRangeSpTor3DMuAdvecVpar> advecfield_vpar_deriv_vpar_max_alloc(
            spline_builder_adv_field_vpar.batched_derivs_xmax_domain(
                    mesh.idxrange_sptor3Dv2D_tor3Dsplit));
    DField<IdxRangeSpTor3DMuAdvecVpar> advecfield_vpar_deriv_vpar_min(
            advecfield_vpar_deriv_vpar_min_alloc);
    DField<IdxRangeSpTor3DMuAdvecVpar> advecfield_vpar_deriv_vpar_max(
            advecfield_vpar_deriv_vpar_max_alloc);
    ddc::parallel_fill(advecfield_vpar_deriv_vpar_min, 0.0);
    ddc::parallel_fill(advecfield_vpar_deriv_vpar_max, 0.0);

    // TODO: Adapt for 5D geometry - type mismatches with 4D Vlasov solver
    // Create a vpar advection operator
    // ERROR: PreallocatableSplineInterpolator has 5D types (IdxRangeSpTor3DV2D) but AdvectionVpar expects 4D
    /*
    PreallocatableSplineInterpolator const spline_interpolator_vpar(
            splines.spline_builder_vpar,
            splines.spline_eval_vpar,
            mesh.idxrange_sptor3Dv2D_tor3Dsplit);
    AdvectionVpar advection_vpar(
            spline_interpolator_vpar,
            spline_builder_adv_field_vpar,
            spline_eval_adv_field_vpar,
            characteristic_timestepper);
*/

    // Create a (tor1,tor2) advection operator
    // ERROR: IdxRangeSpV2DTor3D (5D) doesn't match IdxRangeAdvecTor2D (4D) expected by SplineTor2DFootFinder
    /*
    PreallocatableSplineInterpolator2D const spline_interpolator_tor2d(
            splines.spline_builder_tor2d,
            splines.spline_evaluator_tor2d,
            mesh.idxrange_spv2Dtor3D_v2Dsplit);
    RK4Builder const time_stepper;

    Coord<R, Z> mapping2d_centre = mapping_data.mapping_2d.o_point();
    Coord<X_pC, Y_pC> pseudo_cart_mapping2d_centre(
            ddc::get<R>(mapping2d_centre),
            ddc::get<Z>(mapping2d_centre));
    LogicalToPseudoPhysicalMapping logical_to_pseudocartesian_mapping(pseudo_cart_mapping2d_centre);
    SplineTor2DFootFinder find_feet(
            mesh.idxrange_spv2Dtor3D_v2Dsplit,
            time_stepper,
            mapping_data.mapping_2d,
            logical_to_pseudocartesian_mapping,
            splines.spline_builder_tor2d,
            splines.spline_evaluator_tor2d);
    AdvectionTor2D advection_tor2d(spline_interpolator_tor2d, find_feet, mapping_data.mapping_2d);
*/

    // Initialisation of the Vlasov solver
    // ERROR: Multiple type mismatches - expects 4D types (IdxRangeSpTor2DMuAdvecVpar, Tor2DSplit, V2DSplit)
    //        but has 5D types (IdxRangeSpTor3DMuAdvecVpar, Tor3DSplit, V2DTor3DSplit)
    /*
    VparTor2DVparVlasovSolver vlasov_solver(
            advection_field_vpar,
            get_const_field(advecfield_vpar_deriv_vpar_min),
            get_const_field(advecfield_vpar_deriv_vpar_max),
            advection_vpar,
            transpose,
            advection_field_tor2d,
            advection_tor2d);
    return vlasov_solver;
*/
    // Placeholder - uncomment and fix above
    throw std::runtime_error("Vlasov solver initialisation not yet adapted for 5D geometry");
}

/**
 * @brief Initialise all simulation components
 * 
 * This function performs all initialisation steps including:
 * - Mesh and MPI transpose setup
 * - Spline operators
 * - Magnetic configuration and mapping
 * - Distribution function and density reading
 * - Electrostatic potential reading
 * - Vlasov solver initialisation
 * 
 * @param configs Configuration handles for PDI and GyselaX
 * @param rank MPI rank
 * @param params Simulation parameters
 * @return Tuple containing all initialised components: (mesh, transpose, splines, mag_config, mapping_data, fdistribu_opt, density_data, electrostatic_potential_data, vlasov_solver)
 */
std::tuple<
        MeshData,
        MPITransposeAllToAll<Tor3DSplit, V2DTor3DSplit>,
        SplineOperators,
        MagneticConfigData,
        MappingData,
        std::optional<DFieldSpTor3DV2D>,
        DFieldMemSpTor3D,
        DFieldMemTor3D,
        std::optional<VparTor2DVparVlasovSolver>>
init_simulation(ConfigHandles const& configs, int rank, SimulationParams const& params)
{
    // Initialise mesh and MPI transpose
    auto [mesh, transpose] = initialise_mesh_and_MPI_transpose(configs.conf_gyselax, rank, params);

    // Initialise splines
    SplineOperators splines = initialise_splines(mesh);
    expose_mesh_to_pdi(mesh);

    // Read magnetic configuration
    MagneticConfigData mag_config = read_magnetic_config(mesh);

    // Initialise mapping and metric
    MappingData mapping_data = initialise_mapping_and_metric(mesh, splines, mag_config);

    // Compute B_norm, gradB, and Bstar
    compute_B_norm_and_gradB(mag_config, mapping_data, mesh);
    compute_Bstar(mag_config, mesh);

    // Read distribution function (optional)
    std::optional<DFieldSpTor3DV2D> fdistribu_opt = read_distribution_function(mesh, params, rank);

    // Read density
    DFieldMemSpTor3D density = read_density(mesh);

    // Read electrostatic potential
    DFieldMemTor3D electrostatic_potential = read_electrostatic_potential(mesh);

    // Initialise Vlasov solver
    // WARNING: Vlasov solver not yet adapted for 5D stellarator geometry
    std::optional<VparTor2DVparVlasovSolver> vlasov_solver = std::nullopt;
    if (rank == 0) {
        std::cerr << "WARNING: Vlasov solver initialisation not yet adapted for 5D geometry. "
                  << "Returning empty solver.\n";
    }

    return std::make_tuple(
            std::move(mesh),
            std::move(transpose),
            std::move(splines),
            std::move(mag_config),
            std::move(mapping_data),
            std::move(fdistribu_opt),
            std::move(density),
            std::move(electrostatic_potential),
            std::move(vlasov_solver));
}

void print_timing_stats(
        int rank,
        double time_init_magnetconf,
        double time_init_fdistribu,
        double time_init_elecpotential,
        double time_init_vlasov,
        SimulationParams const& params)
{
    if (rank == 0) {
        std::cout << " - Initialisation time : " << std::endl;
        std::cout << "     - Magnetic configuration  : " << time_init_magnetconf << "s\n";
        std::cout << "     - Distribution functions  : " << time_init_fdistribu << "s\n";
        std::cout << "     - Electrostatic potential : " << time_init_elecpotential << "s\n";
        std::cout << "     - Vlasov solver           : " << time_init_vlasov << "s\n";
    }
}

/**
 * @brief Displays the Gysela-Stellarator ASCII art banner and validates command-line arguments.
 * * 
 * @return true if arguments are valid (argc >= 3), false otherwise
 * @note ASCII art was generated using: https://manytools.org/hacker-tools/ascii-banner/
 */
bool gysela_banner(int argc, char** argv, int rank)
{
    constexpr char const* banner = R"(
    
 .d8888b.                             888          Y88b   d88P 
d88P  Y88b                            888           Y88b d88P  
888    888                            888            Y88o88P   
888        888  888 .d8888b   .d88b.  888  8888b.     Y888P    
888  88888 888  888 88K      d8P  Y8b 888     "88b    d888b    
888    888 888  888 "Y8888b. 88888888 888 .d888888   d88888b   
Y88b  d88P Y88b 888      X88 Y8b.     888 888  888  d88P Y88b  
 "Y8888P88  "Y88888  88888P'  "Y8888  888 "Y888888 d88P   Y88b 
                888                                            
           Y8b d88P                                            
            "Y88P"                                                 

 .d8888b.  888             888 888                           888                     
d88P  Y88b 888             888 888                           888                     
Y88b.      888             888 888                           888                     
 "Y888b.   888888  .d88b.  888 888  8888b.  888d888  8888b.  888888  .d88b.  888d888 
    "Y88b. 888    d8P  Y8b 888 888     "88b 888P"       "88b 888    d88""88b 888P"   
      "888 888    88888888 888 888 .d888888 888     .d888888 888    888  888 888     
Y88b  d88P Y88b.  Y8b.     888 888 888  888 888     888  888 Y88b.  Y88..88P 888     
 "Y8888P"   "Y888  "Y8888  888 888 "Y888888 888     "Y888888  "Y888  "Y88P"  888     
                                                                                     
                                                                                                                                                                                                                                                                                
)";
    // ASCII art generated using: https://manytools.org/hacker-tools/ascii-banner/

    // For non-zero ranks, only validate arguments without printing
    if (rank != 0) {
        return argc >= 3;
    }

    // Validate command-line arguments
    if (argc < 3) {
        // Print banner and error message to stderr if arguments are missing
        std::cerr << banner;
        std::cerr << "\nUsage: " << (argc > 0 ? argv[0] : "Gysela-Stellarator")
                  << " <gyselax_config_file> <pdi_config_file>\n"
                  << "Error: Missing required configuration files.\n";
        return false;
    }

    // Print banner to stdout on successful validation
    std::cout << banner;
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    Kokkos::ScopeGuard kokkos_scope(argc, argv);
    ddc::ScopeGuard ddc_scope(argc, argv);
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    /***********************************************************************************/
    // DISPLAY BANNER AND VALIDATE COMMAND-LINE ARGUMENTS
    /***********************************************************************************/
    if (!gysela_banner(argc, argv, rank)) {
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    /***********************************************************************************/
    // READ PARAMS from config files
    /***********************************************************************************/
    ConfigHandles configs = parse_config_files(argc, argv);
    PDI_init(configs.conf_pdi);

    SimulationParams params = extract_simulation_params(configs.conf_gyselax, rank);
    expose_filenames_to_pdi(params);

    /***********************************************************************************
    INITIALISE:
    - Mesh, metric
    - magnetic configuration
    - distribution function
    - electrostatic potential
    - Vlasov solver
    **********************************************************************************/
    steady_clock::time_point const start_init = steady_clock::now();
    auto [mesh,
          transpose,
          splines,
          mag_config,
          mapping_data,
          fdistribu_opt,
          density,
          electrostatic_potential,
          vlasov_solver]
            = init_simulation(configs, rank, params);
    MPI_Barrier(MPI_COMM_WORLD);
    Kokkos::fence();
    steady_clock::time_point const end_init = steady_clock::now();
    double const time_init_total = std::chrono::duration<double>(end_init - start_init).count();
    if (rank == 0) {
        std::cout << " - Total initialisation time : " << time_init_total << "s\n";
    }

    /*********************************************************************************
    RUN SIMULATION
    **********************************************************************************/

    /***********************************************************************************
    // Finalise:
    ************************************************************************************/
    PC_tree_destroy(&configs.conf_pdi);
    PC_tree_destroy(&configs.conf_gyselax);

    PDI_finalize();
    MPI_Finalize();

    return EXIT_SUCCESS;
}
