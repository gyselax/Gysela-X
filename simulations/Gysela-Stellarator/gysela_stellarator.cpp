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
 * - Line ~568: Adapt Vlasov advection field operators (AdvecFieldTor2D) for 5D geometry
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
#include "aliases_coordtransform_stellarator.hpp"
#include "batched_curl.hpp"
#include "batched_perp_projection.hpp"
#include "bsl_advection_1d.hpp"
#include "bsl_advection_polar.hpp"
#include "central_fdm_partial_derivatives.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "discrete_poloidal_cs_spline_mapping.hpp"
#include "euler.hpp"
#include "geometry_stellarator.hpp"
#include "gradient_creator.hpp"
#include "input.hpp"
#include "io_helpers.hpp"
#include "lie_poisson_bracket.hpp"
#include "mpi_layout_stellarator.hpp"
#include "mpi_scope_guard.hpp"
#include "mpitransposealltoall.hpp"
#include "neumann_spline_quadrature.hpp"
#include "non_uniform_interpolation_points.hpp"
#include "operators_stellarator.hpp"
#include "output.hpp"
#include "paraconfpp.hpp"
#include "rk4.hpp"
#include "simpson_quadrature.hpp"
#include "species_info.hpp"
#include "species_init.hpp"
#include "spline_definitions_stellarator.hpp"
#include "spline_polar_foot_finder.hpp"
#include "static_tensors.hpp"
#include "tensor.hpp"
#include "tor3Dvpar_vlasovsolver.hpp"
#include "transpose.hpp"

using std::cerr;
using std::cout;
using std::endl;
using std::chrono::steady_clock;
using namespace stellarator_operators;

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
    int max_runs;

    // Input filenames
    std::string initconfig_filename;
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
    SplineTor2DInterpolator spline_interpolator_tor2d;
    SplineVparInterpolator spline_interpolator_vpar;
};

struct VlasovOperators
{
    AdvecFieldVpar advection_field_vpar;
    //AdvecFieldTor2D advection_field_tor2d;
    EulerBuilder characteristic_timestepper;
    AdvectionVpar advection_vpar;
    //AdvectionTor2D advection_tor2d;
    Tor3DVparVlasovSolver vlasov_solver;
};

struct MagneticConfigData
{
    DFieldMemTor1_host safety_factor_tor1_alloc_host;
    DVectorFieldMemTor3D<Rho, Theta, Phi> B_contra_alloc;
    DVectorFieldTor3D<Rho, Theta, Phi> B_contra;
    DFieldMemTor3D B_norm_alloc;
    DFieldTor3D B_norm;
    DVectorFieldMem<IdxRangeTor3D, VectorIndexSet<Rho, Theta, Phi>> curlb_contra_alloc;
    DVectorField<IdxRangeTor3D, VectorIndexSet<Rho, Theta, Phi>> curlb_contra;
    DFieldMemTor3D b_dot_curlb_alloc;
    DFieldTor3D b_dot_curlb;
    DVectorFieldMem<IdxRangeTor3D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradB_cov_alloc;
    DVectorField<IdxRangeTor3D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradB_cov;
    DVectorFieldMem<IdxRangeTor3D, VectorIndexSet<Rho, Theta, Phi>> curlB_perp_contra_alloc;
    DVectorField<IdxRangeTor3D, VectorIndexSet<Rho, Theta, Phi>> curlB_perp_contra;
    DVectorFieldMemSpTor3DVpar<Rho, Theta, Phi> Bstar_contra_alloc;
    DVectorFieldSpTor3DVpar<Rho, Theta, Phi> Bstar_contra;
};

// A structure containing information required to initialise the MappingData
// But which can be deallocated after the initialisation
struct MappingDataTmp
{
    DFieldMemTor3D_host R_coord_alloc_host;
    DFieldMemTor3D_host Z_coord_alloc_host;
};

using ToroidalToCartesianMetricTensorEvaluator
        = MetricTensorEvaluator<Tor3DToXYZ, Coord<Rho, Theta, Phi>>;

struct MappingData
{
    DVectorFieldMem<IdxRangeBSTor3D, VectorIndexSet<X, Y, Z>> spline_XYZ_alloc;
    DFieldMemTor3D jacobian_alloc;
    Tor3DToXYZ mapping;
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
    double const time_diag = PCpp_double(conf_gyselax, ".Output.dt_diag");
    params.nbstep_diag = int(time_diag / params.deltat);
    double const time_fdistribu = PCpp_double(conf_gyselax, ".Output.dt_fdistribu");
    params.nbstep_fdistribu = int(time_fdistribu / params.deltat);
    params.max_runs = static_cast<int>(PCpp_int(conf_gyselax, ".Input.max_runs"));

    // Extract input filenames
    params.initconfig_filename = PCpp_string(conf_gyselax, ".Input.initconfig_filename");
    params.fdistribu_filename = PCpp_string(conf_gyselax, ".Input.fdistribu_filename");

    if (rank == 0) {
        cout << "Input configuration file name: " << params.initconfig_filename << endl;
        cout << "Input fdistribu file name: " << params.fdistribu_filename << endl;
    }

    return params;
}

void expose_filenames_to_pdi(SimulationParams const& params)
{
    int64_t initconfig_filename_size = params.initconfig_filename.size();
    int64_t fdistribu_filename_size = params.fdistribu_filename.size();
    PDI_multi_expose(
            "ReadFileNames",
            "initconfig_filename_size",
            &initconfig_filename_size,
            PDI_OUT,
            "initconfig_filename",
            params.initconfig_filename.c_str(),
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
    IdxRangeTor1 idxrange_glob_tor1 = init_bsplines_and_mesh<
            GridTor1,
            BSplinesTor1,
            SplineInterpPointsTor1>(conf_gyselax, "tor1");
    IdxRangeTor2 idxrange_glob_tor2 = init_bsplines_and_mesh<
            GridTor2,
            BSplinesTor2,
            SplineInterpPointsTor2>(conf_gyselax, "tor2");
    IdxRangeTor3 idxrange_glob_tor3 = init_bsplines_and_mesh<
            GridTor3,
            BSplinesTor3,
            SplineInterpPointsTor3>(conf_gyselax, "tor3");
    IdxRangeVpar idxrange_glob_vpar = init_bsplines_and_mesh<
            GridVpar,
            BSplinesVpar,
            SplineInterpPointsVpar>(conf_gyselax, "vpar");
    IdxRangeMu const idxrange_glob_mu = init_mesh_idx_range<GridMu>(conf_gyselax, "mu");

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
    // Construct all spline operators
    // - Tor2D builder/evaluator: 2D (Tor1, Tor2) for metric tensor and mapping construction
    // - Vpar builder/evaluator: 1D batched over the 5D split domain (Sp, Tor1, Tor2, Tor3, Mu)
    return SplineOperators {
            SplineTor2DInterpolator(IdxRangeTor2D(mesh.idxrange_glob_sptor3Dv2D)),
            SplineVparInterpolator(ddc::select<GridVpar>(mesh.idxrange_sptor3Dv2D_tor3Dsplit))};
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
    expose_mesh_to_pdi("grid_mu", IdxRangeMu(mesh.idxrange_glob_sptor3Dv2D));
}

std::tuple<MagneticConfigData, MappingDataTmp> read_magnetic_config(MeshData const& mesh)
{
    MagneticConfigData mag_config {};
    MappingDataTmp mapping_data {};
    IdxRangeTor3D idxrange_tor3d(mesh.idxrange_glob_sptor3Dv2D);
    mapping_data.R_coord_alloc_host = DFieldMemTor3D_host(idxrange_tor3d);
    mapping_data.Z_coord_alloc_host = DFieldMemTor3D_host(idxrange_tor3d);
    mag_config.safety_factor_tor1_alloc_host
            = DFieldMemTor1_host(IdxRangeTor1(mesh.idxrange_glob_sptor3Dv2D));
    mag_config.B_contra_alloc = DVectorFieldMemTor3D<Rho, Theta, Phi>(idxrange_tor3d);

    auto B_contra_alloc_host = ddcHelper::create_mirror_view_and_copy(
            Kokkos::DefaultHostExecutionSpace(),
            get_field(mag_config.B_contra_alloc));

    ddc::PdiEvent("read_initial_config")
            .with("R_coord", mapping_data.R_coord_alloc_host)
            .with("Z_coord", mapping_data.Z_coord_alloc_host)
            .with("B_tor1_contra", ddcHelper::get<Rho>(B_contra_alloc_host))
            .with("B_tor2_contra", ddcHelper::get<Theta>(B_contra_alloc_host))
            .with("B_tor3_contra", ddcHelper::get<Phi>(B_contra_alloc_host))
            .with("safety_factor_tor1", mag_config.safety_factor_tor1_alloc_host);

    ddcHelper::deepcopy(get_field(mag_config.B_contra_alloc), get_const_field(B_contra_alloc_host));

    mag_config.B_contra = DVectorFieldTor3D<Rho, Theta, Phi>(get_field(mag_config.B_contra_alloc));

    return std::make_tuple(std::move(mag_config), std::move(mapping_data));
}

MappingData initialise_mapping_and_metric(
        MeshData const& mesh,
        SplineOperators const& splines,
        MagneticConfigData const& mag_config,
        MappingDataTmp const& mapping_data_tmp)
{
    ddc::NullExtrapolationRule extrapolation_placeholder;
    //AcrossTheOriginExtrapolationRule<BSplinesTor1, BSplinesTor2> extrapolation_tor1_min;
    //ddc::ConstantExtrapolationRule<Tor1, Tor2, Tor3> extrapolation_tor1_max(
    //        ddc::coordinate(IdxRangeTor1(mesh.idxrange_glob_sptor3Dv2D).back()));
    IdxRangeTor3D idxrange_tor3d(mesh.idxrange_glob_sptor3Dv2D);
    SplineTor3DInterpolator
            interpolator_3d(idxrange_tor3d, extrapolation_placeholder, extrapolation_placeholder);

    // Build (X, Y, Z)(tor3D)
    DVectorFieldMem<IdxRangeTor3D, VectorIndexSet<X, Y, Z>> XYZ_coord_alloc(
            get_idx_range(mapping_data_tmp.R_coord_alloc_host));
    DVectorField<IdxRangeTor3D, VectorIndexSet<X, Y, Z>> XYZ_coord = get_field(XYZ_coord_alloc);

    ddc::parallel_deepcopy(
            ddcHelper::get<Z>(XYZ_coord),
            get_field(mapping_data_tmp.Z_coord_alloc_host));

    auto R_coord_alloc = ddc::create_mirror_view_and_copy(
            Kokkos::DefaultExecutionSpace(),
            get_field(mapping_data_tmp.R_coord_alloc_host));
    DConstFieldTor3D R_coord = get_const_field(R_coord_alloc);

    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idxrange_tor3d,
            KOKKOS_LAMBDA(IdxTor3D idx) {
                double zeta = ddc::coordinate(ddc::select<GridTor3>(idx));
                ddcHelper::get<X>(XYZ_coord)(idx) = R_coord(idx) * Kokkos::cos(zeta);
                ddcHelper::get<Y>(XYZ_coord)(idx) = -R_coord(idx) * Kokkos::sin(zeta);
            });

    // Build 3D interpolation coefficients for X, Y, Z
    DVectorFieldMem<IdxRangeBSTor3D, VectorIndexSet<X, Y, Z>> spline_XYZ_alloc(
            get_spline_idx_range(interpolator_3d.get_builder()));

    interpolator_3d.get_builder()(
            ddcHelper::get<X>(spline_XYZ_alloc),
            get_const_field(ddcHelper::get<X>(XYZ_coord)));
    interpolator_3d.get_builder()(
            ddcHelper::get<Y>(spline_XYZ_alloc),
            get_const_field(ddcHelper::get<Y>(XYZ_coord)));
    interpolator_3d.get_builder()(
            ddcHelper::get<Z>(spline_XYZ_alloc),
            get_const_field(ddcHelper::get<Z>(XYZ_coord)));

    Tor3DToXYZ mapping(get_const_field(spline_XYZ_alloc), interpolator_3d.get_evaluator());

    ToroidalToCartesianMetricTensorEvaluator get_metric(mapping);

    DFieldMemTor3D jacobian_alloc("jacobian", idxrange_tor3d);
    DFieldTor3D jacobian = get_field(jacobian_alloc);

    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idxrange_tor3d,
            KOKKOS_LAMBDA(IdxTor3D const idx) {
                auto const coord_point = ddc::coordinate(idx);
                jacobian(idx) = mapping.jacobian(coord_point);
            });


    return {std::move(spline_XYZ_alloc),
            std::move(jacobian_alloc),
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
    mag_config.B_norm_alloc = DFieldMemTor3D(get_idx_range(mag_config.B_contra_alloc));
    mag_config.B_norm = DFieldTor3D(get_field(mag_config.B_norm_alloc));
    // TODO: compute B_norm

    CentralFDMPartialDerivativeCreator<IdxRangeTor3D, Tor1> const creator_partial_derivative_tor1;
    CentralFDMPartialDerivativeCreator<IdxRangeTor3D, Tor2> const creator_partial_derivative_tor2;
    CentralFDMPartialDerivativeCreator<IdxRangeTor3D, Tor3> const creator_partial_derivative_tor3;
    GradientCreator gradient_cov(
            creator_partial_derivative_tor1,
            creator_partial_derivative_tor2,
            creator_partial_derivative_tor3);
    gradient_cov(mag_config.gradB_cov, get_const_field(mag_config.B_norm));
    BatchedCurl curl_contra(
            creator_partial_derivative_tor1,
            creator_partial_derivative_tor2,
            creator_partial_derivative_tor3,
            mapping_data.mapping,
            mapping_data.get_metric);

    // Compute curl(b) where b = B/|B|
    mag_config.curlb_contra_alloc = DVectorFieldMem<
            IdxRangeTor3D,
            VectorIndexSet<
                    Rho,
                    Theta,
                    Phi>>("curlb_contra", IdxRangeTor3D(mesh.idxrange_glob_sptor3Dv2D));
    mag_config.curlb_contra = get_field(mag_config.curlb_contra_alloc);

    // Create temporary field for unit vector b = B / |B|
    DVectorFieldMem<IdxRangeTor3D, VectorIndexSet<Rho, Theta, Phi>>
            b_contra_alloc("b_contra", IdxRangeTor3D(mesh.idxrange_glob_sptor3Dv2D));
    DVectorField<IdxRangeTor3D, VectorIndexSet<Rho, Theta, Phi>> b_contra
            = get_field(b_contra_alloc);

    // Fill b_contra with normalised B
    DConstFieldTor3D const& B_norm_proxy = get_const_field(mag_config.B_norm);
    DVectorConstFieldTor3D<Rho, Theta, Phi> const& B_contra_proxy = mag_config.B_contra;
    const std::source_location location_b = std::source_location::current();
    ddc::parallel_for_each(
            location_b.function_name(),
            Kokkos::DefaultExecutionSpace(),
            IdxRangeTor3D(mesh.idxrange_glob_sptor3Dv2D),
            KOKKOS_LAMBDA(IdxTor3D idx) {
                double inv_B_norm = 1.0 / B_norm_proxy(idx);
                ddcHelper::get<Rho>(b_contra)(idx)
                        = ddcHelper::get<Rho>(B_contra_proxy)(idx) * inv_B_norm;
                ddcHelper::get<Theta>(b_contra)(idx)
                        = ddcHelper::get<Theta>(B_contra_proxy)(idx) * inv_B_norm;
                ddcHelper::get<Phi>(b_contra)(idx)
                        = ddcHelper::get<Phi>(B_contra_proxy)(idx) * inv_B_norm;
            });

    // Compute curl(b)
    curl_contra(mag_config.curlb_contra, get_const_field(b_contra));

    // Compute covariant coordinates of gradB
    mag_config.gradB_cov_alloc
            = DVectorFieldMem<IdxRangeTor3D, VectorIndexSet<Tor1_cov, Tor2_cov, Tor3_cov>>(
                    IdxRangeTor3D(mesh.idxrange_glob_sptor3Dv2D));
    mag_config.gradB_cov
            = DVectorField<IdxRangeTor3D, VectorIndexSet<Tor1_cov, Tor2_cov, Tor3_cov>>(
                    get_field(mag_config.gradB_cov_alloc));

    // Compute curlB_perp_contra = curl(B) - b * (b . curl(B))
    DVectorFieldMem<IdxRangeTor3D, VectorIndexSet<Rho, Theta, Phi>>
            curlB_contra_alloc("curlB_contra", IdxRangeTor3D(mesh.idxrange_glob_sptor3Dv2D));
    DVectorField<IdxRangeTor3D, VectorIndexSet<Rho, Theta, Phi>> curlB_contra
            = get_field(curlB_contra_alloc);
    curl_contra(curlB_contra, get_const_field(mag_config.B_contra));

    mag_config.curlB_perp_contra_alloc = DVectorFieldMemTor3D<
            Rho,
            Theta,
            Phi>("curlB_perp_contra", IdxRangeTor3D(mesh.idxrange_glob_sptor3Dv2D));
    mag_config.curlB_perp_contra = get_field(mag_config.curlB_perp_contra_alloc);
    BatchedPerpProjection<IdxRangeTor3D, Tor3DToXYZ, ToroidalToCartesianMetricTensorEvaluator>
            op_perp_projection(
                    mapping_data.mapping,
                    mapping_data.get_metric,
                    get_const_field(mag_config.B_contra),
                    get_const_field(mag_config.B_norm));

    op_perp_projection(mag_config.curlB_perp_contra, get_const_field(curlB_contra));
}

std::optional<DFieldSpTor3DV2D> read_distribution_function(
        MeshData const& mesh,
        SimulationParams const& params,
        int rank)
{
    int64_t iter_globsimu;
    double time_globsimu;
    int64_t id_run;
    int64_t id_diag;
    int64_t id_fdistribu;
    int64_t iter_fdistribu;
    DFieldMemSpTor3DV2D_host fdistribu_sptor3Dv2D_tor3Dsplit_host(
            mesh.idxrange_sptor3Dv2D_tor3Dsplit);
    PDI_expose_idx_range(mesh.idxrange_sptor3Dv2D_tor3Dsplit, "local_fdistribu");
    expose_mesh_to_pdi("local_tor1", IdxRangeTor1(mesh.idxrange_sptor3Dv2D_tor3Dsplit));
    expose_mesh_to_pdi("local_tor2", IdxRangeTor2(mesh.idxrange_sptor3Dv2D_tor3Dsplit));
    expose_mesh_to_pdi("local_tor3", IdxRangeTor3(mesh.idxrange_sptor3Dv2D_tor3Dsplit));
    ddc::PdiEvent("read_fdistribu")
            .with("id_run", id_run)
            .with("id_diag", id_diag)
            .with("id_fdistribu", id_fdistribu)
            .with("iter_glob", iter_globsimu)
            .with("time_fdistribu", time_globsimu)
            .with("iter_fdistribu", iter_fdistribu)
            .with("fdistribu", fdistribu_sptor3Dv2D_tor3Dsplit_host);

    id_run += 1;

    // Check if the number of restart has not been reached and stop the simulation if it is the case
    if (id_run > params.max_runs) {
        if (rank == 0) {
            cout << "\n END OF SIMULATION: The maximum number of runs (" << params.max_runs
                 << ") has been reached." << endl;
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

VlasovOperators initialise_vlasov_solver(
        MeshData const& mesh,
        SplineOperators const& splines,
        MappingData const& mapping_data,
        MagneticConfigData const& mag_config,
        BstarOp const& Bstar,
        MPITransposeAllToAll<Tor3DSplit, V2DTor3DSplit> const& transpose)
{
    // TODO: Adapt advection field operators for 5D geometry
    // AdvecFieldVpar/AdvecFieldTor2D expect Tor2D fields but mag_config now uses Tor3D
    AdvecFieldVpar advection_field_vpar(
            mapping_data.mapping,
            get_const_field(mag_config.B_contra),
            get_const_field(mapping_data.jacobian_alloc),
            get_const_field(mag_config.gradB_cov),
            Bstar);
    //AdvecFieldTor2D [[maybe_unused]] advection_field_tor2d(
    //        mapping_data.mapping,
    //        get_const_field(mag_config.B_contra),
    //        get_const_field(mag_config.gradB_cov),
    //        get_const_field(mag_config.Bstar_contra));

    EulerBuilder characteristic_timestepper;

    // TODO: Adapt for 5D geometry - type mismatches with 4D Vlasov solver
    // Create a vpar advection operator
    // ERROR: PreallocatableSplineInterpolator has 5D types (IdxRangeSpTor3DV2D) but AdvectionVpar expects 4D
    AdvectionVpar advection_vpar(splines.spline_interpolator_vpar, characteristic_timestepper);

    // Create a (tor1,tor2) advection operator
    // ERROR: IdxRangeSpV2DTor3D (5D) doesn't match IdxRangeAdvecTor2D (4D) expected by SplineTor2DFootFinder
    /*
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
    AdvectionTor2D advection_tor2d(
            splines.spline_builder_tor2d,
            splines.spline_evaluator_tor2d,
            find_feet,
            mapping_data.mapping_2d);
*/

    // Initialisation of the Vlasov solver
    // ERROR: Multiple type mismatches - expects 4D types (IdxRangeSpTor2DMuAdvecVpar, Tor2DSplit, V2DSplit)
    //        but has 5D types (IdxRangeSpTor3DMuAdvecVpar, Tor3DSplit, V2DTor3DSplit)
    Tor3DVparVlasovSolver vlasov_solver(advection_field_vpar, advection_vpar, transpose);
    //advection_field_tor2d,
    //advection_tor2d);
    return {std::move(advection_field_vpar),
            //std::move(advection_field_tor2d),
            std::move(characteristic_timestepper),
            std::move(advection_vpar),
            //std::move(advection_tor2d),
            std::move(vlasov_solver)};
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
        BstarOp,
        MappingData,
        std::optional<DFieldSpTor3DV2D>,
        DFieldMemSpTor3D,
        DFieldMemTor3D,
        std::optional<Tor3DVparVlasovSolver>>
init_simulation(ConfigHandles const& configs, int rank, SimulationParams const& params)
{
    // Initialise mesh and MPI transpose
    auto [mesh, transpose] = initialise_mesh_and_MPI_transpose(configs.conf_gyselax, rank, params);

    // Initialise splines
    SplineOperators splines = initialise_splines(mesh);
    expose_mesh_to_pdi(mesh);

    // Read magnetic configuration
    auto [mag_config, mapping_data_tmp] = read_magnetic_config(mesh);

    // Initialise mapping and metric
    MappingData mapping_data
            = initialise_mapping_and_metric(mesh, splines, mag_config, mapping_data_tmp);

    // Compute B_norm, gradB, and Bstar
    compute_B_norm_and_gradB(mag_config, mapping_data, mesh);
    BstarOp
            Bstar(mapping_data.mapping,
                  mapping_data.get_metric,
                  get_const_field(mag_config.B_contra),
                  get_const_field(mag_config.B_norm),
                  get_const_field(mag_config.curlb_contra),
                  get_const_field(mag_config.b_dot_curlb));

    // Read distribution function (optional)
    std::optional<DFieldSpTor3DV2D> fdistribu_opt = read_distribution_function(mesh, params, rank);

    // Read density
    DFieldMemSpTor3D density = read_density(mesh);

    // Read electrostatic potential
    DFieldMemTor3D electrostatic_potential = read_electrostatic_potential(mesh);

    // Initialise Vlasov solver
    // WARNING: Vlasov solver not yet adapted for 5D stellarator geometry
    std::optional<Tor3DVparVlasovSolver> vlasov_solver = std::nullopt;
    if (rank == 0) {
        std::cerr << "WARNING: Vlasov solver initialisation not yet adapted for 5D geometry. "
                  << "Returning empty solver.\n";
    }

    return std::make_tuple(
            std::move(mesh),
            std::move(transpose),
            std::move(splines),
            std::move(mag_config),
            std::move(Bstar),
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
    MpiScopeGuard mpi_scope(argc, argv);
    Kokkos::ScopeGuard kokkos_scope(argc, argv);
    ddc::ScopeGuard ddc_scope(argc, argv);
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
    PDI_expose("mpi_rank", &rank, PDI_OUT);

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
          Bstar,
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

    return EXIT_SUCCESS;
}
