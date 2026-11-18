// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>
#include <limits>

#include <ddc/ddc.hpp>

#include "batched_curl.hpp"
#include "batched_perp_projection.hpp"
#include "ddc_aliases.hpp"
#include "ddc_aliases_tokamaxi.hpp"
#include "divergence_tokamaxi.hpp"
#include "geometry_tokamaxi.hpp"
#include "io_helpers.hpp"
#include "l_norm_tools.hpp"
#include "magnetconfig_tokamaxi.hpp"


void read_B_contra(
        DVectorFieldMemTor2D<Rho, Theta, Phi>& B_contra_alloc,
        IdxRangeTor2D const& idxrange_Bfield,
        bool logical_PDIplot_CS)
{
    B_contra_alloc = DVectorFieldMemTor2D<Rho, Theta, Phi>("B_contra", idxrange_Bfield);

    auto B_contra_alloc_host = ddcHelper::create_mirror_view_and_copy(
            Kokkos::DefaultHostExecutionSpace(),
            get_field(B_contra_alloc));

    ddc::PdiEvent("read_B_contra")
            .with("B_tor1_contra", ddcHelper::get<Rho>(B_contra_alloc_host))
            .with("B_tor2_contra", ddcHelper::get<Theta>(B_contra_alloc_host))
            .with("B_tor3_contra", ddcHelper::get<Phi>(B_contra_alloc_host));

    ddcHelper::deepcopy(get_field(B_contra_alloc), get_const_field(B_contra_alloc_host));

    if (logical_PDIplot_CS) {
        PDI_PlotCS(ddcHelper::get<Rho>(get_field(B_contra_alloc)), "B_contra_rho");
        PDI_PlotCS(ddcHelper::get<Theta>(get_field(B_contra_alloc)), "B_contra_theta");
        PDI_PlotCS(ddcHelper::get<Phi>(get_field(B_contra_alloc)), "B_contra_phi");
        PDI_SaveCS(ddcHelper::get<Rho>(get_field(B_contra_alloc)), "B_contra_rho");
        PDI_SaveCS(ddcHelper::get<Theta>(get_field(B_contra_alloc)), "B_contra_theta");
        PDI_SaveCS(ddcHelper::get<Phi>(get_field(B_contra_alloc)), "B_contra_phi");
    }
}


void read_equilibrium_profiles(
        DFieldMemSpTor2D& density_alloc,
        DFieldMemSpTor2D& temperature_alloc,
        DFieldMemSpTor2D& parallel_momentum_alloc,
        IdxRangeSpTor2D const& idxrange)
{
    // Initialise equilibrium fields
    density_alloc = DFieldMemSpTor2D("density_init_sptor2D", idxrange);
    temperature_alloc = DFieldMemSpTor2D("temperature_init_sptor2D", idxrange);
    parallel_momentum_alloc = DFieldMemSpTor2D("parallel_momentum_init_sptor2D", idxrange);

    // Create mirror views and copy data from device to host
    auto density_alloc_host = ddc::create_mirror_view_and_copy(get_field(density_alloc));
    auto temperature_alloc_host = ddc::create_mirror_view_and_copy(get_field(temperature_alloc));
    auto parallel_momentum_alloc_host
            = ddc::create_mirror_view_and_copy(get_field(parallel_momentum_alloc));

    // Read equilibrium data from PDI
    ddc::PdiEvent("read_equilibrium_profiles")
            .with("density_equil", density_alloc_host)
            .with("temperature_equil", temperature_alloc_host)
            .with("parallel_momentum_equil", parallel_momentum_alloc_host);

    ddc::parallel_deepcopy(get_field(density_alloc), get_const_field(density_alloc_host));
    ddc::parallel_deepcopy(get_field(temperature_alloc), get_const_field(temperature_alloc_host));
    ddc::parallel_deepcopy(
            get_field(parallel_momentum_alloc),
            get_const_field(parallel_momentum_alloc_host));
}


void compute_divB(
        DFieldTor2D divB,
        IdxRangeTor2D const& idxrange_B,
        MappingData const& mapping_data,
        IPartialDerivativeCreator<IdxRangeTor2D, Rho> const& creator_partial_derivative_rho,
        IPartialDerivativeCreator<IdxRangeTor2D, Theta> const& creator_partial_derivative_theta,
        DVectorConstFieldTor2D<Rho, Theta, Phi> const& B_contra,
        bool logical_PDI_plotCS)
{
    //-------------------------------------------------------------------
    // Computation of divergence of B
    //-------------------------------------------------------------------
    DivergenceContravariantTokamAxi divergence_contra(
            creator_partial_derivative_rho,
            creator_partial_derivative_theta,
            get_const_field(mapping_data.jacobian));
    divergence_contra(divB, get_const_field(B_contra));
    if (logical_PDI_plotCS) {
        PDI_PlotCS(divB, "divB");
        PDI_SaveCS(divB, "divB");
    }
}


void check_divB(DConstFieldTor2D const divB)
{
    auto divB_host = ddc::create_mirror_view_and_copy(divB);

    double divB_min = std::numeric_limits<double>::max();
    double divB_max = std::numeric_limits<double>::lowest();
    double divB_max_abs = 0.0;

    ddc::host_for_each(get_idx_range(divB_host), [&](IdxTor2D const idx) {
        double val = divB_host(idx);
        divB_min = std::min(divB_min, val);
        divB_max = std::max(divB_max, val);
        divB_max_abs = std::max(divB_max_abs, std::abs(val));
    });

    std::cout << "divB: min = " << divB_min << ", max = " << divB_max
              << ", max_abs = " << divB_max_abs << std::endl;

    if (divB_max_abs > 1.e-6) {
        std::cerr << "WARNING: divB maximum absolute value (" << divB_max_abs
                  << ") is greater than 1.e-6" << std::endl;
    }
}


MagnetConfigData initialise_magnetic_config(
        IdxRangeSpTor2D const& idxrange_glob_sptor2d,
        MappingData const& mapping_data,
        IPartialDerivativeCreator<IdxRangeTor2D, Rho> const& creator_partial_derivative_rho,
        IPartialDerivativeCreator<IdxRangeTor2D, Theta> const& creator_partial_derivative_theta,
        IPartialDerivativeCreator<IdxRangeTor2D, Phi> const& creator_partial_derivative_phi,
        GradientCreator<IdxRangeTor2D, Rho, Theta, Phi> const& creator_gradient,
        bool logical_PDI_plotCS)
{
    MagnetConfigData magnetconfig_data {};

    BatchedCurl op_curl_contra(
            creator_partial_derivative_rho,
            creator_partial_derivative_theta,
            creator_partial_derivative_phi,
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian);

    IdxRangeTor2D const idxrange_glob_tor2d(idxrange_glob_sptor2d);
    IdxRangeTor1 const idxrange_glob_tor1(idxrange_glob_sptor2d);

    //----------------------------------------------
    // - Read and initialise magnetic configuration and initial equilibrium profiles, i.e
    // -- B contravariant components
    // -- density (defined externally)
    // -- temperature (defined externally)
    //----------------------------------------------
    read_B_contra(magnetconfig_data.B_contra_alloc, idxrange_glob_tor2d, false);
    magnetconfig_data.B_contra = get_field(magnetconfig_data.B_contra_alloc);

    read_equilibrium_profiles(
            magnetconfig_data.density_init_sptor2D_alloc,
            magnetconfig_data.temperature_init_sptor2D_alloc,
            magnetconfig_data.parallel_momentum_init_sptor2D_alloc,
            idxrange_glob_sptor2d);
    magnetconfig_data.density_init_sptor2D
            = get_field(magnetconfig_data.density_init_sptor2D_alloc);
    magnetconfig_data.temperature_init_sptor2D
            = get_field(magnetconfig_data.temperature_init_sptor2D_alloc);
    magnetconfig_data.parallel_momentum_init_sptor2D
            = get_field(magnetconfig_data.parallel_momentum_init_sptor2D_alloc);

    //-------------------------------------------------------------------
    // Pre-computation of norm of B
    //-------------------------------------------------------------------
    magnetconfig_data.B_norm_alloc = DFieldMemTor2D("B_norm", idxrange_glob_tor2d);
    magnetconfig_data.B_norm = get_field(magnetconfig_data.B_norm_alloc);
    norm(Kokkos::DefaultExecutionSpace(),
         magnetconfig_data.B_norm,
         mapping_data.get_metric_tor3d_to_cartesian,
         get_const_field(magnetconfig_data.B_contra));
    if (logical_PDI_plotCS) {
        PDI_PlotCS(magnetconfig_data.B_norm, "B_norm");
    }

    //-------------------------------------------------------------------
    // Pre-computation of Grad B
    //-------------------------------------------------------------------
    magnetconfig_data.gradB_cov_alloc = DVectorFieldMem<
            IdxRangeTor2D,
            VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>("gradB_cov", idxrange_glob_tor2d);
    magnetconfig_data.gradB_cov = get_field(magnetconfig_data.gradB_cov_alloc);
    creator_gradient(magnetconfig_data.gradB_cov, get_const_field(magnetconfig_data.B_norm));

    //-------------------------------------------------------------------
    // Check how divergence of B is far from 0
    //-------------------------------------------------------------------
    std::cout << "Compute divergence of B..." << std::endl;
    DFieldMemTor2D divB_alloc("divB", idxrange_glob_tor2d);
    DFieldTor2D divB = get_field(divB_alloc);
    compute_divB(
            divB,
            idxrange_glob_tor2d,
            mapping_data,
            creator_partial_derivative_rho,
            creator_partial_derivative_theta,
            get_const_field(magnetconfig_data.B_contra),
            logical_PDI_plotCS);
    std::cout << "Divergence of B check completed." << std::endl;
    check_divB(get_const_field(divB));

    //-------------------------------------------------------------------
    // Pre-computation of contravariant components of curl(b)
    //  where b = B/|B|
    //-------------------------------------------------------------------
    magnetconfig_data.b_dot_curlb_alloc = DFieldMemTor2D("b_dot_curlb", idxrange_glob_tor2d);
    magnetconfig_data.b_dot_curlb = get_field(magnetconfig_data.b_dot_curlb_alloc);

    //--> Create temporary field for unit vector b = B / |B|
    DVectorFieldMemTor2D<Rho, Theta, Phi> b_contra_alloc("b_contra", idxrange_glob_tor2d);
    DVectorFieldTor2D<Rho, Theta, Phi> b_contra = get_field(b_contra_alloc);

    //--> Fill b_contra with the contravariant components of the normalised B
    DConstFieldTor2D const& B_norm_proxy = get_const_field(magnetconfig_data.B_norm);
    DVectorConstFieldTor2D<Rho, Theta, Phi> const& B_contra_proxy = magnetconfig_data.B_contra;
    const std::source_location location_b = std::source_location::current();
    ddc::parallel_for_each(
            location_b.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idxrange_glob_tor2d,
            KOKKOS_LAMBDA(IdxTor2D idx) {
                double inv_B_norm = 1.0 / B_norm_proxy(idx);
                ddcHelper::get<Rho>(b_contra)(idx)
                        = ddcHelper::get<Rho>(B_contra_proxy)(idx) * inv_B_norm;
                ddcHelper::get<Theta>(b_contra)(idx)
                        = ddcHelper::get<Theta>(B_contra_proxy)(idx) * inv_B_norm;
                ddcHelper::get<Phi>(b_contra)(idx)
                        = ddcHelper::get<Phi>(B_contra_proxy)(idx) * inv_B_norm;
            });

    //--> Compute curl(b)
    magnetconfig_data.curlb_contra_alloc
            = DVectorFieldMemTor2D<Rho, Theta, Phi>("curlb_contra", idxrange_glob_tor2d);
    magnetconfig_data.curlb_contra = get_field(magnetconfig_data.curlb_contra_alloc);
    op_curl_contra(magnetconfig_data.curlb_contra, get_const_field(b_contra));

    //-------------------------------------------------------------------
    // Pre-computation of b.curl(b)
    //-------------------------------------------------------------------
    magnetconfig_data.b_dot_curlb_alloc = DFieldMemTor2D("b_dot_curlb", idxrange_glob_tor2d);
    magnetconfig_data.b_dot_curlb = get_field(magnetconfig_data.b_dot_curlb_alloc);
    DFieldTor2D b_dot_curlb = magnetconfig_data.b_dot_curlb;

    ToroidalToCartesianMetricTensorEvaluator const& get_metric_proxy
            = mapping_data.get_metric_tor3d_to_cartesian;
    DVectorFieldTor2D<Rho, Theta, Phi> const& curlb_contra_proxy = magnetconfig_data.curlb_contra;
    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idxrange_glob_tor2d,
            KOKKOS_LAMBDA(IdxTor2D const idx) {
                b_dot_curlb(idx) = scalar_product(
                                           get_metric_proxy(idx),
                                           B_contra_proxy(idx),
                                           curlb_contra_proxy(idx))
                                   / B_norm_proxy(idx);
            });

    if (logical_PDI_plotCS) {
        PDI_PlotCS((magnetconfig_data.b_dot_curlb), "b_dot_curlb");
        PDI_SaveCS((magnetconfig_data.b_dot_curlb), "b_dot_curlb");
    }

    //-------------------------------------------------------------------
    // Pre-computation of contravariant components of curlB_perp
    //  (perpendicular component of curlB)
    //-------------------------------------------------------------------
    //--> Computation of contravariant components of curlB (curl of B)
    DVectorFieldMemTor2D<Rho, Theta, Phi> curlB_contra_alloc("curlB_contra", idxrange_glob_tor2d);
    DVectorFieldTor2D<Rho, Theta, Phi> curlB_contra = get_field(curlB_contra_alloc);
    op_curl_contra(curlB_contra, get_const_field(magnetconfig_data.B_contra));
    if (logical_PDI_plotCS) {
        PDI_PlotCS(ddcHelper::get<Rho>(curlB_contra), "curlB_contra_rho");
        PDI_PlotCS(ddcHelper::get<Theta>(curlB_contra), "curlB_contra_theta");
        PDI_PlotCS(ddcHelper::get<Phi>(curlB_contra), "curlB_contra_phi");
    }

    //--> Computation of contravariant components of curlB_perp
    magnetconfig_data.curlB_perp_contra_alloc
            = DVectorFieldMemTor2D<Rho, Theta, Phi>("curlB_perp_contra", idxrange_glob_tor2d);
    magnetconfig_data.curlB_perp_contra = get_field(magnetconfig_data.curlB_perp_contra_alloc);
    BatchedPerpProjection<
            IdxRangeTor2D,
            ToroidalAxiToCartesianMapping,
            ToroidalToCartesianMetricTensorEvaluator>
            op_perp_projection(
                    mapping_data.mapping_tor3d_to_cartesian,
                    mapping_data.get_metric_tor3d_to_cartesian,
                    get_const_field(magnetconfig_data.B_contra),
                    get_const_field(magnetconfig_data.B_norm));

    op_perp_projection(magnetconfig_data.curlB_perp_contra, get_const_field(curlB_contra));

    if (logical_PDI_plotCS) {
        PDI_PlotCS(
                ddcHelper::get<Rho>(magnetconfig_data.curlB_perp_contra),
                "curlB_perp_contra_rho");
        PDI_PlotCS(
                ddcHelper::get<Theta>(magnetconfig_data.curlB_perp_contra),
                "curlB_perp_contra_theta");
        PDI_PlotCS(
                ddcHelper::get<Phi>(magnetconfig_data.curlB_perp_contra),
                "curlB_perp_contra_phi");
        PDI_SaveCS(
                ddcHelper::get<Rho>(magnetconfig_data.curlB_perp_contra),
                "curlB_perp_contra_rho");
        PDI_SaveCS(
                ddcHelper::get<Theta>(magnetconfig_data.curlB_perp_contra),
                "curlB_perp_contra_theta");
        PDI_SaveCS(
                ddcHelper::get<Phi>(magnetconfig_data.curlB_perp_contra),
                "curlB_perp_contra_phi");
    }

    return magnetconfig_data;
}
