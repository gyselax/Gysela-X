// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>
#include <limits>

#include <ddc/ddc.hpp>

#include "curl_tokamaxi.hpp"
#include "ddc_aliases_tokamaxi.hpp"
#include "divergence_tokamaxi.hpp"
#include "geometry_tokamaxi.hpp"
#include "io_helpers.hpp"
#include "l_norm_tools.hpp"
#include "magnetconfig_tokamaxi.hpp"


void read_magnetic_field(
        DVectorFieldMemTor2D<Rho, Theta, Phi>& B_contra_alloc,
        DVectorFieldMemTor2D<Rho, Theta, Phi>& mu0J_contra_alloc,
        IdxRangeTor2D const& idxrange_Bfield,
        bool plot_CS)
{
    B_contra_alloc = DVectorFieldMemTor2D<Rho, Theta, Phi>("B_contra", idxrange_Bfield);
    mu0J_contra_alloc = DVectorFieldMemTor2D<Rho, Theta, Phi>("mu0J_contra", idxrange_Bfield);

    auto B_contra_alloc_host = ddcHelper::create_mirror_view_and_copy(
            Kokkos::DefaultHostExecutionSpace(),
            get_field(B_contra_alloc));
    auto mu0J_contra_alloc_host = ddcHelper::create_mirror_view_and_copy(
            Kokkos::DefaultHostExecutionSpace(),
            get_field(mu0J_contra_alloc));

    ddc::PdiEvent("read_B_contra")
            .with("B_tor1_contra", ddcHelper::get<Rho>(B_contra_alloc_host))
            .with("B_tor2_contra", ddcHelper::get<Theta>(B_contra_alloc_host))
            .with("B_tor3_contra", ddcHelper::get<Phi>(B_contra_alloc_host));
    ddc::PdiEvent("read_mu0J_contra")
            .with("mu0J_tor1_contra", ddcHelper::get<Rho>(mu0J_contra_alloc_host))
            .with("mu0J_tor2_contra", ddcHelper::get<Theta>(mu0J_contra_alloc_host))
            .with("mu0J_tor3_contra", ddcHelper::get<Phi>(mu0J_contra_alloc_host));

    ddcHelper::deepcopy(get_field(B_contra_alloc), get_const_field(B_contra_alloc_host));
    ddcHelper::deepcopy(get_field(mu0J_contra_alloc), get_const_field(mu0J_contra_alloc_host));

    if (plot_CS) {
        PDI_PlotCS(ddcHelper::get<Rho>(get_field(B_contra_alloc)), "B_contra_rho");
        PDI_PlotCS(ddcHelper::get<Theta>(get_field(B_contra_alloc)), "B_contra_theta");
        PDI_PlotCS(ddcHelper::get<Phi>(get_field(B_contra_alloc)), "B_contra_phi");
        PDI_SaveCS(ddcHelper::get<Rho>(get_field(mu0J_contra_alloc)), "mu0J_contra_rho");
        PDI_SaveCS(ddcHelper::get<Theta>(get_field(mu0J_contra_alloc)), "mu0J_contra_theta");
        PDI_SaveCS(ddcHelper::get<Phi>(get_field(mu0J_contra_alloc)), "mu0J_contra_phi");
    }
}


void read_equilibrium_profiles(
        DFieldMemSpTor2D& density_alloc,
        DFieldMemSpTor2D& temperature_alloc,
        DFieldMemSpTor2D& Upar_alloc,
        IdxRangeSpTor2D const& idxrange)
{
    // Initialise equilibrium fields
    density_alloc = DFieldMemSpTor2D("density_init_sptor2D", idxrange);
    temperature_alloc = DFieldMemSpTor2D("temperature_init_sptor2D", idxrange);
    Upar_alloc = DFieldMemSpTor2D("Upar_init_sptor2D", idxrange);

    // Create mirror views and copy data from device to host
    auto density_alloc_host = ddc::create_mirror_view_and_copy(get_field(density_alloc));
    auto temperature_alloc_host = ddc::create_mirror_view_and_copy(get_field(temperature_alloc));
    auto Upar_alloc_host = ddc::create_mirror_view_and_copy(get_field(Upar_alloc));

    // Read equilibrium data from PDI
    ddc::PdiEvent("read_equilibrium_profiles")
            .with("density_equil", density_alloc_host)
            .with("temperature_equil", temperature_alloc_host)
            .with("Upar_equil", Upar_alloc_host);

    ddc::parallel_deepcopy(get_field(density_alloc), get_const_field(density_alloc_host));
    ddc::parallel_deepcopy(get_field(temperature_alloc), get_const_field(temperature_alloc_host));
    ddc::parallel_deepcopy(get_field(Upar_alloc), get_const_field(Upar_alloc_host));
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


void compare_mu0J_curlB(
        DVectorConstFieldTor2D<Rho, Theta, Phi> const mu0J_contra,
        DVectorConstFieldTor2D<Rho, Theta, Phi> const curlB_contra,
        double threshold = 1.e-6)
{
    double max_diff_rho = error_norm_inf(
            Kokkos::DefaultExecutionSpace(),
            ddcHelper::get<Rho>(mu0J_contra),
            ddcHelper::get<Rho>(curlB_contra));
    double max_diff_theta = error_norm_inf(
            Kokkos::DefaultExecutionSpace(),
            ddcHelper::get<Theta>(mu0J_contra),
            ddcHelper::get<Theta>(curlB_contra));
    double max_diff_phi = error_norm_inf(
            Kokkos::DefaultExecutionSpace(),
            ddcHelper::get<Phi>(mu0J_contra),
            ddcHelper::get<Phi>(curlB_contra));

    // Print results
    std::cout << "Comparison mu0J vs curlB:" << std::endl;
    std::cout << "  Max |mu0J^rho - curlB^rho| = " << max_diff_rho << std::endl;
    std::cout << "  Max |mu0J^theta - curlB^theta| = " << max_diff_theta << std::endl;
    std::cout << "  Max |mu0J^phi - curlB^phi| = " << max_diff_phi << std::endl;

    // Check and warn if any component exceeds threshold
    if (max_diff_rho > threshold || max_diff_theta > threshold || max_diff_phi > threshold) {
        std::cerr << "WARNING: Maximum difference between mu0J and curlB exceeds threshold ("
                  << threshold << ")" << std::endl;
    }
}



MagnetConfigData initialise_magnetic_config(
        IdxRangeSpTor2D const& idxrange_glob_sptor2d,
        MappingData const& mapping_data,
        IPartialDerivativeCreator<IdxRangeTor2D, Rho> const& creator_partial_derivative_rho,
        IPartialDerivativeCreator<IdxRangeTor2D, Theta> const& creator_partial_derivative_theta,
        IPartialDerivativeCreator<IdxRangeTor2D, Phi> const& creator_partial_derivative_phi,
        GradientCreator<IdxRangeTor2D, Rho, Theta, Phi> const& creator_gradient)
{
    MagnetConfigData magnetconfig_data {};
    DivergenceContravariantTokamAxi divergence_contra(
            creator_partial_derivative_rho,
            creator_partial_derivative_theta,
            get_const_field(mapping_data.jacobian));

    CurlTokamAxi curl_contra(
            creator_partial_derivative_rho,
            creator_partial_derivative_theta,
            creator_partial_derivative_phi,
            get_const_field(mapping_data.jacobian),
            mapping_data.mapping_tor3d_to_cartesian,
            mapping_data.get_metric_tor3d_to_cartesian);

    IdxRangeTor2D const idxrange_glob_tor2d(idxrange_glob_sptor2d);
    IdxRangeTor1 const idxrange_glob_tor1(idxrange_glob_sptor2d);

    //----------------------------------------------
    // - Read and initialise magnetic configuration and initial equilibrium profiles, i.e
    // -- B contravariant components
    // -- mu0J contravariant components
    // -- density (defined externally)
    // -- temperature (defined externally)
    //----------------------------------------------
    read_magnetic_field(
            magnetconfig_data.B_contra_alloc,
            magnetconfig_data.mu0J_contra_alloc,
            idxrange_glob_tor2d,
            true);
    magnetconfig_data.B_contra = get_field(magnetconfig_data.B_contra_alloc);
    magnetconfig_data.mu0J_contra = get_field(magnetconfig_data.mu0J_contra_alloc);

    read_equilibrium_profiles(
            magnetconfig_data.density_init_sptor2D_alloc,
            magnetconfig_data.temperature_init_sptor2D_alloc,
            magnetconfig_data.Upar_init_sptor2D_alloc,
            idxrange_glob_sptor2d);
    magnetconfig_data.density_init_sptor2D
            = get_field(magnetconfig_data.density_init_sptor2D_alloc);
    magnetconfig_data.temperature_init_sptor2D
            = get_field(magnetconfig_data.temperature_init_sptor2D_alloc);
    magnetconfig_data.Upar_init_sptor2D = get_field(magnetconfig_data.Upar_init_sptor2D_alloc);

    //-------------------------------------------------------------------
    // Pre-computation of norm of B
    //-------------------------------------------------------------------
    magnetconfig_data.B_norm_alloc = DFieldMemTor2D("B_norm", idxrange_glob_tor2d);
    magnetconfig_data.B_norm = get_field(magnetconfig_data.B_norm_alloc);
    norm(Kokkos::DefaultExecutionSpace(),
         magnetconfig_data.B_norm,
         mapping_data.get_metric_tor3d_to_cartesian,
         get_const_field(magnetconfig_data.B_contra));
    PDI_PlotCS(magnetconfig_data.B_norm, "B_norm");

    //-------------------------------------------------------------------
    // Pre-computation of Grad B
    //-------------------------------------------------------------------
    magnetconfig_data.gradB_cov_alloc = DVectorFieldMem<
            IdxRangeTor2D,
            VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>("gradB_cov", idxrange_glob_tor2d);
    magnetconfig_data.gradB_cov = get_field(magnetconfig_data.gradB_cov_alloc);
    creator_gradient(magnetconfig_data.gradB_cov, get_const_field(magnetconfig_data.B_norm));

    //-------------------------------------------------------------------
    // Pre-computation of divergence of B
    //-------------------------------------------------------------------
    magnetconfig_data.divB_alloc = DFieldMemTor2D("divB", idxrange_glob_tor2d);
    magnetconfig_data.divB = get_field(magnetconfig_data.divB_alloc);
    divergence_contra(magnetconfig_data.divB, get_const_field(magnetconfig_data.B_contra));
    PDI_PlotCS(magnetconfig_data.divB, "divB");
    PDI_SaveCS(magnetconfig_data.divB, "divB");
    check_divB(get_const_field(magnetconfig_data.divB));

    //-------------------------------------------------------------------
    // Pre-computation of contravariant components of curlB (curl of B)
    //-------------------------------------------------------------------
    magnetconfig_data.curlB_contra_alloc
            = DVectorFieldMemTor2D<Rho, Theta, Phi>("curlB_contra", idxrange_glob_tor2d);
    magnetconfig_data.curlB_contra = get_field(magnetconfig_data.curlB_contra_alloc);
    curl_contra(magnetconfig_data.curlB_contra, get_const_field(magnetconfig_data.B_contra));
    PDI_PlotCS(ddcHelper::get<Rho>(magnetconfig_data.curlB_contra), "curlB_contra_rho");
    PDI_PlotCS(ddcHelper::get<Theta>(magnetconfig_data.curlB_contra), "curlB_contra_theta");
    PDI_PlotCS(ddcHelper::get<Phi>(magnetconfig_data.curlB_contra), "curlB_contra_phi");
    PDI_SaveCS(ddcHelper::get<Rho>(magnetconfig_data.mu0J_contra), "mu0J_contra_rho");
    PDI_SaveCS(ddcHelper::get<Theta>(magnetconfig_data.mu0J_contra), "mu0J_contra_theta");
    PDI_SaveCS(ddcHelper::get<Phi>(magnetconfig_data.mu0J_contra), "mu0J_contra_phi");
    compare_mu0J_curlB(magnetconfig_data.mu0J_contra, magnetconfig_data.curlB_contra);

    return magnetconfig_data;
}
