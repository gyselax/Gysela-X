// SPDX-License-Identifier: MIT
#include <cmath>

#include <ddc/ddc.hpp>

#include "ddc_aliases_tokamaxi.hpp"
#include "io_helpers.hpp"
#include "magnetconfig_tokamaxi.hpp"



MagnetConfigData initialise_magnetic_config(
        IdxRangeSpTor2D const& idxrange_glob_sptor2d,
        MappingData const& mapping_data,
        GradientCovTokamAxi const& gradient_cov)
{
    MagnetConfigData magnetconfig_data {};

    IdxRangeTor2D const idxrange_glob_tor2d(idxrange_glob_sptor2d);
    IdxRangeTor1 const idxrange_glob_tor1(idxrange_glob_sptor2d);

    //----------------------------------------------
    // - Read and initialise magnetic configuration and initial equilibrium profiles, i.e
    // -- B contravariant components
    // -- mu0J contravariant components
    // -- safety factor
    // -- density (defined externally)
    // -- temperature (defined externally)
    //----------------------------------------------
    magnetconfig_data.B_contra_alloc
            = DVectorFieldMemTor2D<Rho, Theta, Phi>("B_contra", idxrange_glob_tor2d);
    magnetconfig_data.mu0J_contra_alloc
            = DVectorFieldMemTor2D<Rho, Theta, Phi>("mu0J_contra", idxrange_glob_tor2d);

    magnetconfig_data.density_init_sptor2D_alloc
            = DFieldMemSpTor2D("density_init_sptor2D", idxrange_glob_sptor2d);
    magnetconfig_data.temperature_init_sptor2D_alloc
            = DFieldMemSpTor2D("temperature_init_sptor2D", idxrange_glob_sptor2d);
    magnetconfig_data.Upar_init_sptor2D_alloc
            = DFieldMemSpTor2D("Upar_init_sptor2D", idxrange_glob_sptor2d);

    auto B_contra_alloc_host = ddcHelper::create_mirror_view_and_copy(
            Kokkos::DefaultHostExecutionSpace(),
            get_field(magnetconfig_data.B_contra_alloc));
    auto mu0J_contra_alloc_host = ddcHelper::create_mirror_view_and_copy(
            Kokkos::DefaultHostExecutionSpace(),
            get_field(magnetconfig_data.mu0J_contra_alloc));

    auto density_init_sptor2D_alloc_host = ddc::create_mirror_view_and_copy(
            get_field(magnetconfig_data.density_init_sptor2D_alloc));
    auto temperature_init_sptor2D_alloc_host = ddc::create_mirror_view_and_copy(
            get_field(magnetconfig_data.temperature_init_sptor2D_alloc));
    auto Upar_init_sptor2D_alloc_host = ddc::create_mirror_view_and_copy(
            get_field(magnetconfig_data.Upar_init_sptor2D_alloc));

    ddc::PdiEvent("read_magnetic_config")
            .with("B_tor1_contra", ddcHelper::get<Rho>(B_contra_alloc_host))
            .with("B_tor2_contra", ddcHelper::get<Theta>(B_contra_alloc_host))
            .with("B_tor3_contra", ddcHelper::get<Phi>(B_contra_alloc_host))
            .with("mu0J_tor1_contra", ddcHelper::get<Rho>(mu0J_contra_alloc_host))
            .with("mu0J_tor2_contra", ddcHelper::get<Theta>(mu0J_contra_alloc_host))
            .with("mu0J_tor3_contra", ddcHelper::get<Phi>(mu0J_contra_alloc_host))
            .with("density_equil", density_init_sptor2D_alloc_host)
            .with("temperature_equil", temperature_init_sptor2D_alloc_host)
            .with("Upar_equil", Upar_init_sptor2D_alloc_host);

    ddcHelper::deepcopy(
            get_field(magnetconfig_data.B_contra_alloc),
            get_const_field(B_contra_alloc_host));
    ddcHelper::deepcopy(
            get_field(magnetconfig_data.mu0J_contra_alloc),
            get_const_field(mu0J_contra_alloc_host));
    magnetconfig_data.B_contra = get_field(magnetconfig_data.B_contra_alloc);
    magnetconfig_data.mu0J_contra = get_field(magnetconfig_data.mu0J_contra_alloc);

    ddc::parallel_deepcopy(
            get_field(magnetconfig_data.density_init_sptor2D_alloc),
            get_const_field(density_init_sptor2D_alloc_host));
    ddc::parallel_deepcopy(
            get_field(magnetconfig_data.temperature_init_sptor2D_alloc),
            get_const_field(temperature_init_sptor2D_alloc_host));
    ddc::parallel_deepcopy(
            get_field(magnetconfig_data.Upar_init_sptor2D_alloc),
            get_const_field(Upar_init_sptor2D_alloc_host));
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
    gradient_cov(magnetconfig_data.gradB_cov, get_const_field(magnetconfig_data.B_norm));

    return magnetconfig_data;
}
