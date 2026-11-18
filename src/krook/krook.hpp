// SPDX-License-Identifier: MIT

#pragma once

#include <iostream>

#include <ddc/ddc.hpp>
#include <ddc/pdi.hpp>

#include <paraconf.h>
#include <pdi.h>

#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "paraconfpp.hpp"
#include "species_info.hpp"

/**
 * @brief Krook operator acting in an outer radial buffer region
 *        (Available for kinetic electrons only).
 *
 * Numerical relaxation layer near the outer radial boundary, used to damp
 * errors emerging close to the edge. It has no physical Scrape-Off Layer meaning.
 * In fortran code, it is activated using SOL = true. Here, no reference to SOL is
 * made to avoid confusing numerics with physics.
 *
 * Solves, at the RHS of the Vlasov equation,
 *   @f$ \partial_t f_s = -\nu_s(\rho) \ ( f_s - f_{eq,s} ) @f$
 * whose exact solution over a time step dt is
 *   @f$ f_s(t+dt) = e^{-\nu_s dt} f_s(t) + (1 - e^{-\nu_s dt}) f_{eq,s} @f$.
 */

template <class IdxRangeFDistribu, class IdxRangeEquilMoments, class IdxRangeKrookCoeff>
class KrookOperator
{
private:
    using IdxFDistribu = typename IdxRangeFDistribu::discrete_element_type;
    using IdxEquilMoments = typename IdxRangeEquilMoments::discrete_element_type;
    using IdxKrookCoeff = typename IdxRangeKrookCoeff::discrete_element_type;

    // Target distribution function f_eq
    DConstField<IdxRangeEquilMoments> m_density_equil;
    DConstField<IdxRangeEquilMoments> m_temperature_equil;
    DConstField<IdxRangeEquilMoments> m_parallel_momentum_equil;

    // Krook total profile
    DConstField<IdxRangeKrookCoeff> m_krook_total_profile;

public:
    /**
     * @brief Construct the radial buffer Krook operator (equivalent of krook_init).
     * @param[in] krook_coeff Amplitude of the Krook coefficient per species.
     */
    KrookOperator(
            DConstField<IdxRangeEquilMoments> const& density_equil,
            DConstField<IdxRangeEquilMoments> const& temperature_equil,
            DConstField<IdxRangeEquilMoments> const& parallel_momentum_equil,
            DConstField<IdxRangeKrookCoeff> const& krook_total_profile)
        : m_density_equil(density_equil)
        , m_temperature_equil(temperature_equil)
        , m_parallel_momentum_equil(parallel_momentum_equil)
        , m_krook_total_profile(krook_total_profile) {};

    ~KrookOperator() = default;

    /**
     * @brief Apply the Krook operator over dt (equivalent of krook_advance in fortran code):
     *   f <- exp(-nu dt) f + (1 - exp(-nu dt)) f_eq
     * @param[in,out] fdistribu Distribution function (distributed in space).
     * @param[in]     dt Time step.
     */
    void operator()(DField<IdxRangeFDistribu> fdistribu, double dt) const
    {
        Kokkos::Profiling::pushRegion("(GX) Krook radial buffer");

        const std::source_location location = std::source_location::current();

        IdxRangeFDistribu idxrange_fdistribu = get_idx_range(fdistribu);
        DConstField<IdxRangeEquilMoments> const density_equil_proxy
                = get_const_field(m_density_equil);
        DConstField<IdxRangeEquilMoments> const temperature_equil_proxy
                = get_const_field(m_temperature_equil);
        DConstField<IdxRangeEquilMoments> const parallel_momentum_equil_proxy
                = get_const_field(m_parallel_momentum_equil);
        DConstField<IdxRangeKrookCoeff> const krook_total_profile_proxy
                = get_const_field(m_krook_total_profile);

        //-> f(t+dt) = exp(-nu*dt) f(t) + (1-exp(-nu*dt)) f_eq
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_fdistribu,
                KOKKOS_LAMBDA(IdxFDistribu const idx_fdistribu) {
                    IdxKrookCoeff const idx_krook(idx_fdistribu);
                    IdxEquilMoments const idx_equil_moments(idx_fdistribu);
                    //VG//IdxB const idx_b(idx_fdistribu);
                    IdxVpar const idx_vpar(idx_fdistribu);
                    IdxMu const idx_mu(idx_fdistribu);
                    double const density_equil_s = density_equil_proxy(idx_equil_moments);
                    double const temperature_equil_s = temperature_equil_proxy(idx_equil_moments);
                    double const parallel_momentum_equil_s
                            = parallel_momentum_equil_proxy(idx_equil_moments);
                    double const vpar = ddc::coordinate(idx_vpar);
                    double const mu = ddc::coordinate(idx_mu);
                    double const inv_2piT = 1. / (2. * M_PI * temperature_equil_s);
                    double const coeff_maxw = Kokkos::sqrt(inv_2piT) * inv_2piT;
                    double const Bnorm_point = 1.0; //VG// B_norm(idx_b)
                    double const energy = (0.5 * (vpar - parallel_momentum_equil_s)
                                                   * (vpar - parallel_momentum_equil_s)
                                           + mu * Bnorm_point)
                                          / temperature_equil_s;
                    double const fequil_s = coeff_maxw * density_equil_s * Kokkos::exp(-energy);

                    double const exp_coeff_point
                            = Kokkos::exp(-krook_total_profile_proxy(idx_krook) * dt);
                    fdistribu(idx_fdistribu) = exp_coeff_point * fdistribu(idx_fdistribu)
                                               + (1. - exp_coeff_point) * fequil_s;
                });

        Kokkos::Profiling::popRegion();
    }


    /**
     * @brief Read Krook profile from PDI file.
     * @param[in] krook_total_profile Allocated field for total Krook profile.
     * @param[in] conf_gyselax Configuration file.
     *
     * The Krook profile is read from the PDI file and copied to the device memory.
     */
    static void read_krook_total_profile(
            DField<IdxRangeKrookCoeff> krook_total_profile,
            PC_tree_t conf_gyselax)
    {
        IdxRangeKrookCoeff const idxrange_krook
                = get_idx_range(get_const_field(krook_total_profile));
        IdxRangeSp const idxrange_kinsp(idxrange_krook);

        // Read krook_bc_coeff from configuration and copy to device memory
        // --> Validate that we have the right number of coefficients for krook_bc_coeff (one per species)
        int nb_krook_coeff = PCpp_len(conf_gyselax, ".KrookOperator.krook_bc_coeff");
        if (nb_krook_coeff != static_cast<int>(idxrange_kinsp.size())) {
            std::cerr << "ERROR: KrookOperator.krook_bc_coeff must have one value per "
                      << "kinetic species (" << idxrange_kinsp.size() << "), got " << nb_krook_coeff
                      << std::endl;
            std::exit(EXIT_FAILURE);
        }
        // --> fill the krook_bc_coeff vector with the values from the configuration
        host_t<DFieldMemSp>
                krook_bc_coefficients_host_alloc("krook_bc_coefficients_host", idxrange_kinsp);
        host_t<DFieldSp> krook_bc_coefficients_host(get_field(krook_bc_coefficients_host_alloc));
        for (IdxSp const isp : idxrange_kinsp) {
            int const i = (isp - idxrange_kinsp.front()).value();
            std::string const key = ".KrookOperator.krook_bc_coeff[" + std::to_string(i) + "]";
            krook_bc_coefficients_host(isp) = PCpp_double(conf_gyselax, key);
        }
        DFieldMemSp krook_bc_coefficients_alloc("krook_bc_coefficients", idxrange_kinsp);
        DFieldSp krook_bc_coefficients(get_field(krook_bc_coefficients_alloc));
        ddc::parallel_deepcopy(
                krook_bc_coefficients,
                get_const_field(krook_bc_coefficients_host_alloc));

        // Read krook_bc_profile from PDI file and copy to device memory
        DFieldMem<IdxRangeKrookCoeff> krook_bc_profile_alloc("krook_bc_profile", idxrange_krook);
        DField<IdxRangeKrookCoeff> krook_bc_profile(get_field(krook_bc_profile_alloc));
        auto krook_bc_profile_host
                = ddc::create_mirror_view_and_copy(get_field(krook_bc_profile_alloc));
        ddc::PdiEvent("read_krook_profiles").with("krook_bc_profile", krook_bc_profile_host);
        ddc::parallel_deepcopy(
                get_field(krook_bc_profile_alloc),
                get_const_field(krook_bc_profile_host));

        // Fill the total krook profile krook_total_profile = sum_a (krook_a_coeff * krook_a_profile) with
        //  a = {bc, gradient_driven, ...}}
        std::source_location const location_fill_krook = std::source_location::current();
        ddc::parallel_fill(krook_total_profile, 0.0);
        ddc::parallel_for_each(
                location_fill_krook.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_krook,
                KOKKOS_LAMBDA(IdxKrookCoeff const idx_krook) {
                    IdxSp isp(idx_krook);
                    krook_total_profile(idx_krook)
                            += krook_bc_coefficients(isp) * krook_bc_profile(idx_krook);
                });
    }
};
