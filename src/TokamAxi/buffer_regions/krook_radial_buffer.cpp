// SPDX-License-Identifier: MIT
#include <cassert>
#include <source_location>
#include <stdexcept>

#include <ddc/ddc.hpp>

#include "krook_radial_buffer.hpp"

void KrookRadialBuffer::compute_buffer_mask(
        DFieldRho const buffer_mask,
        double const buffer_rho_center,
        double const buffer_width)
{
    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            get_idx_range(buffer_mask),
            KOKKOS_LAMBDA(IdxRho const irho) {
                double const rho = ddc::coordinate(irho);
                buffer_mask(irho) = 1.
                                    - 0.5
                                              * (1.
                                                 - Kokkos::tanh(
                                                         (rho - buffer_rho_center)
                                                         / buffer_width));
            });
}


void KrookRadialBuffer::compute_krook_coef(
        DFieldSpTor1 const krook_coef,
        DConstFieldRho const buffer_mask,
        host_t<DConstFieldSp> const buffer_krook_coeff)
{
    IdxRangeSpTor1 const idxrange_sp_rho = get_idx_range(krook_coef);
    IdxRangeSp const idxrange_sp(idxrange_sp_rho);
    IdxRangeRho const idxrange_rho(idxrange_sp_rho);

    const std::source_location location = std::source_location::current();
    // Loop over species on host (few species), radial loop on device
    ddc::host_for_each(idxrange_sp, [&](IdxSp const isp) {
        double const nu0 = buffer_krook_coeff(isp);
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_rho,
                KOKKOS_LAMBDA(IdxRho const irho) {
                    // Clip negative values to prevent instabilities
                    krook_coef(isp, irho) = Kokkos::max(0., nu0 * buffer_mask(irho));
                });
    });
}


KrookRadialBuffer::KrookRadialBuffer(
        IdxRangeSpTor1 const idxrange_sp_rho,
        host_t<DConstFieldSp> const buffer_krook_coeff,
        double const buffer_rho_center,
        double const buffer_width,
        DConstFieldSpTor2DV2D const fdistribu_eq)
    : m_buffer_mask_alloc(IdxRangeRho(idxrange_sp_rho))
    , m_krook_coef_alloc(idxrange_sp_rho)
    , m_fdistribu_eq(fdistribu_eq)
{
    if (buffer_width <= 0.) {
        throw std::invalid_argument("KrookRadialBuffer: buffer_width must be > 0");
    }

    //-> Radial tanh mask of the buffer region
    compute_buffer_mask(
            get_field(m_buffer_mask_alloc),
            buffer_rho_center,
            buffer_width);

    //-> Krook coefficient nu_s(rho) = buffer_krook_coeff(s) * M(rho)
    compute_krook_coef(
            get_field(m_krook_coef_alloc),
            get_const_field(m_buffer_mask_alloc),
            buffer_krook_coeff);
}


void KrookRadialBuffer::operator()(
        DFieldSpTor2DV2D const fdistribu_sptor2Dv2D_tor2Dsplit,
        double const dt) const
{
    Kokkos::Profiling::pushRegion("(GX) Krook radial buffer");

    IdxRangeSpTor2DV2D const idxrange_f = get_idx_range(fdistribu_sptor2Dv2D_tor2Dsplit);
    assert(idxrange_f == get_idx_range(m_fdistribu_eq));

    // Local copies: class members cannot be captured by device lambdas
    DFieldSpTor2DV2D const fdistribu = fdistribu_sptor2Dv2D_tor2Dsplit;
    DConstFieldSpTor2DV2D const fdistribu_eq = m_fdistribu_eq;
    DConstFieldSpTor1 const krook_coef = get_const_field(m_krook_coef_alloc);

    const std::source_location location = std::source_location::current();

    //-> Pre-compute exp(-nu*dt) on the local (Species, rho) range
    IdxRangeSpTor1 const idxrange_sp_rho_loc(idxrange_f);
    DFieldMemSpTor1 expcoef_alloc(idxrange_sp_rho_loc);
    DFieldSpTor1 const expcoef = get_field(expcoef_alloc);
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idxrange_sp_rho_loc,
            KOKKOS_LAMBDA(IdxSpTor1 const idx) {
                expcoef(idx) = Kokkos::exp(-krook_coef(idx) * dt);
            });

    //-> f(t+dt) = exp(-nu*dt) f(t) + (1-exp(-nu*dt)) f_eq
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idxrange_f,
            KOKKOS_LAMBDA(IdxSpTor2DV2D const idx) {
                double const coeff_f = expcoef(IdxSpTor1(idx));
                fdistribu(idx) = coeff_f * fdistribu(idx) + (1. - coeff_f) * fdistribu_eq(idx);
            });

    Kokkos::Profiling::popRegion();
}
