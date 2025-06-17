// SPDX-License-Identifier: MIT


#include "fluid_moments.hpp"

FluidMoments::FluidMoments(
        Quadrature<IdxRangeV2D, IdxRangeFdistribu, Kokkos::DefaultExecutionSpace::memory_space>
                integrate_v2d,
        DConstFieldSpTor2DVpar Bstar)
    : m_integrate_v2d(integrate_v2d)
    , m_Bstar(Bstar)
{
}


/*
 * Computes the density of allfdistribu
*/
void FluidMoments::operator()(
        DFieldSpTor2D const density,
        DConstFieldSpV2DTor2D const allfdistribu,
        FluidMoments::MomentDensity)
{
    DConstFieldSpTor2DVpar Bstar_proxy = get_const_field(m_Bstar);
    m_integrate_v2d(
            Kokkos::DefaultExecutionSpace(),
            density,
            KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu) {
                IdxBstar const idx_bstar(idx_fdistribu);
                double const jacobian_velocity = 2. * M_PI * Bstar_proxy(idx_bstar);
                return jacobian_velocity * allfdistribu(idx_fdistribu);
            });
}


/*
 * Computes the mean_velocity of allfdistribu, using its density
*/
void FluidMoments::operator()(
        DFieldSpTor2D const mean_velocity,
        DConstFieldSpV2DTor2D const allfdistribu,
        DConstFieldSpTor2D const density,
        FluidMoments::MomentVelocity)
{
    // --> Computation of n*Upar =  \int fM vpar Jv dvpar dmu
    DConstFieldSpTor2DVpar Bstar_proxy = get_const_field(m_Bstar);
    m_integrate_v2d(
            Kokkos::DefaultExecutionSpace(),
            mean_velocity,
            KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu) {
                IdxVpar const ivpar(idx_fdistribu);
                IdxBstar const idx_bstar(idx_fdistribu);
                double const jacobian_velocity = 2. * M_PI * Bstar_proxy(idx_bstar);
                return jacobian_velocity * ddc::coordinate(ivpar) * allfdistribu(idx_fdistribu);
            });

    // --> Computation of Upar = n*Upar / n
    IdxRangeMoment idxrange_moment(get_idx_range(allfdistribu));
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_moment,
            KOKKOS_LAMBDA(IdxMoment const idx_moment) {
                mean_velocity(idx_moment) = mean_velocity(idx_moment) / density(idx_moment);
            });
}


/*
 * Computes the temperature of allfdistribu, using its density and mean velocity
*/
void FluidMoments::operator()(
        DFieldSpTor2D const temperature,
        DConstFieldTor2D magnetic_field,
        DConstFieldSpV2DTor2D const allfdistribu,
        DConstFieldSpTor2D const density,
        DConstFieldSpTor2D const mean_velocity,
        FluidMoments::MomentTemperature)
{
    // Computation of the temperature that is deduced as
    //    T = (Tpar + 2*Tperp)/3
    //  with
    //    Tpar = Ppar/n and Tperp = Pperp/ n (n being the density)
    //  where
    //    . Ppar = \int fM * (vpar-Upar)^2 Jv dvpar dmu
    //    . Perp = \int fM mu B Jv dvpar dmu
    DConstFieldSpTor2DVpar Bstar_proxy = get_const_field(m_Bstar);
    m_integrate_v2d(
            Kokkos::DefaultExecutionSpace(),
            temperature,
            KOKKOS_LAMBDA(IdxFdistribu const idx_fdistribu) {
                IdxBstar const idx_Bstar(idx_fdistribu);
                IdxMoment const idx_moment(idx_fdistribu);
                IdxB const idx_B(idx_fdistribu);
                IdxVpar const ivpar(idx_fdistribu);
                IdxMu const imu(idx_fdistribu);
                double const vpar_minus_Upar = ddc::coordinate(ivpar) - mean_velocity(idx_moment);
                double const mu = ddc::coordinate(imu);
                double const jacobian_velocity = 2. * M_PI * Bstar_proxy(idx_Bstar);
                return jacobian_velocity
                       * (vpar_minus_Upar * vpar_minus_Upar + 2. * mu * magnetic_field(idx_B)) / 3.
                       * allfdistribu(idx_fdistribu);
            });

    IdxRangeSpTor2D idxrange_sptor2d(get_idx_range(allfdistribu));
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_sptor2d,
            KOKKOS_LAMBDA(IdxSpTor2D const isptor2d) {
                temperature(isptor2d) = temperature(isptor2d) / density(isptor2d);
            });
}
