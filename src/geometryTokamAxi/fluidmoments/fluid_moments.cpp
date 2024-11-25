// SPDX-License-Identifier: MIT

#include <ddc/ddc.hpp>

#include "fluid_moments.hpp"

FluidMoments::FluidMoments(
        Quadrature<IdxRangeV2D, IdxRangeSpV2DTor2D, Kokkos::DefaultExecutionSpace::memory_space>
                integrate_v2d)
    : m_integrate_v2d(integrate_v2d)
{
}


/*
 * Computes the density of allfdistribu
*/
void FluidMoments::operator()(
        DFieldSpTor2D const density,
        DConstFieldTor2D const magnetic_field,
        DConstFieldSpV2DTor2D const allfdistribu,
        FluidMoments::MomentDensity)
{
    IdxRangeSpV2DTor2D idxrange_spv2dtor2d(get_idx_range(allfdistribu));
    m_integrate_v2d(
            Kokkos::DefaultExecutionSpace(),
            density,
            KOKKOS_LAMBDA(IdxSpV2DTor2D const ispv2dtor2d) {
                IdxTor2D const itor2d(ispv2dtor2d);
                double const jacobian_velocity = 2. * M_PI * magnetic_field(itor2d);
                return jacobian_velocity * allfdistribu(ispv2dtor2d);
            });
}


/*
 * Computes the mean_velocity of allfdistribu, using its density
*/
void FluidMoments::operator()(
        DFieldSpTor2D const mean_velocity,
        DConstFieldTor2D const magnetic_field,
        DConstFieldSpV2DTor2D const allfdistribu,
        DConstFieldSpTor2D const density,
        FluidMoments::MomentVelocity)
{
    // --> Computation of n*Upar =  \int fM vpar Jv dvpar dmu
    m_integrate_v2d(
            Kokkos::DefaultExecutionSpace(),
            mean_velocity,
            KOKKOS_LAMBDA(IdxSpV2DTor2D const ispv2dtor2d) {
                IdxVpar const ivpar(ispv2dtor2d);
                IdxTor2D const itor2d(ispv2dtor2d);
                double const jacobian_velocity = 2. * M_PI * magnetic_field(itor2d);
                return jacobian_velocity * ddc::coordinate(ivpar) * allfdistribu(ispv2dtor2d);
            });

    // --> Computation of Upar = n*Upar / n
    IdxRangeSpTor2D idxrange_sptor2d(get_idx_range(allfdistribu));
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_sptor2d,
            KOKKOS_LAMBDA(IdxSpTor2D const isptor2d) {
                mean_velocity(isptor2d) = mean_velocity(isptor2d) / density(isptor2d);
            });
}


/*
 * Computes the temperature of allfdistribu, using its density and mean velocity
*/
void FluidMoments::operator()(
        DFieldSpTor2D const temperature,
        DConstFieldTor2D const magnetic_field,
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
    m_integrate_v2d(
            Kokkos::DefaultExecutionSpace(),
            temperature,
            KOKKOS_LAMBDA(IdxSpV2DTor2D const ispv2dtor2d) {
                IdxSp const isp(ispv2dtor2d);
                IdxVpar const ivpar(ispv2dtor2d);
                IdxMu const imu(ispv2dtor2d);
                IdxTor2D const itor2d(ispv2dtor2d);
                double const B = magnetic_field(itor2d);
                double const vpar_minus_Upar
                        = ddc::coordinate(ivpar) - mean_velocity(isp, itor2d);
                double const mu = ddc::coordinate(imu);
                double const jacobian_velocity = 2. * M_PI * B;
                return jacobian_velocity * (vpar_minus_Upar * vpar_minus_Upar + 2. * mu * B) / 3.
                       * allfdistribu(ispv2dtor2d);
            });

    IdxRangeSpTor2D idxrange_sptor2d(get_idx_range(allfdistribu));
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_sptor2d,
            KOKKOS_LAMBDA(IdxSpTor2D const isptor2d) {
                temperature(isptor2d) = temperature(isptor2d) / density(isptor2d);
            });
}
