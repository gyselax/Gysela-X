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

//VG///*
//VG// * Computes the mean_velocity of allfdistribu, using its density
//VG//*/
//VG//void FluidMoments::operator()(
//VG//        DFieldSpTor2D const mean_velocity,
//VG//        DConstFieldSpV2DTor2D const allfdistribu,
//VG//        DConstFieldSpTor2D const density,
//VG//        FluidMoments::MomentVelocity)
//VG//{
//VG//    m_integrate_v2d(
//VG//            Kokkos::DefaultExecutionSpace(),
//VG//            mean_velocity,
//VG//            KOKKOS_LAMBDA(IdxSpXVx const ispxvx) {
//VG//                IdxSpX ispx(ispxvx);
//VG//                IdxVx ivx(ispxvx);
//VG//                CoordVx const coordv = ddc::coordinate(ddc::select<GridVx>(ispxvx));
//VG//                return coordv * allfdistribu(ispxvx) / density(ispx);
//VG//            });
//VG//}
//VG//
//VG///*
//VG// * Computes the temperature of allfdistribu, using its density and mean velocity
//VG//*/
//VG//void FluidMoments::operator()(
//VG//        DFieldSpTor2D const temperature,
//VG//        DConstFieldSpV2DTor2D const allfdistribu,
//VG//        DConstFieldSpTor2D const density,
//VG//        DConstFieldSpTor2D const mean_velocity,
//VG//        FluidMoments::MomentTemperature)
//VG//{
//VG//    m_integrate_v2d(
//VG//            Kokkos::DefaultExecutionSpace(),
//VG//            temperature,
//VG//            KOKKOS_LAMBDA(IdxSpXVx const ispxvx) {
//VG//                IdxSpX ispx(ispxvx);
//VG//                IdxVx ivx(ispxvx);
//VG//                double const coeff = ddc::coordinate(ivx) - mean_velocity(ispx);
//VG//                return coeff * coeff * allfdistribu(ispxvx) / density(ispx);
//VG//            });
//VG//}
