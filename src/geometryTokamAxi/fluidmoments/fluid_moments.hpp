// SPDX-License-Identifier: MIT

#pragma once

#include "geometry.hpp"
#include "quadrature.hpp"

/**
 * @brief A class that computes fluid moments of the distribution function.
 * 
 * These fluid moments are the density, mean velocity and temperature of 
 * the distribution function.
 */
class FluidMoments
{
private:
    Quadrature<IdxRangeV2D, IdxRangeSpV2DTor2D> m_integrate_v2d;

public:
    /**
     * A tag type to indicate that the density should be calculated.
     */
    struct MomentDensity
    {
    };

    /**
     * A tag type to indicate that the velocity should be calculated.
     */
    struct MomentVelocity
    {
    };

    /**
     * A tag type to indicate that the temperature should be calculated.
     */
    struct MomentTemperature
    {
    };

    /**
     * A static instance of MomentDensity that can be used to indicated to the operator()
     * that the density should be calculated.
     */
    static constexpr MomentDensity s_density = MomentDensity();
    /**
     * A static instance of MomentVelocity that can be used to indicated to the operator()
     * that the velocity should be calculated.
     */
    static constexpr MomentVelocity s_velocity = MomentVelocity();
    /**
     * A static instance of MomentTemperature that can be used to indicated to the operator()
     * that the temperature should be calculated.
     */
    static constexpr MomentTemperature s_temperature = MomentTemperature();

    /**
     * The constructor for the operator.
     *
     * @param[in] integrate_v2d A quadrature method which integrates over the velocity space.
     */
    FluidMoments(
        Quadrature<IdxRangeV2D, IdxRangeSpV2DTor2D> integrate_v2d);

    ~FluidMoments() = default;

    /**
     * Calculate the density of the distribution function.
     *
     * @param[out] density The density at various points for different species.
     * @param[in] allfdistribu The distribution function.
     * @param[in] moment_density A tag to ensure that the correct operator is called.
     */
    void operator()(DFieldSpTor2D density, DConstFieldTor2D magnetic_field,
        DConstFieldSpV2DTor2D allfdistribu, MomentDensity moment_density);

//VG//    /**
//VG//     * Calculate the mean velocity of the distribution function.
//VG//     *
//VG//     * @param[out] mean_velocity The mean velocity at various points for different species.
//VG//     * @param[in] allfdistribu The distribution function.
//VG//     * @param[in] density The density at various points for different species.
//VG//     * @param[in] moment_velocity A tag to ensure that the correct operator is called.
//VG//     */
//VG//    void operator()(
//VG//            DFieldSpTor2D mean_velocity,
//VG//            DConstFieldSpV2DTor2D allfdistribu,
//VG//            DConstFieldSpTor2D density,
//VG//            MomentVelocity moment_velocity);
//VG//
//VG//    /**
//VG//     * Calculate the mean temperature of the distribution function.
//VG//     *
//VG//     * @param[out] temperature The mean temperature at various points for different species.
//VG//     * @param[in] allfdistribu The distribution function.
//VG//     * @param[in] density The density at various points for different species.
//VG//     * @param[in] mean_velocity The mean velocity at various points for different species.
//VG//     * @param[in] moment_temperature A tag to ensure that the correct operator is called.
//VG//     */
//VG//    void operator()(
//VG//            DFieldSpTor2D temperature,
//VG//            DConstFieldSpV2DTor2D allfdistribu,
//VG//            DConstFieldSpTor2D density,
//VG//            DConstFieldSpTor2D mean_velocity,
//VG//            MomentTemperature moment_temperature);
};
