// SPDX-License-Identifier: MIT

#pragma once

#include <ddc/ddc.hpp>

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
    using IdxRangeFdistribu = IdxRangeSpV2DTor2D;
    using IdxRangeBstar = IdxRangeSpTor2DVpar;
    using IdxRangeB = ddc::remove_dims_of_t<IdxRangeBstar, Species, GridVpar>;
    using IdxRangeMoment = IdxRangeSpTor2D;
    using IdxFdistribu = typename IdxRangeFdistribu::discrete_element_type;
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxB = typename IdxRangeB::discrete_element_type;
    using IdxMoment = typename IdxRangeMoment::discrete_element_type;

    Quadrature<IdxRangeV2D, IdxRangeFdistribu> m_integrate_v2d;
    DConstFieldSpTor2DVpar m_Bstar;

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
            Quadrature<IdxRangeV2D, IdxRangeFdistribu> integrate_v2d,
            DConstFieldSpTor2DVpar Bstar);

    ~FluidMoments() = default;

    /**
     * Calculate the density of the distribution function.
     *
     * @param[out] density The density for each species.
     * @param[in] allfdistribu The distribution function of all species.
     * @param[in] moment_density A tag to ensure that the correct operator is called.
     */
    void operator()(
            DFieldSpTor2D density,
            DConstFieldSpV2DTor2D allfdistribu,
            MomentDensity moment_density);

    /**
     * Calculate the mean velocity of the distribution function.
     *
     * @param[out] mean_velocity The mean velocity for each species.
     * @param[in] allfdistribu The distribution function for all species.
     * @param[in] density The density for each species.
     * @param[in] moment_velocity A tag to ensure that the correct operator is called.
     */
    void operator()(
            DFieldSpTor2D mean_velocity,
            DConstFieldSpV2DTor2D allfdistribu,
            DConstFieldSpTor2D density,
            MomentVelocity moment_velocity);

    /**
     * Calculate the mean temperature of the distribution function.
     *
     * @param[out] temperature The mean temperature for each species.
     * @param[in] magnetic_field The magnetic field.
     * @param[in] allfdistribu The distribution function of all species.
     * @param[in] density The density for each species.
     * @param[in] mean_velocity The mean velocity for each species.
     * @param[in] moment_temperature A tag to ensure that the correct operator is called.
     */
    void operator()(
            DFieldSpTor2D temperature,
            DConstFieldTor2D magnetic_field, //TODO : Should be deduced from Bstar
            DConstFieldSpV2DTor2D allfdistribu,
            DConstFieldSpTor2D density,
            DConstFieldSpTor2D mean_velocity,
            MomentTemperature moment_temperature);
};
