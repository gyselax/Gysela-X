// SPDX-License-Identifier: MIT

#pragma once

#include "geometry_tokamaxi.hpp"

/**
 * @brief An abstract class for initialising bstar (species, r, theta, vpar).
 */
class IBstar
{
public:
    /// The index range on which Bstar is defined (ddc name used for interchangability with Field).
    using discrete_domain_type = IdxRangeSpTor2DVpar;

protected:
    // Magnetic field B on the 2D poloidal cross-section in toroidal coordinates
    DConstFieldTor2D m_magnetic_field;

public:
    IBstar(DConstFieldTor2D magnetic_field) : m_magnetic_field(magnetic_field) {}

    virtual ~IBstar() = default;

    /**
     * @return The magnetic field
     */
    KOKKOS_FUNCTION DConstFieldTor2D get_magnetic_field() const
    {
        return m_magnetic_field;
    }

    /**
     * @brief Operator for initialising Bstar(species,r,theta,vpar).
     * @param[in, out] Bstar On input: the uninitialised Bstar.
     *                       On output: the initialised Bstar.
     */
    virtual void operator()(DFieldSpTor2DVpar Bstar) const = 0;
};
